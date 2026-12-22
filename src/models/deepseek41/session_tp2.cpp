// src/models/deepseek41/session_tp2.cpp - DeepSeek-V4.1 exact eager TP=2 decode session across two cards.
// All dev1 CUDA operations stay pinned to DsModel::tp_worker(); dev0 executes on the caller thread.
#include "models/deepseek41/session_tp2.hpp"

#include "basalt/core/expert_map.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/platform/compiler.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/session_tp2_graph.hpp"
#include "models/deepseek41/session_tp2_opt.hpp"
#include "models/deepseek41/tp_experts.hpp"
#include "models/deepseek41/tp_experts_bus.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

namespace {

constexpr int kMaxK = 8, kTpLookupK = kMaxT * kMaxK, kPosStride = 4 * kMaxT;
constexpr int32_t kIdPending = INT32_MIN;
inline uint64_t align256(uint64_t b) { return (b + 255) & ~(uint64_t) 255; }
inline bool after_ev(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
    return cudaEventRecord(ev, from) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess;
}

struct RankState {
    int rank = 0, dev = 0, win_n = 0;
    int64_t backed_pos = 0, win_pos0 = 0;
    bool pool_short = false, rows_done_armed[2] = {false, false};
    cudaStream_t stream = nullptr, mix_st = nullptr, row_st = nullptr, eng_st = nullptr, br[2] = {};
    cudaEvent_t mix_ev[4] = {}, row_ev[2] = {}, br_ev[6] = {}, rows_done_ev[2] = {}, eng_go = nullptr, feat_ev = nullptr;
    std::vector<cudaEvent_t> eng_ev;
    core::PooledKv fixed;
    std::vector<core::PooledKv> pk;
    std::vector<uint8_t*> ring, comp_kv, comp_ik;
    std::vector<float*> st_kv, st_sc, erow_d, ekv;
    std::vector<void*> cws_l, eq8, allocs;
    int32_t *dpos = nullptr, *rids = nullptr, *idx_ids = nullptr, *idx_n = nullptr, *cand = nullptr, *cand_n = nullptr;
    int32_t *keep_d = nullptr, *am_dev = nullptr;
    float *freq[2] = {}, *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr;
    float *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {}, *hc_ws = nullptr;
    float *rlogits = nullptr, *rw = nullptr, *kvraw = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr;
    float *oa = nullptr, *mws = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr, *ex_rows = nullptr;
    float *zero_row = nullptr, *logits = nullptr, *local_logits = nullptr, *lp_buf = nullptr, *dfeat = nullptr;
    void *iws = nullptr, *q8 = nullptr, *xq = nullptr, *xq2 = nullptr, *cws = nullptr, *sh_q1 = nullptr, *sh_q2 = nullptr;
    void *ex_xq = nullptr, *ex_xf32 = nullptr, *ex_scr = nullptr, *ex_plan = nullptr, *ex_plan2 = nullptr, *am_ws = nullptr; float *row_ss = nullptr; uint32_t *row_cnt = nullptr;
    std::shared_ptr<void> iws_hold;
    RopeTable rope[2]{};
    Tp2GraphCache graphs;
    template <class P> bool buf(P*& p, size_t n, bool z = false) {
        if (!n) { p = nullptr; return true; }
        void* v = nullptr;
        if (cudaMalloc(&v, n * sizeof(P)) != cudaSuccess) return false;
        if (z && cudaMemset(v, 0, n * sizeof(P)) != cudaSuccess) { cudaFree(v); return false; }
        allocs.push_back(v); p = static_cast<P*>(v); return true;
    }
};

class Tp2Session final : public model::ModelSession {
public:
    explicit Tp2Session(DsModel& m) : m_(m), g_(m.geo()), fmt_(m.cache_format()), ctx_((int) m.context()) {}
    ~Tp2Session() override;
    bool init(std::string& err);

    int max_window() const override { return std::clamp(m_.tiers().spec, 1, kMaxT); }
    bool series_at_max_window() const override { return m_.series_at_max_window(); }
    bool copy_drafts() const override { return max_window() > 1; }
    int64_t disk_min_tokens() const override { return 2048; }
    int prefill_window_rows() const override { return prefillp::kGridChunk; }
    int prefill_alone_rows() const override { return prefillp::kGridChunk; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    bool measured_rounds() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    model::Result prepare() override { return m_.tp_experts() ? model::Result{} : model::Result{model::Status::Error, "deepseek41/tp2: expert store missing"}; }
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& tok) override {
        std::string e;
        return ensure_full_logits(e) ? tp2_resample_row(r_[0].dev, r_[0].stream, draws_, r_[0].logits, d_hist_, history_len_, sampling_, row, mask, bias, r_[0].am_dev, h_next_, tok)
                                     : model::Result{model::Status::Error, e};
    }
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (n <= 0 || row0 < 0 || row0 + n > kMaxT) return {model::Status::Error, "row_logprobs: rows out of range"};
        std::string e;
        return ensure_full_logits(e) ? tp2_row_logprobs(r_[0].dev, r_[0].stream, draws_, r_[0].logits, d_hist_, history_len_, g_.n_vocab, r_[0].lp_buf, row0, n, picks, top, out)
                                     : model::Result{model::Status::Error, e};
    }
    model::Result copy_logits(int row, float* out) override {
        std::string e;
        return ensure_full_logits(e) ? tp2_copy_logits(r_[0].dev, r_[0].stream, r_[0].logits, g_.n_vocab, row, out) : model::Result{model::Status::Error, e};
    }
    void end_prompt() override;
    size_t running_bytes() const override { return tp2_turn_bytes(m_, r_[0].ring, r_[0].st_kv); }
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    model::Result set_low_memory(bool low, int64_t& slots) override { return tp2_set_low_memory(m_, r_[0].stream, r_[1].stream, low, slots); }
    model::Result set_vram_reserve(int64_t mib, int64_t& slots) override { return tp2_set_vram_reserve(m_, r_[0].stream, r_[1].stream, mib, slots); }
    ExpertCounts expert_counts() const override { return {hits_r0_ + hits_r1_, hits_r0_ + hits_r1_ + cpu_misses_, bus_fetched_, 0}; }
    std::vector<CardExperts> experts_by_card() const override { return tp2_experts_by_card(m_); }
    double off_card_expert_share() const override { return tp2_off_card_expert_share(m_); }
    bool expert_map(int64_t& t, std::vector<uint8_t>& h, std::vector<uint32_t>& r) override { return tp2_expert_map(m_, map_tally_, t, h, r); }
    std::string info_words() const override { return tp2_info_words(m_); }
    size_t cells_bytes(int64_t pos) const override { return tp2_cells_bytes(m_, r_[0].pk, pos); }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t pos) override { return tp2_save_cells(m_, r_[0].stream, r_[0].pk, r_[0].comp_kv, r_[0].comp_ik, pos, kv); }
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t pos) override;
    model::Result set_history(const int32_t* tok, int64_t n) override { if (prefill_) prefill_->cancel_ahead(); hist_.assign(tok, tok + n); return {}; }
    model::Result kv_back(int64_t pos) override;
    void kv_trim(int64_t pos) override;
    std::string kv_pool_line() const override { return tp2_kv_pool_line(m_, kv_by_card()); }
    std::vector<CardKv> kv_by_card() const override { return {{m_.tp_device(0), tp2_kv_backing(r_[0].fixed, r_[0].pk)}, {m_.tp_device(1), tp2_kv_backing(r_[1].fixed, r_[1].pk)}}; }
    std::vector<CardKv> kv_unmapped_by_card() const override { return tp2_kv_unmapped_by_card(m_); }

private:
    template <class F> void on_drafter(F&& fn) {
        if (drafter_card_ == 1) m_.tp_worker().run(std::forward<F>(fn)); else { const core::OnDevice d(drafter_dev_); fn(); }
    }
    template <class F0, class F1> bool pair_checked(F0&& f0, F1&& f1, const char* what, std::string& err) {
        bool ok0 = false, ok1 = false; std::string e0, e1;
        m_.tp_worker().run_pair(
            [&] { const core::OnDevice d(r_[0].dev); ok0 = f0(e0); if (!ok0) { m_.tp_gate().abort(); kernels::tp_sync_abort(m_.tp_dec(0)); } },
            [&] { ok1 = f1(e1); if (!ok1) { m_.tp_gate().abort(); kernels::tp_sync_abort(m_.tp_dec(1)); } });
        if (!ok0 || !ok1 || kernels::tp_sync_timed_out(m_.tp_dec(0)) || kernels::tp_sync_timed_out(m_.tp_dec(1))) {
            err = !ok0 ? e0 : !ok1 ? e1 : (std::string("deepseek41/tp2: all-reduce timed out in ") + what);
            recover_pair(err); return false;
        }
        return true;
    }
    const float* wf(int r, int il, const char* s) const { const DevTensor* t = m_.tp_tensor(r, il, s); return t ? (const float*) t->ptr : nullptr; }
    bool engram_at(int il) const { for (int l : m_.pack().engram.layers) if (l == il) return true; return false; }
    bool drafter_tap_at(int il) const { return drafter_ && drafter_->feature_slot(il) >= 0; }
    bool need_x0() const { return engram_at(0) || drafter_tap_at(0); }
    bool can_fuse_ar_hc(int T) const { return !in_prompt_ && fused_on_ && g_.n_embd == kDs41TpWidth && T >= 1 && T <= kDs41TpMaxT; }
    bool fuse_next_attn(int il, int T) const { return can_fuse_ar_hc(T) && il + 1 < g_.n_layers && !engram_at(il + 1) && !drafter_tap_at(il + 1); }
    void engram_prev(int64_t pos, int32_t* prev) const {
        const int np = m_.pack().engram.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) { const int64_t q = pos - np + j; prev[j] = q >= 0 ? hist_[(size_t) q] : 0; }
    }
    void drop_row0() { row0_ = false; for (auto& r : eread_) for (auto& t : r) tp2_engram_finish(m_, t); }
    void prepare_row0(int32_t token, int64_t pos);
    bool take_row0(int32_t token, int64_t pos);
    bool init_drafter(std::string& err);
    bool init_rank(int rank, std::string& err);
    void free_rank(int rank);
    bool ensure_all_positions(int64_t pos, std::string& err);
    void sync_rewind(int64_t pos);
    void recover_pair(std::string& err);
    bool await_ids(cudaStream_t st, int n_ids);
    bool run_layer_phase_a(RankState& rs, int il, int T, const std::vector<size_t>& eng_here, std::string& err);
    bool phase_a_body(RankState& rs, int il, int T, bool gate, std::string& err);
    bool run_layer_phase_b(RankState& rs, int il, int T, const int32_t* ids, const int32_t* ids_cpu,
                           const DsTpExpertStore::LayerLookup& lk, bool has_cpu, bool obs_fetch, int cpu_slot,
                           int bank_slot, uint32_t jval, int& fetch_busy_out, std::string& err);
    bool run_head(int T, bool want_full_logits, int32_t* next, float* logits_out, std::string& err);
    bool ensure_full_logits(std::string& err);
    bool flush_features(int64_t upto, std::string& err);
    bool step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err);
    bool step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err);

    DsModel& m_;
    const Geometry& g_;
    CacheFormat fmt_ = CacheFormat::Fp8;
    int ctx_ = 0, local_heads_ = 0, local_groups_ = 0, nf_local_ = 0, nf_full_ = 0, local_vocab_ = 0;
    int last_head_T_ = 0, history_len_ = 0, drafter_card_ = 0, drafter_dev_ = 0, dwin_ = 0;
    int feat_first_ = -1, feat_last_ = -1, feat_n_ = 0, tap_rows_ = 0;
    bool has_exl3_ = false, has_gguf_ = false, has_v8_ = false, striped_head_ = false, split_shexp_ = false, fused_on_ = true;
    Ds41WireFormat wire_ = Ds41WireFormat::F32;
    std::unique_ptr<Tp2FullGraph> full_graph_;
    bool ids_read_ = false, in_prompt_ = false, row0_ = false, head_full_ = true, has_sampling_ = false, draw_kernel_ = false, staged_ = false;
    uint64_t lat_b_ = 0, idx_b_ = 0;
    uint32_t join_seq_ = 0;
    int64_t whole_from_ = 0, kv_valid_ = 0, feat_pos0_ = 0, row0_pos_ = 0;
    int64_t hits_r0_ = 0, hits_r1_ = 0, bus_fetched_ = 0, cpu_misses_ = 0;
    int32_t row0_token_ = 0, row0_prev_[8] = {};
    RankState r_[2];
    int32_t *h_pos_ = nullptr, *h_next_ = nullptr, *keep_h_ = nullptr, *h_ids_ = nullptr, *d_ids_host_ = nullptr, *d_hist_ = nullptr;
    float *h_emb_ = nullptr, *h_x_ = nullptr, *d_x_host_ = nullptr, *h_rows_[2] = {}, *d_rows_[2] = {};
    float *r1_logits_host_ = nullptr, *r1_logits_dev0_ = nullptr, *r1_logits_dev1_ = nullptr;
    float *dspark_loc_[2] = {};
    int32_t* dspark_zero_keep_d1_ = nullptr;
    cudaEvent_t dspark_xq_ev_ = nullptr;
    uint32_t *h_join_ = nullptr, *d_join_ = nullptr;
    void *h_drawn_raw_ = nullptr, *d_drawn_raw_ = nullptr;
    size_t efirst_ = 0;
    std::vector<float*> erow_h_;
    std::vector<std::vector<uint8_t>> eraw_;
    std::vector<std::array<ngram::PleReader::Ticket, 2>> eread_;
    std::vector<int32_t> eids_, hist_, ids_cpu_;
    std::vector<uint32_t> erows_;
    std::vector<std::vector<int32_t>> h_ids_saved_;
    DsTpExpertStore::FetchPlan fetch_plan_;
    DsTpExpertStore::LayerLookup lk_fetch_[2];
    std::unique_ptr<Tp2Prefill> prefill_;
    kernels::SamplerParams sampling_{};
    core::HeadDraws draws_;
    std::shared_ptr<DsparkDrafter> drafter_;
    DsparkDraft last_drawn_{};
    core::ExpertMapTally map_tally_;
    Tp2RouteSkips route_;
};

Tp2Session::~Tp2Session() {
    if (full_graph_) full_graph_->abort_and_wait();
    auto drain = [&](int r) {
        RankState& rs = r_[r];
        if (drafter_ && r == drafter_card_ && rs.stream) drafter_->after_staging(rs.stream);
        for (cudaStream_t s : {rs.stream, rs.mix_st, rs.row_st, rs.eng_st, rs.br[0], rs.br[1]}) if (s) cudaStreamSynchronize(s);
    };
    if (m_.tp_worker().active()) m_.tp_worker().run_pair([&] { const core::OnDevice d(r_[0].dev); drain(0); }, [&] { drain(1); });
    else for (int r = 0; r < kTpRanks; ++r) { const core::OnDevice d(r_[r].dev); drain(r); }
    full_graph_.reset();
    if (DsTpExpertStore* ex = m_.tp_experts()) ex->log_tier_final();
    route_.report(g_.n_used);
    for (auto& reads : eread_) for (auto& t : reads) tp2_engram_finish(m_, t);
    prefill_.reset();
    if (drafter_) on_drafter([&] { drafter_.reset(); });
    free_rank(0);
    if (m_.tp_worker().active()) m_.tp_worker().run([&] { free_rank(1); });
    else { const core::OnDevice d(r_[1].dev); free_rank(1); }
    const core::OnDevice d(r_[0].dev);
    for (float* h : erow_h_) if (h) cudaFreeHost(h);
    for (void* p : {(void*) h_pos_, (void*) h_next_, (void*) keep_h_, (void*) h_emb_, (void*) h_x_, (void*) h_ids_,
                    (void*) h_rows_[0], (void*) h_rows_[1], (void*) h_join_, (void*) r1_logits_host_, h_drawn_raw_,
                    (void*) route_.h_held, (void*) route_.h_w}) if (p) cudaFreeHost(p);
}

void Tp2Session::free_rank(int rank) {
    RankState& rs = r_[rank];
    if (rank == 0) cudaSetDevice(rs.dev);
    rs.graphs.clear();
    for (size_t il = 0; il < rs.pk.size(); ++il) if (!rs.pk[il].empty()) rs.pk[il].trim(0, m_.kv_pool(rank));
    if (rs.fixed.backed() > 0) rs.fixed.trim(0, m_.kv_pool(rank));
    if (rank == 1 && m_.decode_iws(1).use_count() <= 2) m_.decode_iws(1).reset();
    rs.iws_hold.reset();
    for (void* p : rs.allocs) if (p) cudaFree(p);
    rs.allocs.clear();
    const auto d_ev = [](cudaEvent_t& e) { if (e) { cudaEventDestroy(e); e = nullptr; } };
    for (auto [ep, cnt] : std::array<std::pair<cudaEvent_t*, size_t>, 6>{{{rs.mix_ev, 4}, {rs.row_ev, 2}, {rs.br_ev, 6}, {rs.rows_done_ev, 2}, {&rs.eng_go, 1}, {&rs.feat_ev, 1}}})
        for (size_t i = 0; i < cnt; ++i) d_ev(ep[i]);
    if (rank == drafter_card_) d_ev(dspark_xq_ev_);
    for (cudaEvent_t& e : rs.eng_ev) d_ev(e);
    for (cudaStream_t* sp : {&rs.br[0], &rs.br[1], &rs.eng_st, &rs.row_st, &rs.mix_st, &rs.stream}) if (*sp) { cudaStreamDestroy(*sp); *sp = nullptr; }
}

bool Tp2Session::init(std::string& err) {
    if (!m_.tp2() || !m_.tp_experts()) { err = "deepseek41/tp2: model not in tensor mode"; return false; }
    const DsTpShardInfo& sh = m_.tp_shard();
    striped_head_ = sh.striped_head; split_shexp_ = sh.split_shexp;
    local_heads_ = sh.local_heads; local_groups_ = sh.local_groups;
    nf_full_ = g_.n_ff_exp * std::max(g_.n_shared, 1); nf_local_ = split_shexp_ ? sh.local_shexp_ff : nf_full_;
    local_vocab_ = striped_head_ ? (g_.n_vocab / 2) : g_.n_vocab;
    lat_b_ = ctxp::latent_row_bytes(fmt_); idx_b_ = ctxp::index_row_bytes(fmt_);
    for (const ExpertLayer& el : m_.pack().experts) {
        const bool ex = layer_is_exl3(el);
        has_exl3_ = has_exl3_ || ex; has_gguf_ = has_gguf_ || !ex; has_v8_ = has_v8_ || el.has_per_expert();
    }
    r_[0].rank = 0; r_[0].dev = m_.tp_device(0); r_[1].rank = 1; r_[1].dev = m_.tp_device(1);
    h_ids_saved_.assign((size_t) g_.n_layers, std::vector<int32_t>((size_t) kTpLookupK, -1));
    ids_cpu_.assign((size_t) kTpLookupK, -1);
    const core::OnDevice here(r_[0].dev);
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    const size_t n = (size_t) g_.n_embd, cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
    const EngramInfo& en = m_.pack().engram;
    eids_.resize((size_t) en.hash.n_cols() * kMaxT); erows_.resize(eids_.size());
    eraw_.assign(en.layers.size(), std::vector<uint8_t>(eids_.size() * en.row_bytes)); eread_.resize(en.layers.size());
    if (!en.layers.empty()) efirst_ = (size_t) (std::min_element(en.layers.begin(), en.layers.end()) - en.layers.begin());
    for (size_t k = 0; k < en.layers.size(); ++k) {
        float* h = nullptr;
        if (cudaHostAlloc((void**) &h, cols * kMaxT * sizeof(float), kMapped) != cudaSuccess) { err = "deepseek41/tp2: OOM Engram rows"; return false; }
        erow_h_.push_back(h);
    }
    const bool h_ok =
        cudaHostAlloc((void**) &h_pos_, (size_t) g_.n_layers * kPosStride * 4, cudaHostAllocPortable) == cudaSuccess &&
        cudaHostAlloc((void**) &h_next_, (size_t) kMaxT * 4, cudaHostAllocPortable) == cudaSuccess &&
        cudaHostAlloc((void**) &keep_h_, 16, cudaHostAllocPortable) == cudaSuccess &&
        cudaHostAlloc((void**) &h_emb_, n * kMaxT * 4, cudaHostAllocPortable) == cudaSuccess &&
        cudaHostAlloc((void**) &h_x_, (size_t) kMaxT * n * 4, kMapped) == cudaSuccess &&
        cudaHostAlloc((void**) &h_ids_, (size_t) kTpLookupK * 4, kMapped) == cudaSuccess &&
        cudaHostAlloc((void**) &h_rows_[0], (size_t) kTpLookupK * n * 4, kMapped) == cudaSuccess &&
        cudaHostAlloc((void**) &h_rows_[1], (size_t) kTpLookupK * n * 4, kMapped) == cudaSuccess &&
        cudaHostAlloc((void**) &h_join_, 64, kMapped) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &d_ids_host_, h_ids_, 0) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &d_rows_[0], h_rows_[0], 0) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &d_rows_[1], h_rows_[1], 0) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &d_join_, h_join_, 0) == cudaSuccess;
    if (!h_ok) { (void) cudaGetLastError(); err = "deepseek41/tp2: OOM pinned/mapped host staging"; return false; }
    *keep_h_ = 0; *h_join_ = 0; std::fill_n(h_ids_, kTpLookupK, kIdPending);
    route_.open(m_.tiers().route, m_.tp_experts()->is_frozen(), g_.n_layers);
    if ((route_.prior > 0.0f && cudaHostAlloc((void**) &route_.h_held, (size_t) g_.n_layers * (size_t) g_.n_expert * 4, cudaHostAllocPortable) != cudaSuccess) ||
        ((route_.tail > 0 || route_.stats.on) && (cudaHostAlloc((void**) &route_.h_w, (size_t) kTpLookupK * 4, kMapped) != cudaSuccess ||
                             cudaHostGetDevicePointer((void**) &route_.d_w_host, route_.h_w, 0) != cudaSuccess))) {
        (void) cudaGetLastError(); err = "deepseek41/tp2: OOM lossy routing staging"; return false;
    }
    if (striped_head_ && m_.tp_dec(0).link == kernels::TpLink::Host) {
        const size_t bytes = (size_t) kMaxT * (size_t) local_vocab_ * sizeof(float);
        if (cudaHostAlloc((void**) &r1_logits_host_, bytes, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &r1_logits_dev0_, r1_logits_host_, 0) != cudaSuccess) {
            (void) cudaGetLastError(); err = "deepseek41/tp2: OOM host-link logits"; return false;
        }
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaHostGetDevicePointer((void**) &r1_logits_dev1_, r1_logits_host_, 0) == cudaSuccess; if (!ok1) (void) cudaGetLastError(); });
        if (!ok1) { err = "deepseek41/tp2: cannot map host-link logits on GPU " + std::to_string(r_[1].dev); return false; }
    }
    draws_.init(g_.n_vocab, [this](size_t bytes) -> void* {
        void* v = nullptr; const core::OnDevice d0(r_[0].dev);
        if (cudaMalloc(&v, bytes) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
        r_[0].allocs.push_back(v); return v;
    });
    if (!init_drafter(err) || !init_rank(0, err)) return false;
    bool ok1 = false; std::string e1;
    m_.tp_worker().run([&] { ok1 = init_rank(1, e1); });
    if (!ok1) { err = e1; return false; }
    fused_on_ = tp2_fused_enabled(); wire_ = tp2_wire_format();
    if (tp2_full_graph_enabled()) {
        auto mk = [](const RankState& s) -> Tp2GraphRank {
            return {s.rank, s.dev, s.stream, s.mix_st, {s.br[0], s.br[1]}, {s.mix_ev[0], s.mix_ev[1], s.mix_ev[2], s.mix_ev[3]}, {s.br_ev[0], s.br_ev[1], s.br_ev[2], s.br_ev[3], s.br_ev[4], s.br_ev[5]}, s.feat_ev, s.dpos, s.rids, s.idx_ids, s.idx_n, s.cand, s.cand_n, {s.freq[0], s.freq[1]}, s.x, s.x2, s.cur, s.normed, s.attn_out, s.sh_out, s.coef_a, {s.coef_f[0], s.coef_f[1]}, s.hc_ws, s.rlogits, s.rw, s.kvraw, s.qr, s.q, s.attn, s.oa, s.mws, s.sh_g, s.sh_u, s.sh_h, s.ex_rows, s.dfeat, s.iws, s.xq, s.xq2, s.cws, s.sh_q1, s.sh_q2, s.ex_scr, &s.cws_l, &s.ring, &s.comp_kv, &s.comp_ik, &s.st_kv, &s.st_sc, &s.erow_d, &s.ekv, &s.eq8, {s.rope[0], s.rope[1]}};
        };
        full_graph_ = std::make_unique<Tp2FullGraph>(m_, m_.tp_experts(), &route_, wire_, ctx_, fmt_, local_heads_, local_groups_, split_shexp_, nf_local_, nf_full_, drafter_.get(), drafter_card_, feat_first_, feat_last_, h_x_, d_x_host_, h_rows_[0], d_rows_[0]);
        if (!full_graph_->init(mk(r_[0]), mk(r_[1]), has_v8_, has_gguf_, err)) return false;
    }
    return true;
}

bool Tp2Session::init_drafter(std::string& err) {
    if (!m_.tiers().draft || m_.pack().dspark.empty()) return true;
    drafter_card_ = (m_.tiers().drafter_device == m_.tp_device(1)) ? 1 : 0;
    drafter_dev_ = m_.tp_device(drafter_card_);
    bool ok = true; std::string e;
    on_drafter([&] {
        drafter_ = m_.shared_drafter().lock();
        if (!drafter_) {
            drafter_ = DsparkDrafter::create(m_, drafter_dev_, dspark_ranking_path(m_.tiers().profile_dir), m_.tiers().draft_experts, 1, e);
            if (!drafter_) { ok = false; return; }
            m_.shared_drafter() = drafter_;
            basalt::log::info("basalt deepseek41", "tp2 drafter on GPU %d: %.2f GiB, %s", drafter_dev_,
                              (double) drafter_->device_bytes() / (1ull << 30), drafter_->kept().c_str());
        }
        if ((dwin_ = drafter_->open_window()) < 0) { e = "deepseek41/tp2: no free drafter window"; ok = false; return; }
        for (int il = 0; il < g_.n_layers; ++il)
            if (drafter_->feature_slot(il) >= 0) { if (feat_first_ < 0) feat_first_ = il; feat_last_ = il; }
        if (drafter_->tp_striped_head()) {
            drafter_->set_tp_head_hook([this](const void* xq, int nc, float* out, void* st, std::string& he) {
                const int d0 = drafter_card_, d1 = 1 - d0;
                return tp2_run_dspark_striped_head(m_, d0, r_[0].dev, r_[1].dev, r_[d1].stream, r_[d1].xq,
                                                   dspark_loc_[0], dspark_loc_[1], r1_logits_dev0_, r1_logits_dev1_,
                                                   dspark_xq_ev_, dspark_zero_keep_d1_, xq, nc, out, st, he);
            });
        }
    });
    if (!ok) err = e;
    return ok;
}

bool Tp2Session::init_rank(int rank, std::string& err) {
    RankState& rs = r_[rank];
    if (rank == 0) cudaSetDevice(rs.dev);
    if (!tp2_init_rank_streams(rank, rs.dev, drafter_ && rank == drafter_card_, rs.stream, rs.mix_st, rs.row_st,
                               rs.eng_st, rs.br, rs.mix_ev, rs.row_ev, rs.br_ev, rs.rows_done_ev, rs.eng_go,
                               rs.feat_ev, err)) return false;
    const int nl = g_.n_layers;
    rs.graphs.open(nl);
    uint8_t* fixed = static_cast<uint8_t*>(rs.fixed.add_fixed(tp2_fixed_bytes(m_), err));
    if (!fixed) return false;
    auto carve = [&](uint64_t b) { uint8_t* p = fixed; fixed += align256(b); return p; };
    rs.dpos = reinterpret_cast<int32_t*>(carve((uint64_t) nl * (uint64_t) kPosStride * 4ull));
    rs.ring.assign((size_t) nl, nullptr); rs.comp_kv.assign((size_t) nl, nullptr); rs.comp_ik.assign((size_t) nl, nullptr);
    rs.pk.resize((size_t) nl); rs.st_kv.assign((size_t) nl, nullptr); rs.st_sc.assign((size_t) nl, nullptr); rs.cws_l.assign((size_t) nl, nullptr);
    for (int il = 0; il < nl; ++il) {
        rs.ring[(size_t) il] = carve((uint64_t) kWindowSlots * (uint64_t) win_row_bytes(fmt_));
        const int ratio = g_.compress_ratio[(size_t) il];
        if (ratio && tp2_kv_source(il) == il) {
            const int64_t cap = (int64_t) ctx_ / ratio + 1;
            rs.comp_kv[(size_t) il] = static_cast<uint8_t*>(rs.pk[(size_t) il].add(lat_b_, cap, err));
            rs.comp_ik[(size_t) il] = rs.comp_kv[(size_t) il] ? static_cast<uint8_t*>(rs.pk[(size_t) il].add(idx_b_, cap, err)) : nullptr;
            if (!rs.comp_ik[(size_t) il]) return false;
            rs.st_kv[(size_t) il] = reinterpret_cast<float*>(carve((uint64_t) ratio * (uint64_t) kLatent * 4ull));
            rs.st_sc[(size_t) il] = reinterpret_cast<float*>(carve((uint64_t) ratio * (uint64_t) kLatent * 4ull));
            rs.cws_l[(size_t) il] = carve(compress_workspace_bytes());
        }
    }
    if (!rs.buf(rs.freq[0], kRopePairs) || !rs.buf(rs.freq[1], kRopePairs) ||
        !tp2_init_rope_and_iws(m_, rank, rs.dev, ctx_, rs.freq, rs.rope, rs.iws_hold, rs.iws, err)) return false;

    const size_t n = (size_t) g_.n_embd, cols = (size_t) m_.pack().engram.hash.n_cols() * 256, routed = (size_t) kTpLookupK;
    const size_t xq_b = std::max<size_t>({kernels::native_q8_1_bytes(kAttnEmbd, kMaxT), attn_out_scratch_bytes(kMaxT, local_groups_), 1u << 16});
    const size_t q8_b = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), kMaxT), 1u << 16);
    const size_t ex_scr_b = std::max(kernels::native_expert_scratch_bytes(routed, g_.n_ff_exp),
                                     has_exl3_ ? kernels::exl3_expert_scratch_bytes(routed, g_.n_embd, g_.n_ff_exp) : 0);
    const bool run_shexp = (rank == 0 || split_shexp_);
    const int nf = run_shexp ? (split_shexp_ ? nf_local_ : nf_full_) : 0;
    uint8_t *q8p = nullptr, *xqp = nullptr, *xq2p = nullptr, *cwsp = nullptr, *ex_xqp = nullptr, *ex_xfp = nullptr,
            *ex_scrp = nullptr, *ex_plp = nullptr, *ex_pl2p = nullptr, *sq1 = nullptr, *sq2 = nullptr, *am_wsp = nullptr;
    bool ok = rs.buf(rs.x, 4 * n * kMaxT) && rs.buf(rs.x2, 4 * n * kMaxT) && rs.buf(rs.cur, n * kMaxT) &&
              rs.buf(rs.normed, n * kMaxT) && rs.buf(rs.attn_out, n * kMaxT) && rs.buf(rs.sh_out, n * kMaxT) &&
              rs.buf(rs.ffn_sum, n * kMaxT) && rs.buf(rs.coef_a, kHcCoef * kMaxT) && rs.buf(rs.coef_f[0], kHcCoef * kMaxT) &&
              rs.buf(rs.coef_f[1], kHcCoef * kMaxT) && rs.buf(rs.hc_ws, hc_mixes_workspace_floats(kMaxT)) &&
              rs.buf(rs.rlogits, (size_t) g_.n_expert * kMaxT) && rs.buf(rs.rw, routed) && rs.buf(rs.rids, routed) &&
              rs.buf(rs.kvraw, (size_t) kMaxT * kLatent) && rs.buf(rs.qr, (size_t) kMaxT * kAttnQRank) &&
              rs.buf(rs.q, (size_t) kMaxT * (size_t) local_heads_ * kAttnHeadDim) &&
              rs.buf(rs.attn, (size_t) kMaxT * (size_t) local_heads_ * kAttnHeadDim) &&
              rs.buf(rs.oa, attn_out_scratch_floats(kMaxT, local_groups_)) &&
              rs.buf(rs.mws, sparse_mqa_workspace_floats(kMaxT, kTopK) + 64) &&
              rs.buf(rs.idx_ids, (size_t) kMaxT * kTopK) && rs.buf(rs.idx_n, kMaxT) &&
              rs.buf(rs.cand, (size_t) kMaxT * kMaxCandBlocks) && rs.buf(rs.cand_n, kMaxT) &&
              rs.buf(rs.zero_row, n, true) && rs.buf(rs.ex_rows, routed * n, true) && rs.buf(rs.keep_d, 1, true) &&
              rs.buf(q8p, q8_b) && rs.buf(xqp, xq_b) && rs.buf(xq2p, std::max<size_t>(q_path_scratch_bytes(kMaxT), 1u << 16)) &&
              rs.buf(cwsp, compress_workspace_bytes()) && rs.buf(ex_scrp, ex_scr_b) &&
              rs.buf(ex_plp, tp2_plan_buffer_bytes(has_v8_)) && rs.buf(ex_pl2p, tp2_plan_buffer_bytes(has_v8_)) &&
              (!has_gguf_ || rs.buf(ex_xqp, kernels::native_q8_1_bytes(g_.n_embd, kMaxT))) &&
              (!has_exl3_ || rs.buf(ex_xfp, (size_t) kMaxT * n * sizeof(float))) && rs.buf(rs.row_ss, kDs41TpRowSsFloats, true) && rs.buf(rs.row_cnt, kDs41TpRowCntWords, true);
    rs.q8 = q8p; rs.xq = xqp; rs.xq2 = xq2p; rs.cws = cwsp; rs.ex_xq = ex_xqp; rs.ex_xf32 = ex_xfp; rs.ex_scr = ex_scrp; rs.ex_plan = ex_plp; rs.ex_plan2 = ex_pl2p;
    if (ok) ok = cudaMemset(rs.idx_ids, 0xff, (size_t) kMaxT * kTopK * 4) == cudaSuccess;
    if (ok && run_shexp) {
        ok = rs.buf(rs.sh_g, (size_t) nf * kMaxT) && rs.buf(rs.sh_u, (size_t) nf * kMaxT) && rs.buf(rs.sh_h, (size_t) nf * kMaxT) &&
             rs.buf(sq1, kernels::native_q8_1_bytes(kAttnEmbd, kMaxT)) && rs.buf(sq2, kernels::native_q8_1_bytes(nf, kMaxT));
        rs.sh_q1 = sq1; rs.sh_q2 = sq2;
    }
    if (ok && rank == 0) {
        ok = rs.buf(rs.logits, (size_t) kMaxT * (size_t) g_.n_vocab) &&
             (!striped_head_ || rs.buf(rs.local_logits, (size_t) kMaxT * (size_t) local_vocab_)) &&
             rs.buf(rs.am_dev, kMaxT) && rs.buf(am_wsp, argmax_workspace_bytes(), true) &&
             rs.buf(rs.lp_buf, kernels::row_logprobs_scratch_floats(kMaxT, g_.n_vocab) + (size_t) kMaxT * (kernels::kLogprobStride + 1));
        rs.am_ws = am_wsp;
    } else if (ok && rank == 1 && striped_head_) {
        ok = rs.buf(rs.local_logits, (size_t) kMaxT * (size_t) local_vocab_);
    }
    if (ok && route_.prior > 0.0f) ok = rs.buf(route_.d_held[rank], (size_t) nl * (size_t) g_.n_expert);
    if (ok && drafter_ && rank == drafter_card_) ok = rs.buf(rs.dfeat, (size_t) drafter_->feature_floats() * (size_t) kDsparkWindow);
    if (ok && drafter_ && drafter_->tp_striped_head()) {
        ok = rs.buf(dspark_loc_[rank], (size_t) kDsparkBlock * (size_t) local_vocab_) &&
             (rank == drafter_card_ ? cudaEventCreateWithFlags(&dspark_xq_ev_, cudaEventDisableTiming) == cudaSuccess
                                    : rs.buf(dspark_zero_keep_d1_, 1, true));
    }
    for (size_t k = 0; ok && k < m_.pack().engram.layers.size(); ++k) {
        float *d = nullptr, *ekv = nullptr; uint8_t* eq = nullptr; cudaEvent_t ev = nullptr;
        ok = cudaHostGetDevicePointer((void**) &d, erow_h_[k], 0) == cudaSuccess &&
             rs.buf(ekv, 5 * n * kMaxT) && rs.buf(eq, kernels::native_q8_1_bytes((int) cols, kMaxT)) &&
             cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
        rs.erow_d.push_back(d); rs.ekv.push_back(ekv); rs.eq8.push_back(eq); rs.eng_ev.push_back(ev);
    }
    if (!ok) { (void) cudaGetLastError(); err = "deepseek41/tp2: OOM initializing GPU " + std::to_string(rs.dev); return false; }
    return true;
}

bool Tp2Session::ensure_all_positions(int64_t pos, std::string& err) {
    for (int r = 0; r < kTpRanks; ++r)
        if (!tp2_ensure_positions_rank(m_, r, r_[r].fixed, r_[r].pk, r_[r].backed_pos, r_[r].pool_short, pos, err)) return false;
    return true;
}

model::Result Tp2Session::kv_back(int64_t pos) {
    if (pos > m_.context()) return {model::Status::Refused, "deepseek41/tp2: positions past context"};
    std::string e;
    if (ensure_all_positions(pos, e)) return {};
    return {r_[0].pool_short || r_[1].pool_short ? model::Status::Refused : model::Status::Error, e};
}

void Tp2Session::kv_trim(int64_t pos) {
    const int64_t keep = std::max<int64_t>(0, pos);
    for (int r = 0; r < kTpRanks; ++r) tp2_trim_to_rank(m_, r, r_[r].fixed, r_[r].pk, r_[r].backed_pos, keep);
    kv_valid_ = std::min(kv_valid_, keep);
    if ((int64_t) hist_.size() > keep) {
        hist_.resize((size_t) keep);
        if (keep < whole_from_) whole_from_ = 0;
        feat_n_ = 0; staged_ = false; last_drawn_.drawn = false;
        if (drafter_) on_drafter([&] { drafter_->forget_from(dwin_, keep); });
    }
}

model::Result Tp2Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (save) {
        if (!prefillp::may_save(pos, whole_from_)) return {model::Status::Error, "deepseek41/tp2: cannot save inside short prefill rows"};
        sync_rewind(pos);
    }
    tp2_turn_regions(m_, r_[0].ring, r_[0].st_kv, r_[0].st_sc, s.regions); s.stream = r_[0].stream;
    tp2_turn_regions(m_, r_[1].ring, r_[1].st_kv, r_[1].st_sc, s.peer_regions);
    s.peer_stream = r_[1].stream; s.peer_device = r_[1].dev; return {};
}

model::Result Tp2Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos > kv_valid_) return {model::Status::Error, "deepseek41/tp2: cannot restore past valid KV cells"};
    r_[0].win_n = r_[1].win_n = 0; whole_from_ = 0;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    feat_n_ = 0; staged_ = false; last_drawn_.drawn = false;
    if (drafter_) on_drafter([&] { drafter_->forget_from(dwin_, pos); });
    return {};
}

model::Result Tp2Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t pos) {
    std::string e;
    if (!ensure_all_positions(pos, e)) return {model::Status::Error, e};
    const std::vector<core::PooledKv>* const pk[2] = {&r_[0].pk, &r_[1].pk};
    const std::vector<uint8_t*>* const ck[2] = {&r_[0].comp_kv, &r_[1].comp_kv};
    const std::vector<uint8_t*>* const ci[2] = {&r_[0].comp_ik, &r_[1].comp_ik};
    model::Result res = tp2_restore_cells(m_, r_[0].stream, r_[1].stream, pk, ck, ci, kv);
    if (!res.ok()) return res;
    kv_valid_ = pos; feat_n_ = 0; staged_ = false; last_drawn_.drawn = false; has_sampling_ = false;
    if (drafter_) on_drafter([&] { drafter_->reset(dwin_); });
    return {};
}

void Tp2Session::end_prompt() {
    last_drawn_.drawn = false; has_sampling_ = false;
    if (!prefill_) return;
    prefill_->cancel_ahead();
    m_.tp_worker().run_pair([&] { const core::OnDevice d(r_[0].dev); if (r_[0].stream) cudaStreamSynchronize(r_[0].stream); },
                            [&] { if (r_[1].stream) cudaStreamSynchronize(r_[1].stream); });
    prefill_.reset();
}

void Tp2Session::prepare_row0(int32_t token, int64_t pos) {
    drop_row0(); std::string e;
    if ((int64_t) hist_.size() < pos || !m_.embedding_row(token, h_emb_, e)) return;
    if (!m_.pack().engram.layers.empty()) {
        tp2_engram_issue(m_, hist_, &token, 1, pos, 0, 0, true, efirst_, eids_, erows_, eraw_, eread_, nullptr);
        tp2_engram_issue(m_, hist_, &token, 1, pos, 0, 0, false, efirst_, eids_, erows_, eraw_, eread_, nullptr);
    }
    engram_prev(pos, row0_prev_); row0_token_ = token; row0_pos_ = pos; row0_ = true;
}

bool Tp2Session::take_row0(int32_t token, int64_t pos) {
    int32_t prev[8] = {0}; engram_prev(pos, prev);
    if (row0_ && token == row0_token_ && pos == row0_pos_ &&
        std::equal(prev, prev + m_.pack().engram.hash.n_gram - 1, row0_prev_)) { row0_ = false; return true; }
    drop_row0(); return false;
}

void Tp2Session::recover_pair(std::string& err) {
    if (full_graph_) full_graph_->abort_and_wait();
    m_.tp_gate().abort(); kernels::tp_sync_abort(m_.tp_dec(0)); kernels::tp_sync_abort(m_.tp_dec(1));
    std::string rec_err;
    if (!kernels::tp_sync_recover(&m_.tp_dec(0), 2000, rec_err)) {
        basalt::log::error("basalt deepseek41", "tp2 sync recover failed: %s", rec_err.c_str());
        if (!err.empty()) err += "; ";
        err += rec_err;
    }
    auto drain = [&](int r) {
        for (cudaStream_t s : {r_[r].stream, r_[r].mix_st, r_[r].row_st, r_[r].eng_st, r_[r].br[0], r_[r].br[1]})
            if (s) (void) cudaStreamSynchronize(s);
        r_[r].graphs.clear(); if (r_[r].row_cnt) (void) cudaMemset(r_[r].row_cnt, 0, kDs41TpRowCntWords * sizeof(uint32_t));
    };
    m_.tp_worker().run_pair([&] { const core::OnDevice d(r_[0].dev); drain(0); }, [&] { drain(1); });
    if (full_graph_) full_graph_->reset_after_recover();
    if (DsTpExpertStore* ex = m_.tp_experts()) ex->sync_async_ops(m_.tp_worker());
    r_[0].rows_done_armed[0] = r_[0].rows_done_armed[1] = false;
    std::fill_n(h_ids_, kTpLookupK, kIdPending);
    ids_read_ = false; staged_ = false; m_.tp_gate().reset(); drop_row0();
}

void Tp2Session::sync_rewind(int64_t pos) {
    last_drawn_.drawn = false;
    if (pos == 0) { whole_from_ = 0; kv_valid_ = 0; has_sampling_ = false; last_head_T_ = 0; head_full_ = true; }
    if (prefill_ && (pos == 0 || (int64_t) hist_.size() > pos)) prefill_->cancel_ahead();
    for (int r = 0; r < kTpRanks; ++r) {
        RankState& rs = r_[r];
        tp2_commit_window_rank(m_, r, rs.win_pos0, rs.win_n, pos, rs.dpos, rs.st_kv, rs.st_sc, rs.comp_kv, rs.comp_ik, rs.cws_l, rs.freq[1], rs.stream);
        rs.win_n = 0;
        if (pos == 0) tp2_trim_to_rank(m_, r, rs.fixed, rs.pk, rs.backed_pos, m_.keep_positions(rs.backed_pos));
    }
    if (pos == 0 && drafter_) on_drafter([&] { drafter_->reset(dwin_); });
    if (pos > 0 && (int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
}

bool Tp2Session::await_ids(cudaStream_t st, int n_ids) {
    if (ids_read_) return cudaStreamSynchronize(st) == cudaSuccess;
    ids_read_ = true; (void) cudaStreamQuery(st);
    const volatile int32_t* ids = h_ids_;
    {
        core::window_sync::HostSpin spin;
        for (int s = 0; s < (1 << 22); ++s) {
            bool all = true;
            for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
            if (all) { std::atomic_thread_fence(std::memory_order_acquire); return true; }
            platform::cpu_relax();
        }
    }
    return core::window_sync::host_sync(st) == cudaSuccess;
}

bool Tp2Session::run_layer_phase_a(RankState& rs, int il, int T, const std::vector<size_t>& eng_here, std::string& err) {
    const int r = rs.rank, n = g_.n_embd;
    if (!tp2_run_engram_stage(m_, r, il, T, n, eng_here, rs.erow_d, rs.eq8, rs.ekv, rs.x, rs.stream, err)) return false;
    if (drafter_ && r == drafter_card_) {
        if (il == feat_first_) drafter_->after_staging(rs.stream);
        if (const int slot = drafter_->feature_slot(il); slot >= 0)
            dspark_hc_mean(rs.x, T, n, rs.dfeat + (size_t) slot * (size_t) n, drafter_->feature_floats(), rs.stream);
    }
    // The Engram input and the drafter's tap above change stream or wait per window, so they stay ahead of the graph.
    if (!in_prompt_)
        if (const core::CapturedGraph* gr = rs.graphs.get(T, il, Tp2GraphCache::kPhaseA, rs.stream, [&](std::string& e) { return phase_a_body(rs, il, T, false, e); })) {
            if (!m_.tp_gate().arrive(r)) { err = "deepseek41/tp2: launch gate aborted before attn AR"; return false; }
            if (!gr->launch(rs.stream, err)) { rs.graphs.disable(); return false; }
            (void) cudaStreamQuery(rs.stream);
            return true;
        }
    if (!phase_a_body(rs, il, T, true, err)) return false;
    (void) cudaStreamQuery(rs.stream);
    return true;
}

// A layer from the attention collapse to the shared expert. It only enqueues, and every stream it forks joins rs.stream
// again, so it can be captured; then the caller meets the peer at the launch gate (`gate` false).
bool Tp2Session::phase_a_body(RankState& rs, int il, int T, bool gate, std::string& err) {
    const int r = rs.rank, n = g_.n_embd;
    const float* pre_prev = il > 0 ? rs.coef_f[(il - 1) & 1] : nullptr;
    HcArgs hca{n, 1e-20f, g_.hc_eps, g_.sinkhorn_iters};
    RouterArgs ra{}; ra.n_expert = g_.n_expert; ra.n_embd = n; ra.k = g_.n_used; ra.weight_scale = g_.weight_scale;
    if (route_.live && route_.prior > 0.0f) { ra.prior = route_.prior; ra.held.add(route_.d_held[r] + (size_t) il * (size_t) g_.n_expert); }

    if (!after_ev(rs.stream, rs.mix_st, rs.mix_ev[0])) { err = "deepseek41/tp2: mix fork failed"; return false; }
    if (pre_prev) {
        if (!fuse_next_attn(il - 1, T)) hc_pre_rms_norm(rs.x, pre_prev, kHcCoef, wf(r, il, "attn_norm.weight"), T, n, g_.rms_eps, rs.cur, rs.normed, rs.stream);
    } else {
        if (engram_at(0)) for (int t = 0; t < T; ++t) copy_rows(rs.x + (size_t) t * kHcMult * (size_t) n, rs.cur + (size_t) t * (size_t) n, n, rs.stream);
        rms_norm(rs.cur, wf(r, il, "attn_norm.weight"), T, n, g_.rms_eps, rs.normed, rs.stream);
    }
    if (!pre_prev && !need_x0()) broadcast_streams(rs.cur, rs.x, T, n, rs.mix_st);
    hc_mixes(rs.x, wf(r, il, "hc_attn_fn.weight"), wf(r, il, "hc_attn_scale.weight"), wf(r, il, "hc_attn_base.weight"), T, hca, rs.hc_ws, rs.coef_a, rs.mix_st);
    if (cudaEventRecord(rs.mix_ev[1], rs.mix_st) != cudaSuccess || (gate && !m_.tp_gate().arrive(r))) {
        err = "deepseek41/tp2: mix event or launch gate aborted before attn AR"; return false;
    }
    if (!tp2_run_attention(m_, r, il, T, ctx_, fmt_, local_heads_, local_groups_, rs.dpos, rs.normed, rs.xq, rs.xq2,
                           rs.kvraw, rs.qr, rs.q, rs.attn, rs.oa, rs.mws, rs.iws, rs.cws, rs.cws_l, rs.ring,
                           rs.comp_kv, rs.comp_ik, rs.st_kv, rs.st_sc, rs.freq, rs.rope, rs.idx_ids, rs.idx_n,
                           rs.cand, rs.cand_n, rs.attn_out, rs.br, rs.br_ev, rs.stream, err)) return false;
    if (!tp2_phase_a_ar_hc(can_fuse_ar_hc(T), wire_, T, n, rs.attn_out, rs.x, rs.coef_a, rs.x2, m_.tp_dec(r), rs.mix_ev[1], rs.stream, err)) return false;
    if (!after_ev(rs.stream, rs.mix_st, rs.mix_ev[2])) { err = "deepseek41/tp2: ffn mix fork failed"; return false; }
    hc_mixes(rs.x2, wf(r, il, "hc_ffn_fn.weight"), wf(r, il, "hc_ffn_scale.weight"), wf(r, il, "hc_ffn_base.weight"), T, hca, rs.hc_ws, rs.coef_f[il & 1], rs.mix_st);
    if (cudaEventRecord(rs.mix_ev[3], rs.mix_st) != cudaSuccess) { err = "deepseek41/tp2: ffn mix ev failed"; return false; }
    hc_pre_rms_norm(rs.x2, rs.coef_a, kHcCoef, wf(r, il, "ffn_norm.weight"), T, n, g_.rms_eps, rs.cur, rs.normed, rs.stream);
    if (!after_ev(rs.stream, rs.row_st, rs.row_ev[0])) { err = "deepseek41/tp2: row fork failed"; return false; }
    if (r == 0) copy_rows(rs.normed, d_x_host_, T * n, rs.row_st);
    if (rs.ex_xq) kernels::quantize_q8_1_rows(rs.normed, T, n, rs.ex_xq, rs.row_st);
    if (rs.ex_xf32) kernels::exl3_copy_rows(rs.normed, (float*) rs.ex_xf32, (int64_t) T * n, rs.row_st);
    if (cudaEventRecord(rs.row_ev[1], rs.row_st) != cudaSuccess) { err = "deepseek41/tp2: row ev failed"; return false; }
    route_rows(*m_.tp_tensor(r, il, "ffn_gate_inp.weight"), rs.normed, wf(r, il, "exp_probs_b.bias"), T, ra, rs.rlogits, rs.rids, rs.rw, rs.stream);
    if (cudaStreamWaitEvent(rs.stream, rs.row_ev[1], 0) != cudaSuccess) { err = "deepseek41/tp2: row join failed"; return false; }
    if (r == 0 && route_.copies_weights(in_prompt_)) copy_words(rs.rw, route_.d_w_host, T * g_.n_used, rs.stream);   // the ids land last
    if (r == 0) copy_words(rs.rids, d_ids_host_, T * g_.n_used, rs.stream);
    if (cudaStreamWaitEvent(rs.stream, rs.mix_ev[3], 0) != cudaSuccess) { err = "deepseek41/tp2: ffn mix join failed"; return false; }
    return tp2_launch_shared_expert(m_, r, il, T, split_shexp_, nf_local_, nf_full_, rs.normed, rs.sh_q1, rs.sh_q2, rs.sh_g, rs.sh_u, rs.sh_h, rs.sh_out, rs.stream, err);
}

bool Tp2Session::run_layer_phase_b(RankState& rs, int il, int T, const int32_t* ids, const int32_t* ids_cpu,
                                   const DsTpExpertStore::LayerLookup& lk, bool has_cpu, bool obs_fetch, int cpu_slot,
                                   int bank_slot, uint32_t jval, int& fetch_busy_out, std::string& err) {
    DsTpExpertStore* ex = m_.tp_experts(); const int r = rs.rank, n = g_.n_embd, K = g_.n_used, n_ids = T * K;
    WindowRowPtrs rp{}; core::JoinWord jw; DsTpCpuShare cpu;   // on any way out the workers end first, then the word frees the stream
    if (r == 0 && has_cpu && !cpu.start(ex, il, h_x_, ids_cpu, T, h_rows_[cpu_slot], err)) return false;   // they compute while this rank launches
    auto disp = [&](const DsTpExpertStore::LayerLookup& l, bool f, std::string& e) { return tp2_dispatch_routed_local(m_, il, T, ids, l, rs.ex_xq, rs.ex_xf32, rs.ex_scr, f ? rs.ex_plan2 : rs.ex_plan, rs.ex_rows, rs.stream, e); };
    if (!ds_tp_detail::run_phase_b_routed(ex, r, bank_slot, g_.n_expert, n_ids, n, ids, lk, lk_fetch_[r], fetch_plan_, rs.ex_rows, d_rows_[cpu_slot], rs.zero_row, rp.p, rs.stream, disp, err)) return false;
    if (r == 0 && has_cpu) { jw.word = h_join_; jw.value = jval; jw.armed = true; kernels::wait_word(d_join_, jw.value, rs.stream); }
    weighted_sum_window(rp, rs.rw, T, K, n, rs.ffn_sum, rs.stream, (r == 0 || split_shexp_) ? rs.sh_out : nullptr);
    if (r == 0 && has_cpu) {
        if (cudaEventRecord(rs.rows_done_ev[cpu_slot], rs.stream) != cudaSuccess) { err = "deepseek41/tp2: rows_done_ev failed"; return false; }
        rs.rows_done_armed[cpu_slot] = true;
        cpu.finish();
        if (obs_fetch && fetch_plan_.count(0) > 0) fetch_busy_out = ex->query_fetch_busy(0, bank_slot);
        jw.raise();
    }
    const auto tail = [&](std::string& e) { return tp2_phase_b_tail(can_fuse_ar_hc(T), fuse_next_attn(il, T), wire_, T, n, rs.ffn_sum, rs.x2, rs.coef_f[il & 1], rs.x, il + 1 < g_.n_layers ? wf(r, il + 1, "attn_norm.weight") : nullptr, g_.rms_eps, rs.cur, rs.normed, m_.tp_dec(r), rs.stream, e, rs.row_ss, rs.row_cnt); };
    const core::CapturedGraph* gr = in_prompt_ ? nullptr : rs.graphs.get(T, il, Tp2GraphCache::kTail, rs.stream, tail);
    // Synchronize host arrival before AR #2 so neither GPU spins past TpSync's 1s timeout during CPU misses.
    if (!m_.tp_gate().arrive(r)) { err = "deepseek41/tp2: launch gate aborted before FFN AR"; return false; }
    if (r == 1 && obs_fetch && fetch_plan_.count(1) > 0) fetch_busy_out = ex->query_fetch_busy(1, bank_slot);
    if (!gr && !tail(err)) return false;
    if (gr && !gr->launch(rs.stream, err)) { rs.graphs.disable(); return false; }
    (void) cudaStreamQuery(rs.stream);
    return true;
}

bool Tp2Session::run_head(int T, bool want_full_logits, int32_t* next, float* logits_out, std::string& err) {
    const int n = g_.n_embd, V = g_.n_vocab;
    *keep_h_ = want_full_logits ? 0 : 1;
    auto head_rank = [&](int r, std::string& er) -> bool {
        RankState& rs = r_[r];
        if (!striped_head_ && r == 1) return true;
        hc_pre(rs.x, rs.coef_f[(g_.n_layers - 1) & 1], kHcCoef, T, n, rs.cur, rs.stream);
        const DevTensor *on = m_.tp_global(r, "output_norm.weight"), *hd = m_.tp_global(r, "output.weight");
        if (!on || !hd || !hd->ptr) { er = "deepseek41/tp2: missing output norm or head weight"; return false; }
        rms_norm(rs.cur, (const float*) on->ptr, T, n, g_.rms_eps, rs.normed, rs.stream);
        if (!striped_head_) {
            dense_f32(*hd, rs.normed, rs.q8, rs.logits, n, V, T, rs.stream);
            if (draw_kernel_) {
                if (sampling_.n_drawn > 0) cudaMemcpyAsync(d_drawn_raw_, h_drawn_raw_, tp2_drawn_pack_bytes(), cudaMemcpyHostToDevice, rs.stream);
                kernels::sample_tokens(rs.logits, T, V, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, rs.am_dev, rs.stream);
            } else if (next) {
                if (T > 1) argmax_rows(rs.logits, T, V, rs.am_dev, rs.am_ws, rs.stream);
                else argmax_index(rs.logits, V, rs.am_dev, rs.am_ws, rs.stream);
            }
        } else {
            const bool vh = m_.tp_vhead_type() == 30 && m_.tp_vhead_proxy(0) && m_.tp_vhead_proxy(1) &&
                            kernels::bf16_vhead_supported(n, local_vocab_, T);
            if (cudaMemcpyAsync(rs.keep_d, keep_h_, 4, cudaMemcpyHostToDevice, rs.stream) != cudaSuccess) {
                er = "deepseek41/tp2: keep_d upload failed before LM head"; return false;
            }
            if (vh) {
                kernels::native_quantize_q8_1(rs.normed, rs.q8, n, T, rs.stream);
                kernels::bf16_vhead_score(m_.tp_vhead_proxy(r), rs.q8, rs.local_logits, n, local_vocab_, T, m_.tp_vhead_ws(r), rs.stream);
                if (!m_.tp_gate().arrive(r)) { er = "deepseek41/tp2: gate abort before vhead allmax"; return false; }
                kernels::tp_allmax_f32(kernels::bf16_vhead_cutoffs(m_.tp_vhead_ws(r)), T, m_.tp_dec(r), rs.stream);
                kernels::bf16_vhead_rescore(hd->ptr, rs.q8, rs.local_logits, n, local_vocab_, T, m_.tp_vhead_ws(r), rs.stream);
            } else {
                dense_f32(*hd, rs.normed, rs.q8, rs.local_logits, n, local_vocab_, T, rs.stream);
            }
            if (!m_.tp_gate().arrive(r)) { er = "deepseek41/tp2: gate abort before LM head"; return false; }
            const bool p2p = m_.tp_dec(0).link == kernels::TpLink::P2P;
            if (r == 1) {
                kernels::tp_head_push(rs.local_logits, p2p ? r_[0].logits : r1_logits_dev1_, rs.keep_d, T, local_vocab_, local_vocab_, p2p ? V : local_vocab_, m_.tp_dec(1), rs.stream, true);
                return cudaGetLastError() == cudaSuccess;
            }
            kernels::tp_head_finish(rs.logits, rs.am_dev, p2p ? nullptr : r1_logits_dev0_, rs.keep_d, T, local_vocab_, V, m_.tp_dec(0), rs.stream, true, rs.local_logits);
            if (draw_kernel_) {
                const kernels::PdlScope no_pdl(false);
                if (sampling_.n_drawn > 0) cudaMemcpyAsync(d_drawn_raw_, h_drawn_raw_, tp2_drawn_pack_bytes(), cudaMemcpyHostToDevice, rs.stream);
                kernels::sample_tokens(rs.logits, T, V, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, rs.am_dev, rs.stream);
            }
        }
        if (next) cudaMemcpyAsync(h_next_, rs.am_dev, (size_t) T * 4, cudaMemcpyDeviceToHost, rs.stream);
        if (logits_out) cudaMemcpyAsync(logits_out, rs.logits, (size_t) T * (size_t) V * 4, cudaMemcpyDeviceToHost, rs.stream);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) { er = std::string("deepseek41/tp2: head CUDA error: ") + cudaGetErrorString(ce); return false; }
        return true;
    };
    const bool ok = striped_head_ ? pair_checked([&](std::string& e) { return head_rank(0, e); }, [&](std::string& e) { return head_rank(1, e); }, "LM head", err)
                                  : [&] { const core::OnDevice d(r_[0].dev); const bool k = head_rank(0, err); if (!k) recover_pair(err); return k; }();
    if (!ok) return false;
    last_head_T_ = T; head_full_ = !striped_head_ || want_full_logits;
    return true;
}

bool Tp2Session::ensure_full_logits(std::string& err) {
    if (head_full_ || !striped_head_ || last_head_T_ <= 0) return true;
    const int T = last_head_T_, V = g_.n_vocab;
    const bool p2p = m_.tp_dec(0).link == kernels::TpLink::P2P;
    *keep_h_ = 0;
    const bool ok = pair_checked(
        [&](std::string& e) {
            cudaMemcpyAsync(r_[0].keep_d, keep_h_, 4, cudaMemcpyHostToDevice, r_[0].stream);
            if (!m_.tp_gate().arrive(0)) { e = "deepseek41/tp2: logit re-gather aborted"; return false; }
            kernels::tp_head_finish(r_[0].logits, r_[0].am_dev, p2p ? nullptr : r1_logits_dev0_, r_[0].keep_d, T, local_vocab_, V, m_.tp_dec(0), r_[0].stream, true, r_[0].local_logits);
            if (core::window_sync::host_sync(r_[0].stream) != cudaSuccess) { e = "deepseek41/tp2: logit re-gather sync failed"; return false; }
            return true;
        },
        [&](std::string& e) {
            cudaMemcpyAsync(r_[1].keep_d, keep_h_, 4, cudaMemcpyHostToDevice, r_[1].stream);
            if (!m_.tp_gate().arrive(1)) { e = "deepseek41/tp2: logit re-gather aborted"; return false; }
            kernels::tp_head_push(r_[1].local_logits, p2p ? r_[0].logits : r1_logits_dev1_, r_[1].keep_d, T, local_vocab_, local_vocab_, p2p ? V : local_vocab_, m_.tp_dec(1), r_[1].stream, true);
            if (core::window_sync::host_sync(r_[1].stream) != cudaSuccess) { e = "deepseek41/tp2: logit re-gather sync failed"; return false; }
            return true;
        }, "logit re-gather", err);
    if (!ok) return false;
    head_full_ = true;
    return true;
}

bool Tp2Session::step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err) {
    if (T < 1 || T > kMaxT) { err = "deepseek41/tp2: window size out of range"; return false; }
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) { err = "deepseek41/tp2: cannot resume inside short prefill rows"; return false; }
    if (pos > 0 && (int64_t) hist_.size() < pos) { err = "deepseek41/tp2: positions must be consecutive from 0"; return false; }
    if (!ensure_all_positions(pos + T, err)) return false;
    if (pos == 0) {
        whole_from_ = 0;
        if (DsTpExpertStore* ex = m_.tp_experts()) ex->reset_usage();
        for (int r = 0; r < kTpRanks; ++r) { r_[r].win_n = 0; tp2_reset_state_rank(m_, r, r_[r].fixed, r_[r].st_kv, r_[r].st_sc); }
        if (drafter_) on_drafter([&] { drafter_->reset(dwin_); });
    } else {
        for (int r = 0; r < kTpRanks; ++r) {
            tp2_commit_window_rank(m_, r, r_[r].win_pos0, r_[r].win_n, pos, r_[r].dpos, r_[r].st_kv, r_[r].st_sc, r_[r].comp_kv, r_[r].comp_ik, r_[r].cws_l, r_[r].freq[1], r_[r].stream);
            r_[r].win_n = 0;
        }
    }
    if (T > 1) for (int r = 0; r < kTpRanks; ++r) { r_[r].win_pos0 = pos; r_[r].win_n = T; }

    const int from = take_row0(tokens[0], pos) ? 1 : 0;
    const EngramInfo& en = m_.pack().engram;
    if (!en.layers.empty() && from < T) {
        int32_t prev[8] = {0}; const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) { const int64_t q = pos + from - np + j; prev[j] = q < 0 ? 0 : q >= pos ? tokens[q - pos] : hist_[(size_t) q]; }
        tp2_engram_issue(m_, hist_, tokens + from, T - from, pos + from, from, 1, true, efirst_, eids_, erows_, eraw_, eread_, prev);
    }
    tp2_fill_pos_table(g_, pos, T, h_pos_);
    const size_t n = (size_t) g_.n_embd;
    for (int t = from; t < T; ++t) if (!m_.embedding_row(tokens[t], h_emb_ + (size_t) t * n, err)) return false;
    const bool nx0 = need_x0();
    route_.begin(!in_prompt_, tokens, T, pos, last_drawn_);
    // Owners change between windows only. The last decode window's sync ended its copies, so the staging is free again.
    const uint64_t epoch = m_.tp_experts()->owner_epoch();
    const bool send_held = route_.live && route_.prior > 0.0f && epoch != route_.held_epoch;
    const size_t held_n = (size_t) g_.n_layers * (size_t) g_.n_expert;
    if (send_held) m_.tp_experts()->held_table(route_.h_held);
    cudaError_t held_ce[2] = {cudaSuccess, cudaSuccess};
    const auto up = [&](int r) {
        if (send_held) held_ce[r] = cudaMemcpyAsync(route_.d_held[r], route_.h_held, held_n * 4, cudaMemcpyHostToDevice, r_[r].stream);
        cudaMemcpyAsync(r_[r].dpos, h_pos_, (size_t) g_.n_layers * kPosStride * 4, cudaMemcpyHostToDevice, r_[r].stream);
        cudaMemcpyAsync(r_[r].cur, h_emb_, n * (size_t) T * 4, cudaMemcpyHostToDevice, r_[r].stream);
        if (nx0) broadcast_streams(r_[r].cur, r_[r].x, T, (int) n, r_[r].stream);
    };
    m_.tp_worker().run_pair([&] { const core::OnDevice d(r_[0].dev); up(0); }, [&] { up(1); });
    if (held_ce[0] != cudaSuccess || held_ce[1] != cudaSuccess) {   // the routers could pick different experts
        route_.held_epoch = ~0ull; err = "deepseek41/tp2: cannot upload the held-expert table"; recover_pair(err); return false;
    }
    if (send_held) route_.held_epoch = epoch;
    hist_.resize((size_t) pos); hist_.insert(hist_.end(), tokens, tokens + T); kv_valid_ = (int64_t) hist_.size();

    DsTpExpertStore* ex = m_.tp_experts(); DsTpExpertStore::LayerLookup lk[2];
    const int n_ids = T * g_.n_used;
    bool ran_fg = false;
    if (full_graph_ && full_graph_->eligible(in_prompt_, T)) {
        const auto fg = full_graph_->run_layers(T, from, pos, tokens, en, efirst_, eids_, erows_, eraw_, eread_, erow_h_, hist_, dwin_, staged_, err);
        if (fg == Tp2FullGraph::RunStatus::Failed) { recover_pair(err); return false; }
        ran_fg = (fg == Tp2FullGraph::RunStatus::Ok);
    }
    for (int il = 0; !ran_fg && il < g_.n_layers; ++il) {
        std::vector<size_t> eng_here;
        for (size_t k = 0; k < en.layers.size(); ++k)
            if (en.layers[k] == il) { if (!tp2_engram_rows(m_, k, T, eraw_, eread_, erow_h_, err)) return false; eng_here.push_back(k); }
        ex->snapshot_layer(0, il, lk[0]); ex->snapshot_layer(1, il, lk[1]);
        if (!pair_checked([&](std::string& e) { return run_layer_phase_a(r_[0], il, T, eng_here, e); },
                          [&](std::string& e) { return run_layer_phase_a(r_[1], il, T, eng_here, e); }, "attention", err)) return false;
        if (!en.layers.empty() && il == en.layers[efirst_] && from < T)
            tp2_engram_issue(m_, hist_, tokens + from, T - from, pos + from, from, 1, false, efirst_, eids_, erows_, eraw_, eread_, nullptr);
        if (!await_ids(r_[0].stream, n_ids)) { err = "deepseek41/tp2: waiting for router ids failed"; recover_pair(err); return false; }

        std::vector<int32_t>& saved = h_ids_saved_[(size_t) il];
        route_.apply(il, T, g_.n_used, g_.n_expert, h_ids_, lk[0].is_cpu);   // one host copy of the ids: the ranks cannot differ
        (void) ex->plan_fetch(il, h_ids_, T, fetch_plan_);
        int64_t h0 = 0, h1 = 0, bus = 0, cpu = 0; bool has_cpu = false;
        ds_tp_detail::classify_layer_picks(n_ids, g_.n_expert, h_ids_, kIdPending, saved.data(), ids_cpu_.data(), lk, fetch_plan_, map_tally_, il, h0, h1, bus, cpu, has_cpu);
        hits_r0_ += h0; hits_r1_ += h1; bus_fetched_ += bus; cpu_misses_ += cpu; ex->note_layer_stats(h0 + h1, bus, cpu);
        if (route_.stats.on && !in_prompt_) route_.stats.note(il, T, g_.n_used, saved.data(), route_.h_w, lk[0].is_cpu, h0 + h1, bus, cpu);
        ids_read_ = false;
        const int cpu_slot = il & 1, bank_slot = fetch_plan_.bank_slot; const bool obs_fetch = has_cpu && fetch_plan_.any();
        uint32_t jval = 0; int busy[2] = {0, 0};
        if (has_cpu) { if (r_[0].rows_done_armed[cpu_slot]) { core::window_sync::host_sync(r_[0].rows_done_ev[cpu_slot]); r_[0].rows_done_armed[cpu_slot] = false; } jval = ++join_seq_; }
        if (!pair_checked([&](std::string& e) { return run_layer_phase_b(r_[0], il, T, saved.data(), ids_cpu_.data(), lk[0], has_cpu, obs_fetch, cpu_slot, bank_slot, jval, busy[0], e); },
                          [&](std::string& e) { return run_layer_phase_b(r_[1], il, T, saved.data(), ids_cpu_.data(), lk[1], false, obs_fetch, cpu_slot, bank_slot, 0, busy[1], e); }, "FFN", err)) return false;
        if (obs_fetch && busy[0] >= 0 && busy[1] >= 0) ex->update_bus_share(busy[0] > 0 || busy[1] > 0);
        if (drafter_ && il == feat_last_) {
            std::string se;
            on_drafter([&] {
                RankState& dr = r_[drafter_card_];
                if (cudaEventRecord(dr.feat_ev, dr.stream) == cudaSuccess) staged_ = drafter_->stage(dwin_, pos, T, dr.dfeat, dr.feat_ev, se);
                else se = "deepseek41/tp2: feat_ev record failed";
            });
            if (!se.empty()) { err = se; recover_pair(err); return false; }
        }
    }
    if ((want_out || next || logits_out) && !run_head(T, logits_out != nullptr || draw_kernel_, next, logits_out, err)) return false;
    if (ran_fg) {
        if (!full_graph_->finish_window(T, r_[0].stream, r_[1].stream, hits_r0_, hits_r1_, cpu_misses_, map_tally_, err, &bus_fetched_)) { recover_pair(err); return false; }
    } else if (!ex->is_frozen()) {
        for (int il = 0; il < g_.n_layers; ++il) ex->record_picks(il, route_.counted(il, h_ids_saved_[(size_t) il].data()), n_ids);
        (void) ex->promote_pending(r_[0].stream, r_[1].stream, m_.tp_worker());
    }
    const bool ok = pair_checked(
        [&](std::string& e) { const cudaError_t c = core::window_sync::host_sync(r_[0].stream); if (c != cudaSuccess) e = cudaGetErrorString(c); return c == cudaSuccess; },
        [&](std::string& e) { const cudaError_t c = core::window_sync::host_sync(r_[1].stream); if (c != cudaSuccess) e = cudaGetErrorString(c); return c == cudaSuccess; },
        "window sync", err);
    if (!ok) return false;
    if (next) std::copy(h_next_, h_next_ + T, next);
    return true;
}

bool Tp2Session::step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err) {
    const bool ok = flush_features(pos, err) && step_impl(tokens, T, pos, want_out, next, logits_out, err);
    if (ok && drafter_) { feat_pos0_ = pos; feat_n_ = T; }
    if (!ok) drop_row0();
    return ok;
}

model::Result Tp2Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "deepseek41/tp2: empty decode window"};
    std::string err;
    if (r.row_tokens) {
        if (r.n_tokens > kMaxT) return {model::Status::Error, "deepseek41/tp2: decode window too long"};
        if (!tp2_prepare_draw(m_, r, r_[0].stream, r_[0].allocs, draws_, sampling_, has_sampling_, draw_kernel_, history_len_, d_hist_, h_drawn_raw_, d_drawn_raw_, last_drawn_, err) ||
            !step(r.tokens, r.n_tokens, r.pos, true, r.row_tokens, r.logits, err)) return {model::Status::Error, err};
        return {};
    }
    for (int i = 0; i < r.n_tokens; ++i) {
        const bool last = i + 1 == r.n_tokens;
        if (last && !tp2_prepare_draw(m_, r, r_[0].stream, r_[0].allocs, draws_, sampling_, has_sampling_, draw_kernel_, history_len_, d_hist_, h_drawn_raw_, d_drawn_raw_, last_drawn_, err))
            return {model::Status::Error, err};
        if (!step(r.tokens + i, 1, r.pos + i, last, last ? r.next_token : nullptr, last ? r.logits : nullptr, err))
            return {model::Status::Error, err};
    }
    return {};
}

model::Result Tp2Session::prefill_chunk(const model::PrefillRequest& r) {
    Tp2RankCtx ctx[2];
    for (int i = 0; i < kTpRanks; ++i) {
        RankState& rs = r_[i];
        ctx[i] = {i, rs.dev, rs.stream, &rs.ring, &rs.comp_kv, &rs.comp_ik, &rs.st_kv, &rs.st_sc, &rs.cws_l, {rs.freq[0], rs.freq[1]}, rs.rope, rs.dpos,
                  [this, i](int64_t p, std::string& e) { return tp2_ensure_positions_rank(m_, i, r_[i].fixed, r_[i].pk, r_[i].backed_pos, r_[i].pool_short, p, e); }};
    }
    return tp2_prefill_chunk(
        m_, r, ctx, prefill_, hist_, kv_valid_, whole_from_, drafter_.get(), feat_first_, r_[drafter_card_].dfeat, tap_rows_, feat_pos0_, feat_n_, staged_,
        [this](int64_t p) { sync_rewind(p); },
        [this](int64_t upto, std::string& e) { return flush_features(upto, e); },
        [this](int64_t pos, std::string& e) { return ensure_all_positions(pos, e); },
        [this](const int32_t* t, int n, int64_t p, const std::function<void(int)>& prog, const std::function<bool()>& st, std::string& e) {
            struct Prompt { bool& f; explicit Prompt(bool& b) : f(b) { f = true; } ~Prompt() { f = false; } } prompt(in_prompt_);   // eager and lossless
            for (int i = 0; i < n;) {
                const int w = std::min(kMaxT, n - i);
                if (!step(t + i, w, p + i, false, nullptr, nullptr, e)) return false;
                i += w; if (prog) prog(i); if (st && st()) break;
            }
            return true;
        });
}

bool Tp2Session::flush_features(int64_t upto, std::string& err) {
    if (!drafter_ || !feat_n_) return true;
    const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
    feat_n_ = 0; bool ok = true; std::string e;
    if (staged_) {
        staged_ = false;
        on_drafter([&] { ok = drafter_->commit(dwin_, feat_pos0_, q, e); });
        if (ok) return true;
        if (!e.empty()) { err = e; return false; }
    }
    if (!q) return true;
    on_drafter([&] { ok = drafter_->inject_device(dwin_, feat_pos0_, q, r_[drafter_card_].dfeat, r_[drafter_card_].stream, e); });
    if (!ok) err = e;
    return ok;
}

model::Result Tp2Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (!drafter_) return {model::Status::NotImplemented, "deepseek41/tp2: no drafter loaded"};
    last_drawn_.drawn = false;
    const int cap = std::min(max_window() - 1, kDsparkBlock);
    if (cap < 1) return {model::Status::Error, "deepseek41/tp2: drafting requires window >= 2"};
    const bool use_drawn = has_sampling_ && !sampling_.greedy && sampling_.temperature > 0.0f && sampling_.draw_drafts;
    DsparkDrawMeta dm{pos, sampling_.seed, sampling_.top_k, sampling_.min_keep, sampling_.temperature, sampling_.top_p, sampling_.min_p};
    std::string err;
    if (!flush_features(pos, err)) return {model::Status::Error, err};
    bool ok = false;
    on_drafter([&] { ok = drafter_->draft_begin(dwin_, anchor, pos, std::clamp(n, 1, cap), err, use_drawn ? &dm : nullptr); });
    if (!ok) return {model::Status::Error, err};
    for (int r = 0; r < kTpRanks; ++r) {
        tp2_commit_window_rank(m_, r, r_[r].win_pos0, r_[r].win_n, pos, r_[r].dpos, r_[r].st_kv, r_[r].st_sc, r_[r].comp_kv, r_[r].comp_ik, r_[r].cws_l, r_[r].freq[1], r_[r].stream);
        r_[r].win_n = 0;
    }
    prepare_row0(anchor, pos);
    return {};
}

model::Result Tp2Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (!drafter_) return {model::Status::NotImplemented, "deepseek41/tp2: no drafter loaded"};
    DsparkDraft d{}; bool ok = false; std::string err;
    on_drafter([&] { ok = drafter_->draft_end(d, err); });
    if (!ok) return {model::Status::Error, err};
    last_drawn_ = d; n = std::min(max_n, d.n);
    std::copy(d.token, d.token + n, ids); std::copy(d.conf, d.conf + n, conf);
    return {};
}

model::Result Tp2Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!bias) { draws_.set_bias(nullptr, nullptr, e); return {}; }
    const core::OnDevice d(r_[0].dev);
    return draws_.set_bias(bias, r_[0].stream, e) ? model::Result{} : model::Result{model::Status::Error, e};
}

}  // namespace

std::unique_ptr<model::ModelSession> make_tp2_session(DsModel& model, std::string& err) {
    auto s = std::make_unique<Tp2Session>(model);
    return s->init(err) ? std::move(s) : nullptr;
}

}  // namespace basalt::models::deepseek41
