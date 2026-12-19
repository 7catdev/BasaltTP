// src/models/mistral5/tp2_parity.cpp - End-to-end 1-GPU vs 2-GPU TP=2 parity gate for Mistral 5:
// Verifies logit parity (max abs diff + cosine similarity), greedy token identity (seed=1, temp=0) across
// conv, struct, prose, and pp16384, lazy logit re-gather (keep_d=1 -> copy_logits / row_logprobs),
// CUDA graph capture & replay stability, and --spec 8 vs --spec 0 token identity at --max-context 65536.
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

namespace bm = basalt::model;
namespace bk = basalt::kernels;
namespace bp = basalt::program;
namespace m5 = basalt::models::mistral5;

constexpr int kSkipCode = 77;

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    std::vector<int32_t> out;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

struct FixtureResult {
    std::string name;
    std::vector<float> logits0;
    std::vector<int32_t> tokens;
};

struct ParityStats {
    double max_abs = 0.0;
    double cosine = 0.0;
    int top1_match = 0;
    int tok_matches = 0;
    int tok_total = 0;
};

ParityStats compare_fixture(const FixtureResult& ref, const FixtureResult& got) {
    ParityStats st;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int r_arg = 0, g_arg = 0;
    float r_max = -1e30f, g_max = -1e30f;
    const size_t n = std::min(ref.logits0.size(), got.logits0.size());
    for (size_t i = 0; i < n; ++i) {
        const double a = ref.logits0[i];
        const double b = got.logits0[i];
        st.max_abs = std::max(st.max_abs, std::abs(a - b));
        dot += a * b;
        na += a * a;
        nb += b * b;
        if (ref.logits0[i] > r_max) { r_max = ref.logits0[i]; r_arg = (int) i; }
        if (got.logits0[i] > g_max) { g_max = got.logits0[i]; g_arg = (int) i; }
    }
    st.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    st.top1_match = (r_arg == g_arg) ? 1 : 0;
    const size_t nt = std::min(ref.tokens.size(), got.tokens.size());
    st.tok_total = (int) nt;
    for (size_t i = 0; i < nt; ++i)
        if (ref.tokens[i] == got.tokens[i]) ++st.tok_matches;
    return st;
}

bool run_fixture_plain(bm::ModelSession& sess, int64_t n_vocab, const std::string& name,
                       const std::vector<int32_t>& prompt, int n_gen, bool check_lazy_regather,
                       FixtureResult& out) {
    out.name = name;
    out.logits0.assign((size_t) n_vocab, 0.0f);
    out.tokens.clear();
    sess.kv_trim(0);

    // Prefill all prompt tokens except the last (so the last prompt token produces step-0 logits via decode_window).
    const int64_t pf_n = (int64_t) prompt.size() - 1;
    if (pf_n > 0) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        bm::Result r = sess.prefill_chunk(pr);
        if (!r.ok()) {
            std::fprintf(stderr, "[%s] prefill_chunk failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
    }

    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    int32_t cur = prompt.back();
    int64_t pos = pf_n;
    for (int step = 0; step < n_gen; ++step) {
        int32_t next = -1;
        bm::DecodeRequest dr;
        dr.tokens = &cur;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &next;
        dr.sampling = &sp;
        if (step == 0) dr.logits = out.logits0.data();
        bm::Result r = sess.decode_window(dr);
        if (!r.ok()) {
            std::fprintf(stderr, "[%s] decode step %d failed: %s\n", name.c_str(), step, r.message.c_str());
            return false;
        }
        // On step 1 (greedy fast path keep_d=1 in TP=2), verify Audit H4 lazy re-gather via copy_logits + row_logprobs.
        if (check_lazy_regather && step == 1) {
            std::vector<float> lazy_logits((size_t) n_vocab, 0.0f);
            bm::Result cr = sess.copy_logits(0, lazy_logits.data());
            if (!cr.ok()) {
                std::fprintf(stderr, "[%s] lazy copy_logits failed: %s\n", name.c_str(), cr.message.c_str());
                return false;
            }
            int best_id = 0;
            float best_val = -1e30f;
            for (int64_t v = 0; v < n_vocab; ++v) {
                if (lazy_logits[(size_t) v] > best_val) {
                    best_val = lazy_logits[(size_t) v];
                    best_id = (int) v;
                }
            }
            if (best_id != next) {
                std::fprintf(stderr, "[%s] lazy copy_logits argmax %d != greedy pick %d\n", name.c_str(), best_id, next);
                return false;
            }
            float lp[bk::kLogprobStride] = {};
            bm::Result lr = sess.row_logprobs(0, 1, &next, 0, lp);
            if (!lr.ok() || !std::isfinite(lp[0])) {
                std::fprintf(stderr, "[%s] lazy row_logprobs failed: %s\n", name.c_str(), lr.message.c_str());
                return false;
            }
        }
        out.tokens.push_back(next);
        cur = next;
        ++pos;
    }
    return true;
}

bool run_fixture_spec(bm::ModelSession& sess, const std::string& name, const std::vector<int32_t>& prompt,
                      int n_gen, int spec_n, std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    sess.kv_trim(0);
    const int64_t pf_n = (int64_t) prompt.size() - 1;
    if (pf_n > 0) {
        bm::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) pf_n;
        pr.pos = 0;
        if (bm::Result r = sess.prefill_chunk(pr); !r.ok()) {
            std::fprintf(stderr, "[%s spec] prefill failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
    }

    bk::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.seed = 1;

    // Step 0: decode anchor token
    int32_t anchor = prompt.back();
    int64_t pos = pf_n;
    {
        int32_t first = -1;
        bm::DecodeRequest dr;
        dr.tokens = &anchor;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &first;
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::fprintf(stderr, "[%s spec] step 0 failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        out_tokens.push_back(first);
        anchor = first;
        ++pos;
    }

    const int max_drafts = std::min(spec_n - 1, m5::kMaxDrafts);
    while ((int) out_tokens.size() < n_gen) {
        const int want_d = std::min(max_drafts, n_gen - (int) out_tokens.size());
        if (bm::Result r = sess.draft_begin(anchor, pos, want_d); !r.ok()) {
            std::fprintf(stderr, "[%s spec] draft_begin failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int32_t d_ids[m5::kMaxDrafts] = {};
        float d_conf[m5::kMaxDrafts] = {};
        int got_d = 0;
        if (bm::Result r = sess.draft_end(d_ids, d_conf, want_d, got_d, {}); !r.ok()) {
            std::fprintf(stderr, "[%s spec] draft_end failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        std::vector<int32_t> win;
        win.push_back(anchor);
        for (int i = 0; i < got_d; ++i) win.push_back(d_ids[i]);
        std::vector<int32_t> row_toks(win.size(), -1);
        bm::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = (int) win.size();
        dr.pos = pos;
        dr.row_tokens = row_toks.data();
        dr.sampling = &sp;
        if (bm::Result r = sess.decode_window(dr); !r.ok()) {
            std::fprintf(stderr, "[%s spec] verify window failed: %s\n", name.c_str(), r.message.c_str());
            return false;
        }
        int accepted = 0;
        for (int i = 0; i < got_d; ++i) {
            if (row_toks[(size_t) i] == d_ids[i]) {
                out_tokens.push_back(d_ids[i]);
                ++accepted;
            } else {
                out_tokens.push_back(row_toks[(size_t) i]);
                anchor = row_toks[(size_t) i];
                pos += accepted + 1;
                accepted = -1;
                break;
            }
        }
        if (accepted >= 0) {
            // All drafts accepted + bonus token
            if ((int) out_tokens.size() < n_gen) out_tokens.push_back(row_toks[(size_t) got_d]);
            anchor = row_toks[(size_t) got_d];
            pos += got_d + 1;
        }
    }
    out_tokens.resize((size_t) n_gen);
    return true;
}

bm::LoadRequest make_req(const std::string& model_path, const std::string& profile_path, bool tp2, int spec) {
    bm::LoadRequest req;
    req.paths = {model_path};
    req.kv = "int8";
    req.max_context = 65536;
    req.spec = spec;
    req.sessions = 1;
    req.expert_profile = profile_path;
    if (tp2) {
        req.gpus.mode = bp::GpuMode::Tensor;
        bm::GpuCards::Card c0, c1;
        c0.device = 0; c0.index = 0; c0.label = "GPU 0";
        c1.device = 1; c1.index = 1; c1.label = "GPU 1";
        req.gpus.cards = {c0, c1};
    } else {
        req.gpus.mode = bp::GpuMode::One;
        bm::GpuCards::Card c0;
        c0.device = 0; c0.index = 0; c0.label = "GPU 0";
        req.gpus.cards = {c0};
    }
    return req;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("mistral5_tp2_parity: SKIP (< 2 CUDA GPUs)\n");
        return kSkipCode;
    }

    std::string model_path = "/home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt";
    if (const char* env = std::getenv("BASALT_M5_MODEL"); env && env[0]) model_path = env;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") quick = true;
        else model_path = arg;
    }
    uint64_t msize = 0;
    if (!basalt::platform::file_size(model_path, msize)) {
        std::printf("mistral5_tp2_parity: SKIP (model not found at %s)\n", model_path.c_str());
        return kSkipCode;
    }

    std::string root = basalt::platform::install_root();
    if (root.empty()) root = ".";
    const std::string bench_dir = root + "/data/bench/mistral5";
    std::string profile_path = root + "/data/profiles/mistral5-72x512.prof";
    uint64_t psize = 0;
    if (!basalt::platform::file_size(profile_path, psize)) profile_path.clear();

    const std::vector<int32_t> conv_ids = read_ids(bench_dir + "/conv.ids");
    const std::vector<int32_t> struct_ids = read_ids(bench_dir + "/struct.ids");
    const std::vector<int32_t> prose_ids = read_ids(bench_dir + "/prose.ids");
    std::vector<int32_t> pf_src = read_ids(bench_dir + "/prefill.ids");
    if (conv_ids.empty() || struct_ids.empty() || prose_ids.empty() || pf_src.empty()) {
        std::fprintf(stderr, "mistral5_tp2_parity: missing fixtures in %s\n", bench_dir.c_str());
        return 1;
    }
    std::vector<int32_t> pp16k;
    pp16k.reserve(16384);
    while (pp16k.size() < 16384) {
        const size_t take = std::min(pf_src.size(), 16384 - pp16k.size());
        pp16k.insert(pp16k.end(), pf_src.begin(), pf_src.begin() + (std::ptrdiff_t) take);
    }

    const int n_gen_short = quick ? 16 : 32;
    const int n_gen_pp = quick ? 8 : 16;

    auto adapter = m5::make_adapter();
    int64_t n_vocab = 0;
    std::vector<FixtureResult> ref_res(4);

    // ---- Pass 1: 1-GPU baseline (--gpu 0 --kv int8 --max-context 65536 --spec 8) ----
    std::printf("=== mistral5_tp2_parity: Pass 1 (1-GPU reference) ===\n");
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, false, 8), st);
        if (!r.ok()) {
            std::fprintf(stderr, "1-GPU start failed: %s\n", r.message.c_str());
            return 1;
        }
        n_vocab = st.model->desc().n_vocab;
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "conv", conv_ids, n_gen_short, false, ref_res[0]) ||
            !run_fixture_plain(sess, n_vocab, "struct", struct_ids, n_gen_short, false, ref_res[1]) ||
            !run_fixture_plain(sess, n_vocab, "prose", prose_ids, n_gen_short, false, ref_res[2]) ||
            !run_fixture_plain(sess, n_vocab, "pp16384", pp16k, n_gen_pp, false, ref_res[3])) {
            return 1;
        }
    }

    // ---- Pass 2: 2-GPU TP=2 (--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8) ----
    std::printf("=== mistral5_tp2_parity: Pass 2 (2-GPU TP=2) ===\n");
    std::vector<FixtureResult> tp_res(4);
    std::vector<int32_t> spec_conv, spec_struct, spec_prose;
    {
        bm::Started st;
        bm::Result r = adapter->start(make_req(model_path, profile_path, true, 8), st);
        if (!r.ok()) {
            std::fprintf(stderr, "TP=2 start failed: %s\n", r.message.c_str());
            return 1;
        }
        bm::ModelSession& sess = *st.sessions.front();
        if (!run_fixture_plain(sess, n_vocab, "conv", conv_ids, n_gen_short, true, tp_res[0]) ||
            !run_fixture_plain(sess, n_vocab, "struct", struct_ids, n_gen_short, true, tp_res[1]) ||
            !run_fixture_plain(sess, n_vocab, "prose", prose_ids, n_gen_short, true, tp_res[2]) ||
            !run_fixture_plain(sess, n_vocab, "pp16384", pp16k, n_gen_pp, true, tp_res[3])) {
            return 1;
        }
        // Verify --spec 8 speculative drafting + CUDA graph verify windows match TP=2 plain decode 100%!
        if (!run_fixture_spec(sess, "conv", conv_ids, n_gen_short, 8, spec_conv) ||
            !run_fixture_spec(sess, "struct", struct_ids, n_gen_short, 8, spec_struct) ||
            !run_fixture_spec(sess, "prose", prose_ids, n_gen_short, 8, spec_prose)) {
            return 1;
        }
    }

    bool all_ok = true;
    const char* names[4] = {"conv", "struct", "prose", "pp16384"};
    for (int i = 0; i < 4; ++i) {
        const ParityStats s = compare_fixture(ref_res[(size_t) i], tp_res[(size_t) i]);
        const bool is_pp = (i == 3);
        const double cos_min = is_pp ? 0.9995 : 0.9999;
        const double abs_max = is_pp ? 0.35 : 0.10;
        const bool pass = s.cosine >= cos_min && s.max_abs <= abs_max && s.top1_match == 1 &&
                          s.tok_matches == s.tok_total;
        std::printf("  %-8s: cosine=%.7f max_abs=%.5f top1=%d greedy=%d/%d -> %s\n",
                    names[i], s.cosine, s.max_abs, s.top1_match, s.tok_matches, s.tok_total,
                    pass ? "PASS" : "FAIL");
        if (!pass) {
            for (size_t t = 0; t < ref_res[(size_t) i].tokens.size(); ++t) {
                if (ref_res[(size_t) i].tokens[t] != tp_res[(size_t) i].tokens[t]) {
                    std::printf("    first token diff at step %zu: ref=%d tp2=%d\n",
                                t, ref_res[(size_t) i].tokens[t], tp_res[(size_t) i].tokens[t]);
                    break;
                }
            }
            all_ok = false;
        }
    }

    auto check_spec = [&](const char* nm, const std::vector<int32_t>& plain, const std::vector<int32_t>& spec) {
        int m = 0;
        for (size_t i = 0; i < plain.size(); ++i)
            if (plain[i] == spec[i]) ++m;
        const bool pass = (m == (int) plain.size());
        std::printf("  %-8s spec8 vs plain: %d/%zu -> %s\n", nm, m, plain.size(), pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    };
    check_spec("conv", tp_res[0].tokens, spec_conv);
    check_spec("struct", tp_res[1].tokens, spec_struct);
    check_spec("prose", tp_res[2].tokens, spec_prose);

    std::printf("mistral5_tp2_parity: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
