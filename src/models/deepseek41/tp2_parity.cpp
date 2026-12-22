// src/models/deepseek41/tp2_parity.cpp - DeepSeek-V4.1 under --gpu-mode tensor against the same pack under --gpu-mode split
// (or on one card, --baseline one).  The baseline runs first and is torn down whole before the tensor-mode load, since both
// want the experts' ~99 GiB of host RAM.
//
// Every tensor-mode pass is fed the baseline's tokens, so a row's logits always answer for the same context on both sides
// and one flipped near-tie does not turn the rows after it into a comparison of two different texts.  "tokens agree" counts
// the picks that equal the baseline's.
//   1) a token at position 0, a short prompt read by decode windows, a 4-row window, and the row after 2 of its rows are kept;
//   2) a batched prompt read (prefill_chunk) and --tokens greedy steps;
//   3) tensor mode against itself: a checkpoint at half the prompt, kv_trim, restore and the same read and decode again; the
//      whole prompt again from an empty session; a window dropped and decoded again.  To the bit with a frozen tier, within
//      the parity limits with --no-frozen (promotions move experts between the CPU's kernels and the cards').
//      The checkpoint is needed: kv_trim cuts the per-position caches only, while the window rings and the compressors'
//      partial groups go back no further than the last decode window;
//   4) row_logprobs and resample_row against copy_logits;
//   5) with --draft 1, DSpark rounds: draft, verify the drafts in one window, keep what was accepted.
// A frozen run gives both modes top-k experts a layer on the cards, so the same experts run on the CPU on both sides.
// Exits 0 when every check passed, 1 on a failure, 2 on bad flags, 77 (skip) without a model or two GPUs.
#include "basalt/core/card_link.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/shipped_profiles.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/adapter.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace bk = basalt::kernels;
namespace bm = basalt::model;
namespace ds = basalt::models::deepseek41;

constexpr int kSkip = 77;
constexpr int kWindowRows = 4;            // the verify window of checks 1, 3 and 4
constexpr int kShortTokens = 9;           // read by decode windows, not by the batched prompt path
constexpr double kTieMargin = 0.25;       // the baseline's top two this close (in logits) may swap
constexpr double kLogprobTol = 1e-4;
constexpr int kLogprobTop = 8;

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}
/// A call the run cannot go on without.
bool done(const bm::Result& r, const char* what) {
    if (r.ok()) return true;
    check(false, std::string(what) + ": " + (r.message.empty() ? "failed" : r.message));
    return false;
}

struct Args {
    std::string model;
    bool one = false, draft = false, frozen = true;
    int dev[2] = {0, 1};
    int context = 4096, tokens = 32, prefill = 128;
    std::vector<int32_t> prompt;          // prefill + 1 ids: the last one is the first decode step's
    double max_kl = 0.02, min_cos = 0.999;
};

// ---- one decoded row

struct Row {
    std::string name;
    std::vector<float> logits;
    int32_t pick = -1;
};

struct Stats {
    double cosine = 0, kl = 0, max_abs = 0, margin = 0;   // margin: the baseline's top logit over its second
    int base_top = -1, base_second = -1, got_top = -1;
    size_t bad = 0;                                       // values that are not finite, on either side
};

double log_sum_exp(const std::vector<float>& v, double top) {
    double z = 0;
    for (const float x : v) z += std::exp((double) x - top);
    return top + std::log(z);
}

Stats compare(const std::vector<float>& base, const std::vector<float>& got) {
    Stats s;
    if (base.empty() || base.size() != got.size()) {
        s.bad = std::max<size_t>(1, std::max(base.size(), got.size()));
        return s;
    }
    double dot = 0, bb = 0, gg = 0;
    for (size_t i = 0; i < base.size(); ++i) {
        const double b = base[i], g = got[i];
        if (!std::isfinite(b) || !std::isfinite(g)) {
            ++s.bad;
            continue;
        }
        dot += b * g;
        bb += b * b;
        gg += g * g;
        s.max_abs = std::max(s.max_abs, std::fabs(b - g));
        if (s.base_top < 0 || base[i] > base[(size_t) s.base_top]) {
            s.base_second = s.base_top;
            s.base_top = (int) i;
        } else if (s.base_second < 0 || base[i] > base[(size_t) s.base_second]) {
            s.base_second = (int) i;
        }
        if (s.got_top < 0 || got[i] > got[(size_t) s.got_top]) s.got_top = (int) i;
    }
    if (s.bad) return s;
    s.cosine = bb > 0 && gg > 0 ? dot / (std::sqrt(bb) * std::sqrt(gg)) : 0;
    if (s.base_second >= 0) s.margin = (double) base[(size_t) s.base_top] - (double) base[(size_t) s.base_second];
    // sum p_base * log(p_base / p_tp2) from log probabilities: no quotient, so a vanishing p_tp2 needs no epsilon
    const double zb = log_sum_exp(base, base[(size_t) s.base_top]), zg = log_sum_exp(got, got[(size_t) s.got_top]);
    for (size_t i = 0; i < base.size(); ++i) {
        const double lb = (double) base[i] - zb, lg = (double) got[i] - zg;
        s.kl += std::exp(lb) * (lb - lg);
    }
    s.kl = std::max(0.0, s.kl);
    return s;
}

/// Prints one row's figures and says whether it is within the limits.
bool within(const Args& a, const Row& base, const Row& got) {
    const Stats s = compare(base.logits, got.logits);
    const bool same = s.bad == 0 && s.base_top == s.got_top;
    const bool tie = !same && s.bad == 0 && s.margin <= kTieMargin && s.got_top == s.base_second;
    const bool ok = s.bad == 0 && s.cosine >= a.min_cos && s.kl <= a.max_kl && (same || tie);
    std::printf("    %-34s cos=%.7f kl=%.6f max_abs=%.5f top1=%s (%d, %d; margin %.4f)%s%s\n", got.name.c_str(), s.cosine,
                s.kl, s.max_abs, same ? "same" : tie ? "tie" : "DIFFERS", s.base_top, s.got_top, s.margin,
                s.bad ? (" " + std::to_string(s.bad) + " values not finite").c_str() : "", ok ? "" : "  <-- FAIL");
    return ok;
}

void compare_rows(const Args& a, const std::vector<Row>& base, const std::vector<Row>& got, const std::string& what) {
    size_t good = 0, agree = 0;
    const size_t n = std::min(base.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        good += within(a, base[i], got[i]);
        agree += base[i].pick == got[i].pick;
    }
    check(n > 0 && base.size() == got.size() && good == n,
          what + ": " + std::to_string(good) + "/" + std::to_string(base.size()) + " rows within the limits, tokens agree " +
              std::to_string(agree) + "/" + std::to_string(n));
}

/// Two tensor-mode passes: to the bit with a frozen tier, else within the limits.
void compare_repeat(const Args& a, const std::vector<Row>& first, const std::vector<Row>& again, const std::string& what) {
    if (!a.frozen) return compare_rows(a, first, again, what + " (live tier: within the limits)");
    size_t same = 0;
    const size_t n = std::min(first.size(), again.size());
    for (size_t i = 0; i < n; ++i) {
        const Row &x = first[i], &y = again[i];
        const bool eq = x.pick == y.pick && x.logits.size() == y.logits.size() && !x.logits.empty() &&
                        std::memcmp(x.logits.data(), y.logits.data(), x.logits.size() * sizeof(float)) == 0;
        if (!eq && same == i) {   // the first that differs
            const Stats s = compare(x.logits, y.logits);
            std::printf("    first difference: %s, picks %d and %d, max_abs=%.3g, kl=%.3g\n", y.name.c_str(), x.pick, y.pick,
                        s.max_abs, s.kl);
        }
        same += eq;
    }
    check(n > 0 && first.size() == again.size() && same == n,
          what + ": " + std::to_string(same) + "/" + std::to_string(first.size()) + " rows bit-exact");
}

// ---- the session's calls

struct Runner {
    bm::ModelSession& s;
    size_t n_vocab;

    /// Decodes `tok` at `pos`, each row's pick and logits into `out`. The logits are read after the window, as the server
    /// reads them, so the window itself runs the plain greedy path.
    bool window(const std::vector<int32_t>& tok, int64_t pos, const std::string& name, std::vector<Row>& out) {
        std::vector<int32_t> picks(tok.size(), -1);
        bm::DecodeRequest r;
        r.tokens = tok.data();
        r.n_tokens = (int) tok.size();
        r.pos = pos;
        if (tok.size() == 1) r.next_token = picks.data();
        else r.row_tokens = picks.data();
        if (!done(s.decode_window(r), ("decode_window, " + name).c_str())) return false;
        for (size_t t = 0; t < tok.size(); ++t) {
            Row row;
            row.name = tok.size() == 1 ? name : name + ", row " + std::to_string(t);
            row.pick = picks[t];
            row.logits.resize(n_vocab);
            if (!done(s.copy_logits((int) t, row.logits.data()), "copy_logits")) return false;
            if (!is_top(row.logits, row.pick)) check(false, row.name + ": the pick " + std::to_string(row.pick) + " is not the logits' top");
            out.push_back(std::move(row));
        }
        return true;
    }
    static bool is_top(const std::vector<float>& logits, int32_t id) {
        return id >= 0 && (size_t) id < logits.size() && logits[(size_t) id] == *std::max_element(logits.begin(), logits.end());
    }

    bool read(const int32_t* tok, int n, int64_t pos) {
        if (n <= 0) return true;
        bm::PrefillRequest p;
        p.tokens = tok;
        p.n_tokens = n;
        p.total_tokens = n;
        p.pos = pos;
        if (!done(s.prefill_chunk(p), "prefill_chunk")) return false;
        s.end_prompt();
        return true;
    }

    /// `n` steps from `anchor` at `pos`: after it the tokens of `follow`, or the session's own picks without one.
    bool steps(int32_t anchor, int64_t pos, int n, const std::vector<Row>* follow, std::vector<Row>& out) {
        for (int i = 0; i < n; ++i) {
            if (!window({anchor}, pos + i, "step " + std::to_string(i), out)) return false;
            anchor = follow ? (*follow)[(size_t) i].pick : out.back().pick;
        }
        return true;
    }

    bool save(int64_t pos, std::vector<uint8_t>& bytes) {
        basalt::core::RunningState rs;
        std::string err;
        if (!done(s.running_state(pos, true, rs), "running_state (save)")) return false;
        bytes.resize(rs.bytes());
        std::copy(rs.head.begin(), rs.head.end(), bytes.begin());
        if (basalt::core::running_copy_out(rs, bytes.data(), err)) return true;
        check(false, "the checkpoint's copy out: " + err);
        return false;
    }
    bool restore(int64_t pos, const std::vector<uint8_t>& bytes) {
        basalt::core::RunningState rs;
        std::string err;
        if (!done(s.running_state(pos, false, rs), "running_state (restore)")) return false;
        if (rs.bytes() != bytes.size()) err = "its size changed";
        if (!err.empty() || !basalt::core::running_copy_in(rs, bytes.data(), err)) {
            check(false, "the checkpoint's copy in: " + err);
            return false;
        }
        return done(s.running_restored(pos, bytes.data()), "running_restored");
    }
};

/// Check 1's rows. `base`: the baseline's, whose pick opens the window (null: this is the baseline).
bool short_rows(Runner& r, const Args& a, const std::vector<Row>* base, std::vector<Row>& out) {
    const std::vector<int32_t>& ids = a.prompt;
    r.s.kv_trim(0);
    if (!r.window({ids[0]}, 0, "one token at position 0", out)) return false;
    const int n = std::min<int>(kShortTokens, (int) ids.size()) - 1;
    r.s.kv_trim(0);
    if (!r.read(ids.data(), n, 0) || !r.window({ids[(size_t) n]}, n, "after a short prompt", out)) return false;
    std::vector<int32_t> win(kWindowRows);
    win[0] = base ? (*base)[1].pick : out[1].pick;
    for (int i = 1; i < kWindowRows; ++i) win[(size_t) i] = ids[(size_t) i % ids.size()];
    if (!r.window(win, n + 1, "window of 4", out)) return false;
    return r.window({ids[0]}, n + 3, "after 2 of 4 rows kept", out);
}

/// Check 2's rows: the whole prompt in one read, then the greedy steps.
bool long_rows(Runner& r, const Args& a, const std::vector<Row>* base, std::vector<Row>& out) {
    r.s.kv_trim(0);
    return r.read(a.prompt.data(), a.prefill, 0) && r.steps(a.prompt.back(), a.prefill, a.tokens, base, out);
}

bool rewind_check(Runner& r, const Args& a, const std::vector<Row>& base, const std::vector<Row>& first) {
    const int half = a.prefill / 2;
    const int32_t* ids = a.prompt.data();
    std::vector<Row> whole, halves, again;
    if (!long_rows(r, a, &base, whole)) return false;
    compare_repeat(a, first, whole, "the whole prompt read again after kv_trim(0)");

    // the reference is read in the same two parts: a chunk's cut may change the last bits of a batched product
    std::vector<uint8_t> state;
    r.s.kv_trim(0);
    if (!r.read(ids, half, 0) || !r.save(half, state) || !r.read(ids + half, a.prefill - half, half) ||
        !r.steps(a.prompt.back(), a.prefill, a.tokens, &base, halves))
        return false;
    r.s.kv_trim(half);
    if (!r.restore(half, state) || !r.read(ids + half, a.prefill - half, half) ||
        !r.steps(a.prompt.back(), a.prefill, a.tokens, &base, again))
        return false;
    compare_repeat(a, halves, again, "trimmed to position " + std::to_string(half) + ", restored, read and decoded again");

    const int64_t end = a.prefill + a.tokens;
    std::vector<int32_t> win(kWindowRows);
    for (int i = 0; i < kWindowRows; ++i) win[(size_t) i] = ids[(size_t) i % a.prompt.size()];
    std::vector<Row> w1, w2;
    if (!r.window(win, end, "window of 4", w1) || !r.window(win, end, "window of 4 again", w2)) return false;
    compare_repeat(a, w1, w2, "a window of 4 dropped whole and decoded again");
    return true;
}

/// After a window of 4: the log probabilities and the redraw of each row, asked for before copy_logits so that they meet the
/// head as the greedy window left it.
bool logprob_check(Runner& r, const Args& a) {
    const int64_t end = a.prefill + a.tokens;
    std::vector<int32_t> win(kWindowRows), picks(kWindowRows, -1);
    for (int i = 0; i < kWindowRows; ++i) win[(size_t) i] = a.prompt[(size_t) (i + 1) % a.prompt.size()];
    bm::DecodeRequest d;
    d.tokens = win.data();
    d.n_tokens = kWindowRows;
    d.pos = end;
    d.row_tokens = picks.data();
    if (!done(r.s.decode_window(d), "decode_window")) return false;
    for (const int32_t p : picks)
        if (p < 0 || (size_t) p >= r.n_vocab) {
            check(false, "a pick outside the vocabulary: " + std::to_string(p));
            return false;
        }
    std::vector<float> lp((size_t) kWindowRows * bk::kLogprobStride, NAN), logits(r.n_vocab);
    if (!done(r.s.row_logprobs(0, kWindowRows, picks.data(), kLogprobTop, lp.data()), "row_logprobs")) return false;
    double worst = 0;
    bool finite = true, ordered = true, drawn = true;
    for (int t = 0; t < kWindowRows; ++t) {
        if (!done(r.s.copy_logits(t, logits.data()), "copy_logits")) return false;
        const double z = log_sum_exp(logits, *std::max_element(logits.begin(), logits.end()));
        const float* row = lp.data() + (size_t) t * bk::kLogprobStride;
        const auto differs = [&](int32_t id, float got) {
            const double e = std::fabs((double) got - ((double) logits[(size_t) id] - z));
            finite = finite && std::isfinite(e);
            if (std::isfinite(e)) worst = std::max(worst, e);
        };
        differs(picks[(size_t) t], row[0]);
        for (int j = 0; j < kLogprobTop; ++j) {
            int32_t id = -1;
            std::memcpy(&id, row + 2 + 2 * j, sizeof id);
            if (id < 0 || (size_t) id >= r.n_vocab) {
                ordered = false;
                continue;
            }
            differs(id, row[3 + 2 * j]);
            if (j == 0) ordered = ordered && Runner::is_top(logits, id);
            else ordered = ordered && row[3 + 2 * j] <= row[1 + 2 * j];
        }
        int32_t token = -1;
        if (!done(r.s.resample_row(t, nullptr, nullptr, token), "resample_row")) return false;
        drawn = drawn && token == picks[(size_t) t] && Runner::is_top(logits, token);
    }
    char worst_text[32];
    std::snprintf(worst_text, sizeof worst_text, "%.3g", worst);
    check(finite && worst < kLogprobTol, std::string("row_logprobs is finite and equals copy_logits' softmax (worst ") + worst_text + ")");
    check(ordered, "row_logprobs lists the likeliest tokens in order, the top logit first");
    check(drawn, "resample_row draws the greedy pick and the top logit of every row");
    return true;
}

bool draft_check(Runner& r, const Args& a, const std::vector<Row>& greedy) {
    r.s.kv_trim(0);
    std::vector<Row> first;
    if (!r.read(a.prompt.data(), a.prefill, 0) || !r.window({a.prompt.back()}, a.prefill, "step 0", first)) return false;
    const int want = std::min(r.s.max_window() - 1, ds::kDsparkBlock);
    if (want < 1) {
        check(false, "the session verifies windows of one row: no room for a draft");
        return false;
    }
    std::vector<int32_t> out{first[0].pick};
    int64_t pos = a.prefill + 1;
    int rounds = 0, drafted = 0, kept = 0;
    bool conf_ok = true;
    float lo = 1, hi = 0;
    while ((int) out.size() < a.tokens || rounds == 0) {
        int32_t ids[ds::kDsparkBlock] = {};
        float conf[ds::kDsparkBlock] = {};
        int n = 0;
        if (!done(r.s.draft_begin(out.back(), pos, want), "draft_begin") ||
            !done(r.s.draft_end(ids, conf, want, n, {}), "draft_end"))
            return false;
        if (n < 1 || n > want) {
            check(false, "draft_end gave " + std::to_string(n) + " drafts of " + std::to_string(want));
            return false;
        }
        std::vector<int32_t> win{out.back()}, picks((size_t) n + 1, -1);
        for (int j = 0; j < n; ++j) {
            conf_ok = conf_ok && std::isfinite(conf[j]) && conf[j] >= 0.f && conf[j] <= 1.f;
            lo = std::min(lo, conf[j]);
            hi = std::max(hi, conf[j]);
            if (ids[j] < 0 || (size_t) ids[j] >= r.n_vocab) {
                check(false, "a draft outside the vocabulary: " + std::to_string(ids[j]));
                return false;
            }
            win.push_back(ids[j]);
        }
        bm::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = n + 1;
        d.pos = pos;
        d.row_tokens = picks.data();
        if (!done(r.s.decode_window(d), "decode_window over the drafts")) return false;
        int q = 0;
        while (q < n && picks[(size_t) q] == ids[q]) ++q;
        out.insert(out.end(), picks.begin(), picks.begin() + q + 1);   // the accepted drafts and the pick after them
        pos += q + 1;
        drafted += n;
        kept += q;
        ++rounds;
    }
    check(conf_ok, "every draft's confidence is finite and in [0, 1] (" + std::to_string(lo) + " to " + std::to_string(hi) + ")");
    check(true, "DSpark ran " + std::to_string(rounds) + " rounds, " + std::to_string(kept) + " of " + std::to_string(drafted) +
                    " drafts accepted");
    // told, not judged: the plain steps follow the baseline's tokens, and near-ties may fall the other way in a wider window
    size_t agree = 0;
    const size_t m = std::min(out.size(), greedy.size());
    while (agree < m && out[agree] == greedy[agree].pick) ++agree;
    std::printf("    the first %zu of %zu tokens equal the plain steps'\n", agree, m);
    return true;
}

// ---- a start and its end

struct Memory {
    uint64_t ram = 0, vram[2] = {0, 0};
};
Memory memory_now(const Args& a) {
    Memory m;
    m.ram = basalt::platform::available_memory();
    for (int c = 0; c < (a.one ? 1 : 2); ++c) m.vram[c] = basalt::core::card_free_bytes(a.dev[c]);
    return m;
}

bm::LoadRequest request(const Args& a, bool tensor, const std::string& profile, const std::string& profiles, int top_k) {
    bm::LoadRequest q;
    q.paths = {a.model};
    q.max_context = a.context;
    q.draft = a.draft;
    q.spec = a.draft ? ds::kDsparkBlock + 1 : kWindowRows;
    q.expert_profile = profile;
    q.profile_dir = profiles;
    q.diag_tier_frozen = a.frozen;
    if (a.frozen) q.diag_tier_vram = top_k;
    using Mode = basalt::program::GpuMode;
    q.gpus.mode = tensor ? Mode::Tensor : a.one ? Mode::One : Mode::Split;
    for (int c = 0; c < (tensor || !a.one ? 2 : 1); ++c) {
        bm::GpuCards::Card k;
        k.device = k.index = a.dev[c];
        k.label = "GPU " + std::to_string(a.dev[c]);
        k.free = basalt::core::card_free_bytes(a.dev[c]);
        q.gpus.cards.push_back(k);
    }
    return q;
}

/// Starts the model, hands its session to `body`, and gives everything back before it returns.
template <class Body>
bool with_model(const Args& a, const bm::LoadRequest& q, size_t n_vocab, const char* mode, Body&& body) {
    std::printf("== %s: loading\n", mode);
    if (cudaSetDevice(a.dev[0]) != cudaSuccess) {   // the model's main card is the current device
        check(false, "cudaSetDevice(" + std::to_string(a.dev[0]) + ")");
        return false;
    }
    const std::unique_ptr<bm::ModelAdapter> adapter = ds::make_adapter();
    bm::Started st;
    if (!done(adapter->start(q, st), (std::string("start, gpu-mode ") + mode).c_str())) return false;
    if (st.model->desc().n_vocab != (int64_t) n_vocab || st.model->context() < a.context) {
        check(false, "the started model's vocabulary or context is not what was asked");
        return false;
    }
    Runner r{*st.sessions.front(), n_vocab};
    return body(r);
}

// ---- the command line

int usage(const std::string& why) {
    std::fprintf(stderr,
                 "ds41_tp2_parity: %s\n"
                 "usage: ds41_tp2_parity --model FILE.basalt [--baseline split|one] [--dev0 N] [--dev1 N] [--context N]\n"
                 "         [--draft 0|1] [--diag-tier-frozen | --no-frozen] [--tokens N] [--prompt ID,ID,...]\n"
                 "         [--prefill-len N] [--max-kl X] [--min-cos X]\n",
                 why.c_str());
    return 2;
}

bool to_int(const std::string& s, long lo, long hi, int& out) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0' || errno != 0 || v < lo || v > hi) return false;
    out = (int) v;
    return true;
}
bool to_double(const std::string& s, double& out) {
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return !s.empty() && *end == '\0' && std::isfinite(out);
}
bool to_ids(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    for (size_t at = 0; at <= s.size();) {
        const size_t comma = std::min(s.find(',', at), s.size());
        int id = 0;
        if (!to_int(s.substr(at, comma - at), 0, INT32_MAX, id)) return false;
        out.push_back(id);
        at = comma + 1;
    }
    return true;
}

/// Empty when the flags are good, else what is wrong. The prompt ends up prefill + 1 ids long.
std::string parse(int argc, char** argv, Args& a) {
    bool prefill_given = false;
    int draft = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        if (f == "--diag-tier-frozen" || f == "--no-frozen") {
            a.frozen = f == "--diag-tier-frozen";
            continue;
        }
        if (i + 1 >= argc) return f + ": an unknown flag, or its value is missing";
        const std::string v = argv[++i];
        bool ok = true;
        if (f == "--model") a.model = v;
        else if (f == "--baseline") ok = v == "split" || v == "one", a.one = v == "one";
        else if (f == "--dev0") ok = to_int(v, 0, 255, a.dev[0]);
        else if (f == "--dev1") ok = to_int(v, 0, 255, a.dev[1]);
        else if (f == "--context") ok = to_int(v, 1024, INT_MAX, a.context);
        else if (f == "--draft") ok = to_int(v, 0, 1, draft);
        else if (f == "--tokens") ok = to_int(v, 1, 1024, a.tokens);
        else if (f == "--prompt") ok = to_ids(v, a.prompt);
        else if (f == "--prefill-len") ok = prefill_given = to_int(v, 2, INT_MAX - 1, a.prefill);
        else if (f == "--max-kl") ok = to_double(v, a.max_kl);
        else if (f == "--min-cos") ok = to_double(v, a.min_cos);
        else return f + ": unknown flag";
        if (!ok) return f + " " + v + ": not a value it takes";
    }
    a.draft = draft == 1;
    if (a.dev[0] == a.dev[1]) return "--dev0 and --dev1 must differ";
    if (!a.prompt.empty()) {
        if (!prefill_given) a.prefill = (int) a.prompt.size() - 1;
        if (a.prefill < 2) return "--prompt needs three ids or more";
    }
    // past the greedy steps: a window of 4, or the last round's drafts
    const int64_t past = std::max(kWindowRows, 2 * (ds::kDsparkBlock + 1));
    if ((int64_t) a.prefill + a.tokens + past > a.context) return "--prefill-len and --tokens do not fit --context";
    return {};
}

/// Repeats the given ids, or draws the default ones, to prefill + 1.
void fill_prompt(Args& a, int64_t n_vocab) {
    const size_t want = (size_t) a.prefill + 1, given = a.prompt.size();
    a.prompt.resize(want);
    uint32_t x = 12345;
    for (size_t i = given; i < want; ++i) {
        x = x * 1664525u + 1013904223u;
        a.prompt[i] = given ? a.prompt[i % given] : (int32_t) ((1000 + (x >> 8) % 30000) % (uint64_t) n_vocab);
    }
}

int run(Args a) {
    ds::Geometry geo;
    bool drafter = false;
    {
        ds::Pack pack;
        std::string err;
        if (!ds::open_pack(a.model, pack, err)) {
            check(false, "opening the pack: " + err);
            return 1;
        }
        geo = pack.geo;
        drafter = pack.dspark.bytes > 0;
    }
    if (a.draft && !drafter) return usage("--draft 1: the pack has no dspark/gguf section");
    fill_prompt(a, geo.n_vocab);
    for (const int32_t id : a.prompt)
        if (id >= geo.n_vocab) return usage("--prompt: id " + std::to_string(id) + " is past the vocabulary of " + std::to_string(geo.n_vocab));

    // the profiles the engine starts this pack with: without one the two modes may seed different experts
    const std::string profiles = basalt::platform::install_root() + "/data/profiles";
    const std::string key = "deepseek41-" + std::to_string(geo.n_layers) + "x" + std::to_string(geo.n_expert);
    if (const std::string miss = basalt::core::missing_shipped_profile(profiles, ds::make_adapter()->shipped_profiles(key)); !miss.empty()) {
        check(false, miss);
        return 1;
    }
    std::string profile = profiles + "/" + key + ".prof";
    uint64_t bytes = 0;
    if (!basalt::platform::file_size(profile, bytes) || bytes == 0) profile.clear();

    int tried = 0;
    const int linked = basalt::core::enable_peer_access(std::max(a.dev[0], a.dev[1]) + 1, tried);   // as the engine's start does
    const char* base_mode = a.one ? "one" : "split";
    std::printf("ds41_tp2_parity: tensor on GPUs %d,%d against %s; context %d, prompt %d + %d tokens, %s tier, drafter %s; "
                "limits cos >= %g, kl <= %g; peer access %d of %d\n",
                a.dev[0], a.dev[1], base_mode, a.context, a.prefill, a.tokens, a.frozen ? "frozen" : "live",
                a.draft ? "on" : "off", a.min_cos, a.max_kl, linked, tried);

    const size_t n_vocab = (size_t) geo.n_vocab;
    std::vector<Row> base_short, base_long;
    const Memory before = memory_now(a);
    if (!with_model(a, request(a, false, profile, profiles, geo.n_used), n_vocab, base_mode, [&](Runner& r) {
            return short_rows(r, a, nullptr, base_short) && long_rows(r, a, nullptr, base_long);
        }))
        return 1;
    // The destructors give the memory back. No cudaDeviceReset: the process keeps CUDA objects past a model (the abort word,
    // the peer access just enabled), which a reset would leave dangling for the second load.
    const Memory after = memory_now(a);
    const auto gib = [](uint64_t b) { return (double) b / (double) (1ull << 30); };
    std::printf("== %s: freed; RAM available %.1f GiB (%.1f before it), VRAM free %.2f / %.2f GiB (%.2f / %.2f before it)\n",
                base_mode, gib(after.ram), gib(before.ram), gib(after.vram[0]), gib(after.vram[1]), gib(before.vram[0]),
                gib(before.vram[1]));
    if (after.ram + (8ull << 30) < before.ram) std::printf("  WARNING: the baseline left more than 8 GiB of RAM taken\n");
    for (int c = 0; c < 2; ++c)
        if (after.vram[c] + (1ull << 30) < before.vram[c])
            std::printf("  WARNING: the baseline left more than 1 GiB taken on GPU %d\n", a.dev[c]);

    const bool ran = with_model(a, request(a, true, profile, profiles, geo.n_used), n_vocab, "tensor", [&](Runner& r) {
        std::vector<Row> got_short, got_long;
        std::printf("-- check 1: single steps and a verify window\n");
        if (!short_rows(r, a, &base_short, got_short)) return false;
        compare_rows(a, base_short, got_short, "short prompt");
        std::printf("-- check 2: a prompt of %d tokens and %d greedy steps\n", a.prefill, a.tokens);
        if (!long_rows(r, a, &base_long, got_long)) return false;
        compare_rows(a, base_long, got_long, "batched prompt and decode");
        // each later check starts from kv_trim(0) or its own window: one that fails to run does not keep the next from it
        bool all = true;
        std::printf("-- check 3: rewind\n");
        all = rewind_check(r, a, base_long, got_long) && all;
        std::printf("-- check 4: log probabilities and redraws\n");
        std::vector<Row> fresh;
        all = long_rows(r, a, &base_long, fresh) && logprob_check(r, a) && all;
        if (a.draft) {
            std::printf("-- check 5: DSpark\n");
            all = draft_check(r, a, got_long) && all;
        }
        return all;
    });
    return ran && failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a hang or a crash leaves the lines up to it
    Args a;
    if (const std::string why = parse(argc, argv, a); !why.empty()) return usage(why);
    uint64_t bytes = 0;
    if (a.model.empty() || !basalt::platform::file_size(a.model, bytes)) {
        std::printf("ds41_tp2_parity: SKIP (%s)\n", a.model.empty() ? "no --model" : ("no file " + a.model).c_str());
        return kSkip;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= std::max(a.dev[0], a.dev[1])) {
        std::printf("ds41_tp2_parity: SKIP (GPUs %d and %d are not both here; CUDA sees %d)\n", a.dev[0], a.dev[1], devices);
        return kSkip;
    }
    const int code = run(std::move(a));
    if (code != 2) std::printf("ds41_tp2_parity: %s (%d failed)\n", code == 0 ? "PASS" : "FAIL", failures);
    return code;
}
