// src/program/serve/slot_forecast.hpp - lossless history forecasters for repeating records, numeric progressions,
// systematic edits and confident neural-to-history rejoins (verified token-for-token by the target model).
#pragma once

#include "state.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <vector>

namespace basalt::program::serve {

// In a repeating record, three confident picks can identify a fixed span ahead in committed output.
static inline int consensus_tail(const std::vector<int32_t>& ids, int64_t produced, const int32_t* pick, int room,
                                 int32_t* tail) {
    const int recent = (int) std::min<int64_t>({1024, produced - 1, (int64_t) ids.size()});
    if (recent < 12 || room < 2) return 0;
    const int32_t* base = ids.data() + (ids.size() - (size_t) recent);
    const int32_t* source = nullptr;
    int n = std::min(room, 12), found = 0;
    for (int i = recent - 3; i >= 0; --i) {
        if (base[i] != pick[0] || base[i + 1] != pick[1] || base[i + 2] != pick[2]) continue;
        const int32_t* after = base + i + 3;
        n = std::min(n, recent - i - 3);
        if (!source) {
            source = after;
        } else {
            int j = 0;
            while (j < n && source[j] == after[j]) ++j;
            n = j;
        }
        if (n < 2) return 0;
        if (++found == 3) {
            n = n >= 12 ? 12 : n >= 8 ? 8 : n >= 4 ? 4 : 2;
            std::copy_n(source, n, tail);
            return n;
        }
    }
    return 0;
}

static inline int decimal_value(std::string_view bytes) {
    if (bytes.empty() || bytes.size() > 3 || (bytes.size() > 1 && bytes.front() == '0')) return -1;
    int value = 0;
    for (char c : bytes) {
        if (c < '0' || c > '9') return -1;
        value = value * 10 + (c - '0');
    }
    return value;
}

// Read-only plain-piece lookup; no vocabulary scan or mutation of tokenizer buffers.
static inline int32_t decimal_id(const Runtime& rt, int value) {
    if (value < 0 || value > 999) return -1;
    char digits[3];
    const auto result = std::to_chars(digits, digits + sizeof digits, value);
    const int32_t id = rt.text_tokenizer.whole_id({digits, (size_t) (result.ptr - digits)});
    return id >= 0 && id < rt.n_vocab && decimal_value(rt.token_bytes(id)) == value ? id : -1;
}

static inline int predict_tail(const Runtime& rt, const std::vector<int32_t>& ids, int64_t produced,
                               const int32_t* pick, int room, int32_t* tail, bool pair) {
    const int exact = pair ? 0 : consensus_tail(ids, produced, pick, room, tail);
    const int recent = (int) std::min<int64_t>({1024, produced - 1, (int64_t) ids.size()});
    const int cap = std::min(room, pair ? 13 : 12);
    if (recent < 12 || cap < 2 || exact == cap) return exact;
    const int32_t* base = ids.data() + (ids.size() - (size_t) recent);
    auto number = [&](int32_t id) { return decimal_value(rt.token_bytes(id)); };
    const bool digits[3] = {number(pick[0]) >= 0, number(pick[1]) >= 0, number(pick[2]) >= 0};
    int next[16];
    int count = 0;
    for (int i = recent - 4; i >= 0 && count < 16; --i) {
        int j = 0;
        while (j < 3 && (base[i + j] == pick[j] || (digits[j] && number(base[i + j]) >= 0))) ++j;
        if (j == 3) next[count++] = i + 3;
    }
    int32_t candidate[13];
    int n = 0;
    for (; n < cap; ++n) {
        int from = 0;
        while (from < count && next[from] + n >= recent) ++from;
        if (count - from < 3) break;
        auto at = [&](int age) { return base[next[from + age] + n]; };
        if (at(0) == at(1) && at(1) == at(2)) {
            candidate[n] = at(0);
            continue;
        }
        const int a = number(at(0)), b = number(at(1)), c = number(at(2));
        if (a >= 0 && b >= 0 && c >= 0 && a - b == b - c) {
            const int32_t id = decimal_id(rt, a + (a - b));
            if (id >= 0) {
                candidate[n] = id;
                continue;
            }
        }
        int period = 2;
        for (; 2 * period <= count - from; ++period) {
            int j = 0;
            while (j < period && at(j) == at(j + period)) ++j;
            if (j == period) break;
        }
        if (2 * period > count - from) break;
        candidate[n] = at(period - 1);
    }
    const int adjust = pair ? 1 : 0;
    n = n >= 12 + adjust ? 12 + adjust : n >= 8 + adjust ? 8 + adjust : n >= 4 + adjust ? 4 + adjust : n >= 2 + adjust ? 2 + adjust : 0;
    if (n <= exact || !std::equal(tail, tail + exact, candidate)) return exact;
    std::copy_n(candidate, n, tail);
    return n;
}

static inline int record_tail(const Runtime& rt, const std::vector<int32_t>& ids, int64_t produced,
                              const int32_t* pick, int room, int32_t* tail, bool pair) {
    const int n = predict_tail(rt, ids, produced, pick, room, tail, pair);
    for (int j = 0; j < n; ++j)
        if (tail[j] < 0 || tail[j] >= rt.n_vocab || rt.token_bytes(tail[j]).empty()) return 0;
    return n;
}

// Systematic single-token file edit: require >= 2 consistent substitutions in an aligned run before forecasting.
template <class Slot>
static inline int edit_forecast(const Runtime& rt, const Slot& sl, int cap, int32_t* out) {
    if (sl.produced < 24 || cap < 8 || (sl.guard && sl.guard->on()) || sl.produced - 1 > (int64_t) sl.ids.size()) return 0;
    const int64_t prompt = (int64_t) sl.ids.size() - sl.produced + 1;
    if (prompt < 31) return 0;
    const auto* ids = sl.ids.data();
    const auto* end = ids + sl.ids.size();
    const int history = (int) std::min<int64_t>(sl.produced, 96);
    const int64_t floor = std::max<int64_t>(24, prompt - 4096);
    int tried = 0;
    for (int64_t i = prompt - 7; i >= floor; --i) {
        if ((ids[i - 1] == sl.x) + (ids[i - 4] == end[-3]) + (ids[i - 8] == end[-7]) < 2) continue;
        if (++tried > 12) break;
        int32_t before = -1, after = -1;
        int changed = 0, n = 0;
        for (; n < history && n < i; ++n) {
            const int32_t src = ids[i - 1 - n], dst = n ? end[-n] : sl.x;
            if (src == dst) continue;
            if (!changed) before = src, after = dst;
            if (src != before || dst != after) break;
            ++changed;
        }
        if (n < 24 || changed < 2 || 5 * changed > n) continue;
        bool consistent = true;
        for (int j = 0; j < n; ++j)
            if (ids[i - 1 - j] == before && (j ? end[-j] : sl.x) != after) {
                consistent = false;
                break;
            }
        if (!consistent) continue;
        const int bound = (int) std::min<int64_t>({15, cap - 1, prompt - i});
        int k = 0;
        for (; k < bound; ++k) {
            const int32_t id = ids[i + k] == before ? after : ids[i + k];
            if (id < 0 || id >= rt.n_vocab || rt.token_bytes(id).empty()) break;
            out[k] = id;
        }
        if (k >= 7) return k >= 15 ? 15 : k >= 11 ? 11 : 7;
    }
    return 0;
}

template <class Slot>
static inline int span_forecast(const Runtime& rt, const Slot& sl, int cap, int32_t* out) {
    const int n = (int) std::min<int64_t>({sl.produced, (int64_t) sl.ids.size() + 1, 384});
    if (n < 33 || cap < 8) return 0;
    const auto* ids = sl.ids.data() + sl.ids.size() - (n - 1);
    int pos[3], count = 0;
    for (int i = n - 13; i >= 2 && count < 3; --i) {
        if (ids[i] != sl.x || ids[i - 1] != ids[n - 2] || ids[i - 2] != ids[n - 3]) continue;
        pos[count++] = i + 1;
        i -= 9;
    }
    if (count < 3) return 0;
    int k = 0;
    const int bound = std::min({15, cap - 1, n - 1 - pos[0]});
    for (; k < bound; ++k) {
        const int32_t id = ids[pos[0] + k];
        if (id != ids[pos[1] + k] || id != ids[pos[2] + k] || id < 0 || id >= rt.n_vocab || rt.token_bytes(id).empty()) break;
        out[k] = id;
    }
    if (k >= 7 && sl.guard && sl.guard->on()) k = sl.guard->refine_drafts(out, k, k, false, false, false).kept;
    return k >= 15 ? 15 : k >= 11 ? 11 : k >= 7 ? 7 : 0;
}

// Predict repeating record layouts (JSON/tables/numbered lists) up to 31 proposals without a neural draft pass.
template <class Slot>
static inline int row_forecast(const Runtime& rt, const Slot& sl, int cap, int32_t* out) {
    const bool wide = cap >= 32 && (!sl.guard || !sl.guard->on());
    const int n = (int) std::min<int64_t>({sl.produced, (int64_t) sl.ids.size() + 1, wide ? 3 * 160 : 3 * 128});
    if (n < 24 || cap < 8) return 0;
    auto last = [&](int back) -> int32_t { return back ? sl.ids[sl.ids.size() - (size_t) back] : sl.x; };
    auto number = [&](int32_t id) { return decimal_value(rt.token_bytes(id)); };
    for (int stride = 8; stride <= n / 3; ++stride) {
        int constants = 0, irregular = -1;
        bool ok = true;
        for (int i = 0; i < stride; ++i) {
            const int32_t a = last(i), b = last(i + stride), c = last(i + 2 * stride);
            if (a == b && b == c) {
                ++constants;
                continue;
            }
            const int x = number(a), y = number(b), z = number(c);
            if (x < 0 || y < 0 || z < 0) {
                ok = false;
                break;
            }
            if (x - y != y - z) {
                if (irregular >= 0) {
                    ok = false;
                    break;
                }
                irregular = i;
            }
        }
        if (!ok || constants < 6) continue;
        int32_t next = -1;
        if (irregular >= 0) {
            if (sl.produced < 1 || (int64_t) sl.ids.size() < sl.produced - 1) return 0;
            const int64_t end = (int64_t) sl.ids.size() - sl.produced + 1;
            int32_t x = -1, y = -1, z = -1;
            for (int64_t j = std::max<int64_t>(0, end - 2048); j < end; ++j) {
                const int32_t id = sl.ids[(size_t) j];
                if (rt.token_bytes(id).empty()) {
                    x = y = z = -1;
                    continue;
                }
                if (number(id) < 0) continue;
                if (x == last(irregular + 2 * stride) && y == last(irregular + stride) && z == last(irregular)) {
                    if (next >= 0 && next != id) return 0;
                    next = id;
                }
                x = y;
                y = z;
                z = id;
            }
            if (next < 0) break;
        }
        int k = 0;
        for (; k < std::min(wide ? 31 : 15, cap - 1); ++k) {
            const int back = stride - 1 - k % stride;
            const int32_t a = last(back), b = last(back + stride);
            int32_t id = a;
            if (back == irregular) {
                if (k >= stride) break;
                id = next;
            } else if (a != b) {
                const int x = number(a), y = number(b);
                id = decimal_id(rt, x + (1 + k / stride) * (x - y));
            }
            if (id < 0 || id >= rt.n_vocab || rt.token_bytes(id).empty()) break;
            out[k] = id;
        }
        if (k >= 7 && sl.guard && sl.guard->on()) k = sl.guard->refine_drafts(out, k, k, false, false, false).kept;
        return k >= 31 ? 31 : k >= 15 ? 15 : k >= 11 ? 11 : k >= 7 ? 7 : 0;
    }
    const int span = span_forecast(rt, sl, cap, out);
    return span ? span : edit_forecast(rt, sl, cap, out);
}

// Confident 2-3 token neural chain re-entering earlier text: append matched continuation behind it.
static inline int rejoin_tail(const Runtime& rt, const basalt::spec::SuffixDrafter& index, const int32_t* picks,
                              const float* probability, int rows, int capacity, int32_t* tail) {
    if (rows < 3 || rows > 4 || capacity < 8) return 0;
    float confidence = 1.0f;
    for (int i = 0; i < rows - 1; ++i) {
        const float p = probability[i];
        if (!(p > 0.0f && p <= 1.0f)) return 0;
        confidence *= p;
    }
    if (confidence < 0.80f) return 0;
    int matched = 0;
    const int available = index.propose_after(picks, (size_t) (rows - 1), std::min(16, capacity) - rows, tail, &matched);
    if (matched < 6 || available < 8 - rows) return 0;
    const int n = (matched >= 16 && available >= 16 - rows ? 16 : 8) - rows;
    for (int i = 0; i < n; ++i)
        if (tail[i] < 0 || tail[i] >= rt.n_vocab || rt.token_bytes(tail[i]).empty())
            return i >= 8 - rows ? 8 - rows : 0;
    return n;
}

template <class Slot>
static inline bool verify_plain_ids(const Slot& sl, const basalt::kernels::SamplerParams& sp) {
    if (sp.greedy) return true;
    return sp.temperature > 0.f && sp.temperature <= 1.f && sp.think_temperature < 0.f &&
           ((sp.top_k > 0 && sp.top_k <= basalt::kernels::kSamplerNarrowMax) ||
            (sp.top_k <= 0 && sp.top_p == 1.f && sp.min_p > 0.f && sp.min_p <= 1.f && sp.penalty_last_n == 0 &&
             sp.smooth_factor == 0.f)) &&
           sp.xtc_prob <= 0.f && sp.dyna_low == sp.dyna_high && (!sl.guard || !sl.guard->on());
}

}  // namespace basalt::program::serve
