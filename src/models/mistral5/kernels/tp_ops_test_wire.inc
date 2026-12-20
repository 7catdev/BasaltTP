// src/models/mistral5/kernels/tp_ops_test_wire.inc - tp_ops_test.cpp's checks of the decode stream step's all-reduce
// (tp_ar_stream_step) over each wire (tp_ar_wire.cuh: fp32, bf16, block-32 MXFP8), and its 2-GPU latency bench.
// Included by tp_ops_test.cpp inside its anonymous namespace, after the Ranks, Graphs and bf16_rne helpers.
//
// Every wire, both links, direct and 6 graph replays with fresh inputs (past the 4-slot ring's wrap), rows 1, 8, 9, 16,
// with and without update2, 0 to 2 reads: both ranks hold the same bits (streams, reads, q8_1 codes); fp32's streams
// match the unfused stream_step exactly (its reads within 1e-5); bf16's match it exactly once fed the same BF16-rounded
// partials, and are within
// cos >= 0.99998 and max |err| / max |ref| < 0.01 of FP32; fp8 within cos >= 0.9985 of FP32.

}  // namespace
namespace basalt::models::mistral5 {
int tp_dec_ar_wire_mode(int set, bool p2p);   // tp_ops.cu: set >= 0 pins the wire, -1 unpins it
}  // namespace basalt::models::mistral5
namespace {

const char* const kWireNames[3] = {"fp32", "bf16", "fp8"};

struct Acc {   // the worst over a case's runs
    double cos = 1.0, rel = 0.0, md = 0.0;
    void add(const std::vector<float>& got, const std::vector<float>& ref, const std::vector<float>* base = nullptr) {
        double gg = 0, rr = 0, gr = 0, mr = 0, me = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double b = base ? (*base)[i] : 0.0, g = got[i] - b, r = ref[i] - b;
            gg += g * g, rr += r * r, gr += g * r;
            mr = std::max(mr, std::fabs(r)), me = std::max(me, std::fabs(g - r));
        }
        cos = std::min(cos, gg > 0 && rr > 0 ? gr / std::sqrt(gg * rr) : (gg == rr ? 1.0 : 0.0));
        rel = std::max(rel, mr > 0 ? me / mr : me);
        md = std::max(md, me);
    }
};

float bf16_round(float f) {
    const uint32_t v = (uint32_t) bf16_rne(f) << 16;
    float r;
    std::memcpy(&r, &v, 4);
    return r;
}

void test_ar_stream_step(Ranks& rk) {
    constexpr int W = 3072, qbytes = (W / 32) * 36, kRuns = 7;
    constexpr size_t kS = m5::kStreams;
    constexpr float max_forget = 0.9f, eps = 1e-5f;
    Rng rng{0xfeedfacecafebeefull};
    for (int wire = 0; wire < 3; ++wire) {
        m5::tp_dec_ar_wire_mode(wire, true);
        for (int rows : {1, 8, 9, 16})
            for (int has_u2 : {0, 1})
                for (int nr : {0, 1, 2}) {
                    const size_t ns = (size_t) rows * m5::kStreams * W, nu = (size_t) rows * W, nq = (size_t) rows * qbytes;
                    std::vector<float> wr(m5::kStreams), ret(m5::kStreams), rl0(m5::kStreams), rl1(m5::kStreams), n0(W),
                        n1(W);
                    for (auto* v : {&wr, &ret, &rl0, &rl1})
                        for (float& x : *v) x = rng.uni(-1.f, 1.f);
                    for (float& x : n0) x = rng.uni(0.5f, 1.5f);
                    for (float& x : n1) x = rng.uni(0.5f, 1.5f);
                    DBuf<float> ds[2] = {{0, ns}, {1, ns}}, du[2] = {{0, nu}, {1, nu}}, dv[2] = {{0, nu}, {1, nu}};
                    DBuf<float> dwr[2] = {{0, kS}, {1, kS}}, dret[2] = {{0, kS}, {1, kS}}, drl0[2] = {{0, kS}, {1, kS}},
                                drl1[2] = {{0, kS}, {1, kS}};
                    DBuf<float> dn0[2] = {{0, (size_t) W}, {1, (size_t) W}}, dn1[2] = {{0, (size_t) W}, {1, (size_t) W}};
                    DBuf<float> do0[2] = {{0, nu}, {1, nu}}, do1[2] = {{0, nu}, {1, nu}};
                    DBuf<uint8_t> dq0[2] = {{0, nq}, {1, nq}}, dq1[2] = {{0, nq}, {1, nq}};
                    for (int r = 0; r < 2; ++r) {
                        dwr[r].up(wr); dret[r].up(ret); drl0[r].up(rl0); drl1[r].up(rl1); dn0[r].up(n0); dn1[r].up(n1);
                    }
                    auto op = [&](int r, cudaStream_t st) {
                        const m5::StreamRead rd[2] = {{drl0[r].p, dn0[r].p, do0[r].p, nr == 1 ? dq0[r].p : nullptr},
                                                      {drl1[r].p, dn1[r].p, do1[r].p, dq1[r].p}};
                        m5::tp_ar_stream_step(ds[r].p, du[r].p, has_u2 ? dv[r].p : nullptr, dwr[r].p, dret[r].p,
                                              max_forget, rd, nr, eps, rows, W, rk.sync[r], st);
                    };
                    Graphs gr(rk, op);
                    // the unfused reference on card 0 (tp_allreduce + stream_step) of a given summed update
                    DBuf<float> rs(0, ns), ru(0, nu), ro0(0, nu), ro1(0, nu);
                    DBuf<uint8_t> rq0(0, nq), rq1(0, nq);
                    auto reference = [&](const std::vector<float>& s0, const std::vector<float>& sum_u) {
                        rs.up(s0); ru.up(sum_u);
                        CK(cudaSetDevice(0));
                        const m5::StreamRead rrd[2] = {{drl0[0].p, dn0[0].p, ro0.p, nr == 1 ? rq0.p : nullptr},
                                                       {drl1[0].p, dn1[0].p, ro1.p, rq1.p}};
                        m5::stream_step(rs.p, ru.p, nullptr, dwr[0].p, dret[0].p, max_forget, rrd, nr, eps, rows, W, rk.st[0]);
                        CK(cudaStreamSynchronize(rk.st[0]));
                    };
                    bool bits = true, exact = true, nan = false;
                    int qdiff = 0;
                    Acc acc;
                    for (int run = 0; run < kRuns; ++run) {
                        std::vector<float> s0(ns), u[2] = {std::vector<float>(nu), std::vector<float>(nu)},
                                                   v[2] = {std::vector<float>(nu), std::vector<float>(nu)};
                        for (float& x : s0) x = rng.uni(-1.f, 1.f);
                        for (int r = 0; r < 2; ++r) {
                            for (float& x : u[r]) x = rng.uni(-1.f, 1.f) * (run & 1 ? 1e-3f : 1.f);
                            for (float& x : v[r]) x = rng.uni(-1.f, 1.f);
                            ds[r].up(s0); du[r].up(u[r]); dv[r].up(v[r]);
                        }
                        if (run == 0) rk.run(op);
                        else gr.replay();
                        const auto g_s = ds[0].down(), g_o0 = do0[0].down(), g_o1 = do1[0].down();
                        const auto g_q0 = dq0[0].down(), g_q1 = dq1[0].down();
                        bits = bits && g_s == ds[1].down() && g_o0 == do0[1].down() && g_o1 == do1[1].down() &&
                               g_q0 == dq0[1].down() && g_q1 == dq1[1].down();
                        nan = nan || has_nan(g_s) || has_nan(g_o0) || has_nan(g_o1);
                        std::vector<float> sum_u(nu), sum_w(nu);   // FP32 partials; the same as BF16 crosses the wire
                        for (size_t i = 0; i < nu; ++i) {
                            const float p0 = has_u2 ? u[0][i] + v[0][i] : u[0][i], p1 = has_u2 ? u[1][i] + v[1][i] : u[1][i];
                            sum_u[i] = p0 + p1;
                            sum_w[i] = bf16_round(p0) + bf16_round(p1);
                        }
                        if (wire == 1) {   // bf16: the exact sum of the rounded partials
                            reference(s0, sum_w);
                            exact = exact && rs.down() == g_s;   // the reads differ from the unfused kernel's in the norm's order
                        }
                        reference(s0, sum_u);
                        const auto r_s = rs.down(), r_o0 = ro0.down(), r_o1 = ro1.down();
                        acc.add(g_s, r_s, &s0);
                        if (nr >= 1) acc.add(g_o0, r_o0);
                        if (nr >= 2) acc.add(g_o1, r_o1);
                        if (wire == 0) {
                            const auto r_q0 = rq0.down(), r_q1 = rq1.down();
                            for (size_t i = 0; i < nq; ++i) qdiff += (nr == 1 && g_q0[i] != r_q0[i]) + (nr == 2 && g_q1[i] != r_q1[i]);
                            exact = exact && r_s == g_s;
                        }
                    }
                    bool ok = bits && !nan && rk.healthy();
                    if (wire == 0) ok = ok && exact && acc.md <= 1e-5 && qdiff <= 16 * kRuns;
                    if (wire == 1) ok = ok && exact && acc.cos >= 0.99998 && acc.rel < 0.01;
                    if (wire == 2) ok = ok && acc.cos >= 0.9985;
                    expect(ok, "tp_ar_stream_step %s wire=%s rows=%d u2=%d reads=%d (direct + %d graph replays): ranks bit_same=%d "
                           "exact=%s min cos=%.7f max rel=%.2e max diff=%.2e qdiff=%d",
                           rk.name(), kWireNames[wire], rows, has_u2, nr, kRuns - 1, bits, wire == 2 ? "n/a" : exact ? "1" : "0", acc.cos, acc.rel, acc.md, qdiff);
                }
    }
    m5::tp_dec_ar_wire_mode(-1, true);
}

// The decode window's all-reduce, 2 cards: a graph of kCalls back-to-back tp_ar_stream_step a rank (width 3072, one
// read with its q8_1 codes), replayed together; us a call, the best of 5 replays.
void bench_ar_wire(Ranks& rk) {
    constexpr int W = 3072, kCalls = 200, kMaxRows = 16;
    std::vector<float> host((size_t) kMaxRows * m5::kStreams * W);
    Rng rng{0xbe7c4ull};
    for (float& x : host) x = rng.uni(-1.f, 1.f);
    DBuf<float> ds[2] = {{0, host.size()}, {1, host.size()}}, du[2] = {{0, host.size()}, {1, host.size()}};
    DBuf<float> dg[2] = {{0, (size_t) m5::kStreams}, {1, (size_t) m5::kStreams}}, dn[2] = {{0, (size_t) W}, {1, (size_t) W}}, dout[2] = {{0, host.size()}, {1, host.size()}};
    DBuf<uint8_t> dq[2] = {{0, (size_t) kMaxRows * W}, {1, (size_t) kMaxRows * W}};
    for (int r = 0; r < 2; ++r) {
        ds[r].up(host); du[r].up(host); dg[r].up({0.1f, 0.2f, 0.3f}); dn[r].up(std::vector<float>(W, 1.f));
    }
    std::printf("bench tp_ar_stream_step %s W=%d (us a call, %d calls a graph, best of 5)\n", rk.name(), W, kCalls);
    std::printf("  rows      fp32      bf16       fp8   bf16/fp32  fp8/fp32\n");
    for (int rows : {1, 5, 9, 16}) {
        double us[3] = {};
        for (int wire = 0; wire < 3; ++wire) {
            m5::tp_dec_ar_wire_mode(wire, true);
            Graphs gr(rk, [&](int r, cudaStream_t st) {
                const m5::StreamRead rd[1] = {{dg[r].p, dn[r].p, dout[r].p, dq[r].p}};
                for (int c = 0; c < kCalls; ++c)
                    m5::tp_ar_stream_step(ds[r].p, du[r].p, nullptr, dg[r].p, dg[r].p, 0.9f, rd, 1, 1e-5f, rows, W, rk.sync[r], st);
            });
            gr.replay();
            double best = 1e30;
            for (int it = 0; it < 5; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                gr.replay();
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            us[wire] = best / kCalls;
        }
        std::printf("  %4d  %8.2f  %8.2f  %8.2f  %9.3f  %8.3f\n", rows, us[0], us[1], us[2], us[1] / us[0], us[2] / us[0]);
    }
    m5::tp_dec_ar_wire_mode(-1, true);
    expect(rk.healthy(), "bench tp_ar_stream_step %s: the pair stayed healthy", rk.name());
}
