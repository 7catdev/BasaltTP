// src/models/mistral5/kernels/tp_ops_test_wire.inc - tp_ops_test.cpp's checks of the decode stream step's all-reduce
// (tp_ar_stream_step) over each wire (tp_ar_wire.cuh: fp32, bf16, block-32 MXFP8), and its 2-GPU latency bench; the same
// step with the MoE latent riding along (tp_ar_attn_moe_stream_step) and the fused MoE dispatch (tp_moe_dispatch.cu).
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

// ---- the fused MoE dispatch (tp_moe_route_plan_ring_q8) against router_select + the choice log + native_quantize_q8_1
// + moe_plan + moe_ring: rows 1, 5, 9, 16, k 10, width 768, 512 experts (ties in the biased scores and a NaN logit),
// every pair on the cards and some off them, card 0 with the ring and card 1 without, direct and 3 graph replays with
// fresh inputs. Every output must be the same bytes, the doorbell's words and staging included.

struct Mapped {   // mapped pinned host memory: the doorbell's words and staging
    void* p = nullptr;
    size_t bytes = 0;
    explicit Mapped(size_t b) : bytes(b) {
        CK(cudaHostAlloc(&p, b, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(p, 0, b);
    }
    ~Mapped() { cudaFreeHost(p); }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    std::vector<uint8_t> bytes_now() const {
        const auto* b = static_cast<const volatile uint8_t*>(p);
        std::vector<uint8_t> v(bytes);
        for (size_t i = 0; i < bytes; ++i) v[i] = b[i];
        return v;
    }
};

constexpr int kDispK = 10, kDispW = 768, kDispLayer = 7;

struct DispatchOut {   // one path's outputs
    int dev, pairs;
    DBuf<int32_t> ids, log, start, ng, dst, tok;
    DBuf<float> rw;
    DBuf<uint8_t> exq, has;
    DBuf<unsigned long long> ptr;
    DBuf<uint32_t> seq;
    Mapped bell, xm, idsm;
    DispatchOut(int d, int rows)
        : dev(d), pairs(rows * kDispK), ids(d, pairs), log(d, pairs), start(d, pairs + 2), ng(d, 1), dst(d, pairs),
          tok(d, pairs), rw(d, pairs), exq(d, (size_t) rows * (kDispW / 32) * 36), has(d, 1), ptr(d, pairs), seq(d, 1),
          bell(sizeof(m5::MoeBell)), xm((size_t) rows * kDispW * 4), idsm((size_t) pairs * 4) {}
    void reset() {   // the same fill on both paths (seq and the bell's ticket carry over)
        CK(cudaSetDevice(dev));
        for (const DBuf<int32_t>* b : {&ids, &log, &start, &ng, &dst, &tok}) CK(cudaMemset(b->p, 0xa5, b->n * 4));
        CK(cudaMemset(rw.p, 0xa5, rw.n * 4));
        CK(cudaMemset(exq.p, 0xa5, exq.n));
        CK(cudaMemset(has.p, 0xa5, 1));
        CK(cudaMemset(ptr.p, 0xa5, (size_t) pairs * 8));
        CK(cudaDeviceSynchronize());
        static_cast<m5::MoeBell*>(bell.p)->ring = 0;
        std::memset(xm.p, 0x5a, xm.bytes);
        std::memset(idsm.p, 0x5a, idsm.bytes);
    }
    template <class T>
    static std::vector<uint8_t> raw(const DBuf<T>& b, size_t n) {
        const std::vector<T> v = b.down(n);
        std::vector<uint8_t> r(v.size() * sizeof(T));
        std::memcpy(r.data(), v.data(), r.size());
        return r;
    }
    std::vector<uint8_t> all() const {   // every byte a path writes, in one vector
        std::vector<uint8_t> v;
        for (const auto& part : {raw(ids, pairs), raw(log, pairs), raw(rw, pairs), raw(exq, exq.n), raw(ptr, pairs),
                                 raw(start, pairs + 2), raw(ng, 1), raw(dst, pairs), raw(tok, pairs), raw(seq, 1),
                                 bell.bytes_now(), xm.bytes_now(), idsm.bytes_now()})
            v.insert(v.end(), part.begin(), part.end());
        return v;
    }
};

struct DispatchIn {   // one card's inputs
    DBuf<float> rlog, bias, lat;
    DBuf<unsigned long long> tab, ring;
    DispatchIn(int d, int rows) : rlog(d, (size_t) rows * kExperts), bias(d, kExperts), lat(d, (size_t) rows * kDispW),
                                  tab(d, kExperts), ring(d, kExperts) {}
};

void dispatch_ref(const DispatchIn& in, DispatchOut& o, int rows, bool ring, cudaStream_t st) {
    bk::RouterArgs ra;
    ra.n_expert = kExperts, ra.n_embd = 3072, ra.k = kDispK, ra.weight_scale = 2.5f, ra.gate = bk::RouterGate::Sigmoid;
    bk::router_select(in.rlog.p, in.bias.p, rows, ra, o.ids.p, o.rw.p, st);
    CK(cudaMemcpyAsync(o.log.p, o.ids.p, (size_t) rows * kDispK * 4, cudaMemcpyDeviceToDevice, st));
    bk::native_quantize_q8_1(in.lat.p, o.exq.p, kDispW, rows, st);
    bk::moe_plan(o.ids.p, rows, kDispK, kExperts, in.tab.p, o.ptr.p, o.start.p, o.ng.p, o.dst.p, o.tok.p, st);
    if (ring)
        m5::moe_ring(o.ids.p, rows, kDispK, in.ring.p, in.lat.p, kDispW, kDispLayer, static_cast<float*>(o.xm.p),
                     static_cast<int32_t*>(o.idsm.p), static_cast<m5::MoeBell*>(o.bell.p), o.seq.p, st);
}

void dispatch_fused(const DispatchIn& in, DispatchOut& o, int rows, bool ring, cudaStream_t st) {
    m5::tp_moe_route_plan_ring_q8(in.rlog.p, in.bias.p, 2.5f, in.lat.p, rows, kDispK, kDispW, kDispLayer, in.tab.p,
                                  in.ring.p, o.ids.p, o.rw.p, o.log.p, o.exq.p, o.ptr.p, o.start.p, o.ng.p, o.dst.p,
                                  o.tok.p, o.has.p, static_cast<float*>(o.xm.p), static_cast<int32_t*>(o.idsm.p),
                                  ring ? static_cast<m5::MoeBell*>(o.bell.p) : nullptr, o.seq.p, st);
}

// Fresh inputs: biases on a 1/64 grid shared by expert pairs and logits copied between neighbours (exact ties), a NaN
// logit from 5 rows; `cpu`: 40% of the experts off the cards.
void dispatch_inputs(Rng& g, DispatchIn& in, int rows, bool cpu) {
    std::vector<float> rlog((size_t) rows * kExperts), bias(kExperts), lat((size_t) rows * kDispW);
    for (int e = 0; e < kExperts; ++e) bias[e] = (e & 1) ? bias[e - 1] : (float) (g.below(9) - 4) / 64.f;
    for (int r = 0; r < rows; ++r)
        for (int e = 0; e < kExperts; ++e)
            rlog[(size_t) r * kExperts + e] = (e & 1) && g.below(4) == 0 ? rlog[(size_t) r * kExperts + e - 1] : g.uni(-3.f, 3.f);
    if (rows >= 5) rlog[(size_t) 3 * kExperts + 17] = kNaN;
    for (float& x : lat) x = g.uni(-2.f, 2.f) * (g.below(50) == 0 ? 40.f : 1.f);
    std::vector<unsigned long long> tab(kExperts), ring(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        const bool off = cpu && g.below(10) < 4;
        ring[e] = off ? 0ull : 0x7000000000ull + (unsigned long long) e * 4096;
        tab[e] = !off && g.below(2) ? 0x9000000000ull + (unsigned long long) e * 8192 : 0ull;
    }
    in.rlog.up(rlog); in.bias.up(bias); in.lat.up(lat); in.tab.up(tab); in.ring.up(ring);
}

void test_moe_dispatch() {
    Rng g{0xd15ba7c4ull};
    for (int dev : {0, 1})
        for (int rows : {1, 5, 9, 16})
            for (int cpu : {0, 1}) {
                const bool ring = dev == 0;
                CK(cudaSetDevice(dev));
                cudaStream_t st;
                CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                DispatchIn in(dev, rows);
                DispatchOut ref(dev, rows), fu(dev, rows);
                auto capture = [&](auto&& f) {
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ex = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    f();
                    CK(cudaStreamEndCapture(st, &gr));
                    CK(cudaGraphInstantiate(&ex, gr, 0));
                    CK(cudaGraphDestroy(gr));
                    return ex;
                };
                int diff_runs = 0, has_bad = 0, rang = 0;
                cudaGraphExec_t gx[2] = {};
                for (int run = 0; run < 4; ++run) {
                    dispatch_inputs(g, in, rows, cpu);
                    ref.reset();
                    fu.reset();
                    if (run == 0) {
                        dispatch_ref(in, ref, rows, ring, st);
                        dispatch_fused(in, fu, rows, ring, st);
                        CK(cudaStreamSynchronize(st));
                        gx[0] = capture([&] { dispatch_ref(in, ref, rows, ring, st); });
                        gx[1] = capture([&] { dispatch_fused(in, fu, rows, ring, st); });
                    } else {
                        CK(cudaGraphLaunch(gx[0], st));
                        CK(cudaGraphLaunch(gx[1], st));
                        CK(cudaStreamSynchronize(st));
                    }
                    diff_runs += ref.all() != fu.all();
                    // layer_has_cpu: any of the reference's choices off the cards
                    const auto ids = ref.ids.down();
                    const auto has = fu.has.down();
                    std::vector<unsigned long long> rt(kExperts);
                    CK(cudaMemcpy(rt.data(), in.ring.p, rt.size() * 8, cudaMemcpyDeviceToHost));
                    bool want = false;
                    for (int32_t id : ids) want = want || (id >= 0 && id < kExperts && rt[(size_t) id] == 0);
                    has_bad += has[0] != (want ? 1 : 0);
                    rang += ring && static_cast<m5::MoeBell*>(fu.bell.p)->ring != 0;
                }
                for (cudaGraphExec_t x : gx) CK(cudaGraphExecDestroy(x));
                CK(cudaStreamDestroy(st));
                expect(diff_runs == 0 && has_bad == 0 && (cpu || rang == 0),
                       "tp_moe_route_plan_ring_q8 card %d%s rows %d %s (direct + 3 graph replays): runs with any byte "
                       "different %d, layer_has_cpu wrong %d, rings %d",
                       dev, ring ? " with ring" : "", rows, cpu ? "some pairs off the cards" : "all on the cards",
                       diff_runs, has_bad, rang);
            }
}

// The 5-launch dispatch against the fused one on card 0 with the ring: a graph of kCalls each; us a call, best of 5.
void bench_moe_dispatch() {
    constexpr int kCalls = 100;
    Rng g{0xbe7cd15ull};
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::printf("bench MoE dispatch, card 0 with the ring (us a call, %d calls a graph, best of 5)\n", kCalls);
    std::printf("  rows  pairs-off   5-launch     fused   fused/5-launch\n");
    for (int rows : {1, 5, 9})
        for (int cpu : {0, 1}) {
            DispatchIn in(0, rows);
            DispatchOut o(0, rows);
            dispatch_inputs(g, in, rows, cpu);
            double us[2];
            for (int f = 0; f < 2; ++f) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int c = 0; c < kCalls; ++c) (f ? dispatch_fused : dispatch_ref)(in, o, rows, true, st);
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ex, gr, 0));
                CK(cudaGraphDestroy(gr));
                CK(cudaGraphLaunch(ex, st));
                CK(cudaStreamSynchronize(st));
                double best = 1e30;
                for (int it = 0; it < 5; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    CK(cudaGraphLaunch(ex, st));
                    CK(cudaStreamSynchronize(st));
                    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
                CK(cudaGraphExecDestroy(ex));
                us[f] = best / kCalls;
            }
            std::printf("  %4d  %9s  %9.2f  %8.2f  %14.3f\n", rows, cpu ? "some" : "none", us[0], us[1], us[1] / us[0]);
        }
    CK(cudaStreamDestroy(st));
}

// ---- tp_ar_attn_moe_stream_step + tp_latent_merge_allreduce_norm(..., skip_if_zero) against tp_ar_stream_step +
// tp_latent_combine_allreduce_norm: every wire, rows 1, 5, 9, 16, the layer's byte 0 (the latent rides the attention's
// exchange; the merge is skipped) and 1 (the attention's exchange alone, lat_out untouched; the merge does the latent),
// direct and 6 graph replays with fresh inputs. Both ranks the same bits, and the same bits as the two-call reference.

struct StepDev {   // a rank's stream-step buffers
    DBuf<float> s, u, gw, gr, l0, l1, n0, n1, o0, o1, lat;
    DBuf<uint8_t> q0;
    StepDev(int d, int rows, int W, int LT)
        : s(d, (size_t) rows * m5::kStreams * W), u(d, (size_t) rows * W), gw(d, m5::kStreams), gr(d, m5::kStreams),
          l0(d, m5::kStreams), l1(d, m5::kStreams), n0(d, W), n1(d, W), o0(d, (size_t) rows * W), o1(d, (size_t) rows * W),
          lat(d, (size_t) rows * LT), q0(d, (size_t) rows * (W / 32) * 36) {}
    std::vector<uint8_t> all() const {
        std::vector<uint8_t> v;
        for (const DBuf<float>* b : {&s, &o0, &o1, &lat}) {
            const auto x = b->down();
            const auto* c = reinterpret_cast<const uint8_t*>(x.data());
            v.insert(v.end(), c, c + x.size() * 4);
        }
        const auto q = q0.down();
        v.insert(v.end(), q.begin(), q.end());
        return v;
    }
};

void test_attn_moe_step(Ranks& rk, const char* tag, bool fallback_only = false) {
    constexpr int W = 3072, LT = 768, K = 10, kRuns = 7;
    constexpr float max_forget = 0.9f;
    Rng g{0xa77e5eedull};
    for (int wire = 0; wire < (fallback_only ? 1 : 3); ++wire) {
        m5::tp_dec_ar_wire_mode(wire, true);
        for (int rows : {1, 5, 9, 16})
            for (int hc : {0, 1}) {
                if (fallback_only && rows != 16) continue;   // fp32 x 16 rows: [update | latent] past a 16 x 3072 inbox
                const int nr = rows == 16 ? 1 : 2;
                StepDev f0(0, rows, W, LT), f1(1, rows, W, LT), r0(0, rows, W, LT), r1(1, rows, W, LT);
                StepDev* fd[2] = {&f0, &f1};
                StepDev* rd[2] = {&r0, &r1};
                LatCase c0(g, rows, K, LT);
                LatDev l0(0, c0), l1(1, c0);
                LatDev* ld[2] = {&l0, &l1};
                DBuf<uint8_t> hcb[2] = {{0, 1}, {1, 1}};
                for (int r = 0; r < 2; ++r) hcb[r].up({(uint8_t) hc});
                std::vector<float> gates[4], nrm[2];   // the same gates and norms on every copy
                for (auto& v : gates) {
                    v.resize(m5::kStreams);
                    for (float& x : v) x = g.uni(-1.f, 1.f);
                }
                for (auto& v : nrm) {
                    v.resize(W);
                    for (float& x : v) x = g.uni(0.5f, 1.5f);
                }
                for (StepDev* d : {&f0, &f1, &r0, &r1}) {
                    d->gw.up(gates[0]); d->gr.up(gates[1]); d->l0.up(gates[2]); d->l1.up(gates[3]);
                    d->n0.up(nrm[0]); d->n1.up(nrm[1]);
                }
                auto reads = [&](StepDev* d, m5::StreamRead (&r)[2]) {
                    r[0] = {d->l0.p, d->n0.p, d->o0.p, d->q0.p};
                    r[1] = {d->l1.p, d->n1.p, d->o1.p, nullptr};
                };
                auto attn = [&](int r, cudaStream_t st) {
                    m5::StreamRead rr[2];
                    reads(fd[r], rr);
                    m5::tp_ar_attn_moe_stream_step(fd[r]->s.p, fd[r]->u.p, fd[r]->gw.p, fd[r]->gr.p, max_forget, rr, nr, kEps,
                                                   rows, W, ld[r]->e.p, ld[r]->w.p, ld[r]->ids.p, ld[r]->mask.p, K, LT,
                                                   ld[r]->norm.p, fd[r]->lat.p, hcb[r].p, rk.sync[r], st);
                };
                auto merge = [&](int r, cudaStream_t st) {
                    m5::tp_latent_merge_allreduce_norm(ld[r]->e.p, ld[r]->w.p, ld[r]->ids.p, ld[r]->mask.p, rows, K, LT,
                                                       ld[r]->norm.p, kEps, fd[r]->lat.p, nullptr, nullptr, nullptr, nullptr,
                                                       rk.sync[r], st, nullptr, 0, hcb[r].p);
                };
                auto fused = [&](int r, cudaStream_t st) { attn(r, st); merge(r, st); };
                auto refop = [&](int r, cudaStream_t st) {
                    m5::StreamRead rr[2];
                    reads(rd[r], rr);
                    m5::tp_ar_stream_step(rd[r]->s.p, rd[r]->u.p, nullptr, rd[r]->gw.p, rd[r]->gr.p, max_forget, rr, nr, kEps,
                                          rows, W, rk.sync[r], st);
                    m5::tp_latent_combine_allreduce_norm(ld[r]->e.p, ld[r]->w.p, ld[r]->ids.p, ld[r]->mask.p, rows, K, LT,
                                                         ld[r]->norm.p, kEps, rd[r]->lat.p, rk.sync[r], st);
                };
                Graphs gf(rk, fused), gref(rk, refop);
                bool ranks = true, same = true, untouched = true, nan = false;
                double md = 0;
                for (int run = 0; run < kRuns; ++run) {
                    LatCase c = run == 0 ? c0 : LatCase(g, rows, K, LT);
                    std::vector<float> s0((size_t) rows * m5::kStreams * W), sentinel((size_t) rows * LT, kNaN);
                    for (float& x : s0) x = g.uni(-1.f, 1.f);
                    for (int r = 0; r < 2; ++r) {
                        std::vector<float> u((size_t) rows * W);
                        for (float& x : u) x = g.uni(-1.f, 1.f);
                        ld[r]->up(c, r);
                        for (StepDev* d : {fd[r], rd[r]}) {
                            d->s.up(s0);
                            d->u.up(u);
                            d->lat.up(sentinel);
                        }
                    }
                    if (run == 0) {
                        rk.run(attn);   // the attention's exchange alone: lat_out written iff the byte is 0
                        const auto a0 = f0.lat.down();
                        untouched = hc ? std::memcmp(a0.data(), sentinel.data(), a0.size() * 4) == 0 : !has_nan(a0);
                        rk.run(merge);
                        rk.run(refop);
                    } else {
                        gf.replay();
                        gref.replay();
                    }
                    const auto a0 = f0.all();
                    ranks = ranks && a0 == f1.all() && r0.all() == r1.all();
                    same = same && a0 == r0.all();
                    const auto lo = f0.lat.down();
                    nan = nan || has_nan(lo) || has_nan(f0.s.down());
                    md = std::max(md, max_diff(lo, c.ref));
                }
                const bool ok = ranks && same && untouched && !nan && md < 1e-5 && rk.healthy();
                expect(ok, "tp_ar_attn_moe_stream_step %s%s wire=%s rows=%d layer_has_cpu=%d (direct + %d graph replays): "
                       "ranks bit-same %d, same bits as tp_ar_stream_step + tp_latent_combine %d, lat_out %s %d, max "
                       "lat diff vs FP64 %.2e",
                       rk.name(), tag, kWireNames[wire], rows, hc, kRuns - 1, ranks, same,
                       hc ? "untouched by the step" : "written by the step", untouched, md);
            }
    }
    m5::tp_dec_ar_wire_mode(-1, true);
}

// The MoE layer's two decode all-reduces (stream step, then the latent) against the piggybacked one plus the skipped
// merge: a graph of kCalls of each a rank, the link's default wire, the layer's byte 0; us a call, best of 5.
void bench_attn_moe(Ranks& rk) {
    constexpr int W = 3072, LT = 768, K = 10, kCalls = 100;
    Rng g{0xbe7c5a11ull};
    std::printf("bench decode attn + latent all-reduce %s (us a call pair, %d a graph, best of 5)\n", rk.name(), kCalls);
    std::printf("  rows   2 exchanges   piggybacked + skip   ratio\n");
    for (int rows : {1, 5, 9, 16}) {
        StepDev d0(0, rows, W, LT), d1(1, rows, W, LT);
        StepDev* d[2] = {&d0, &d1};
        LatCase c(g, rows, K, LT);
        LatDev l0(0, c), l1(1, c);
        LatDev* ld[2] = {&l0, &l1};
        DBuf<uint8_t> hcb[2] = {{0, 1}, {1, 1}};
        for (int r = 0; r < 2; ++r) {
            ld[r]->up(c, r);
            d[r]->gw.up({0.1f, 0.2f, 0.3f});
            d[r]->n0.up(std::vector<float>(W, 1.f));
        }
        double us[2];
        for (int f = 0; f < 2; ++f) {
            Graphs gr(rk, [&](int r, cudaStream_t st) {
                const m5::StreamRead rd[1] = {{d[r]->gw.p, d[r]->n0.p, d[r]->o0.p, d[r]->q0.p}};
                for (int i = 0; i < kCalls; ++i) {
                    if (f == 0) {
                        m5::tp_ar_stream_step(d[r]->s.p, d[r]->u.p, nullptr, d[r]->gw.p, d[r]->gw.p, 0.9f, rd, 1, kEps, rows, W,
                                              rk.sync[r], st);
                        m5::tp_latent_combine_allreduce_norm(ld[r]->e.p, ld[r]->w.p, ld[r]->ids.p, ld[r]->mask.p, rows, K, LT,
                                                             ld[r]->norm.p, kEps, d[r]->lat.p, rk.sync[r], st);
                    } else {
                        m5::tp_ar_attn_moe_stream_step(d[r]->s.p, d[r]->u.p, d[r]->gw.p, d[r]->gw.p, 0.9f, rd, 1, kEps, rows, W,
                                                       ld[r]->e.p, ld[r]->w.p, ld[r]->ids.p, ld[r]->mask.p, K, LT,
                                                       ld[r]->norm.p, d[r]->lat.p, hcb[r].p, rk.sync[r], st);
                        m5::tp_latent_merge_allreduce_norm(ld[r]->e.p, ld[r]->w.p, ld[r]->ids.p, ld[r]->mask.p, rows, K, LT,
                                                           ld[r]->norm.p, kEps, d[r]->lat.p, nullptr, nullptr, nullptr,
                                                           nullptr, rk.sync[r], st, nullptr, 0, hcb[r].p);
                    }
                }
            });
            gr.replay();
            double best = 1e30;
            for (int it = 0; it < 5; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                gr.replay();
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            us[f] = best / kCalls;
        }
        std::printf("  %4d  %12.2f  %19.2f  %6.3f\n", rows, us[0], us[1], us[1] / us[0]);
    }
    expect(rk.healthy(), "bench attn + latent all-reduce %s: the pair stayed healthy", rk.name());
}

// ---- the vocab-sharded LM head (tp_head_push / tp_head_finish, tp_push_logits_f32) in contiguous and striped 128-row
// layouts. A [T][V] head of distinct logits with planted cross-rank ties (the lower id wins: rank 1's below rank 0's and
// the reverse); each rank's local rows from its layout. keep 0: the global rows bit for bit and their argmax; keep 1:
// the argmax; keep 64: rank 0's ids exact, rank 1's -inf but each of its 8 slices' top 64. Both links, T 1, 5, 9,
// direct and 6 graph replays with fresh logits. Then the lazy re-gather (session_tp2.cpp ensure_full_logits_tp2): rank
// 1's push of full rows, rank 0's wait and its stripes' 2D copies.

struct HeadCase {
    int T = 0, V = 0, r0 = 0;
    bool striped = false;
    std::vector<float> G;            // [T][V]
    std::vector<float> loc[2];       // [T][r] each rank's rows
    std::vector<int32_t> arg;        // [T]
    int64_t id_of(int rank, int64_t l) const {
        return striped ? bk::tp_head_stripe_id(rank, l) : (int64_t) rank * r0 + l;
    }
    void fill(Rng& g) {
        G.resize((size_t) T * V);
        for (float& x : G) x = g.uni(-8.f, 8.f);
        arg.assign(T, 0);
        for (int t = 0; t < T; ++t) {
            float* row = G.data() + (size_t) t * V;
            // ties across the ranks (striped: a rank 1's, b_lo / b_hi rank 0's ids around it; contiguous: x < r0 <= y)
            const int blk = g.below(V / 256 - 1), a = blk * 256 + 128 + g.below(128);
            const int b_lo = blk * 256 + g.below(128), b_hi = (blk + 1) * 256 + g.below(128);
            const int x = g.below(r0), y = r0 + g.below(r0);
            if (t % 3 == 0) row[a] = row[b_hi] = 9.5f;
            else if (t % 3 == 1) row[b_lo] = row[a] = 9.5f;
            else row[x] = row[y] = 9.5f;
            for (int v = 0; v < V; ++v)
                if (row[v] > row[arg[t]]) arg[t] = v;
        }
        for (int r = 0; r < 2; ++r) {
            loc[r].resize((size_t) T * r0);
            for (int t = 0; t < T; ++t)
                for (int l = 0; l < r0; ++l) loc[r][(size_t) t * r0 + l] = G[(size_t) t * V + id_of(r, l)];
        }
    }
};

void test_head(Ranks& rk, bool striped) {
    const int V = 32768, r0 = V / 2, kSub = bk::TpSync::kHeadSub;
    const bool p2p = rk.link == bk::TpLink::P2P;
    const char* lay = striped ? "striped" : "contiguous";
    float* host_rows = nullptr;   // the host link's mapped [kHeadMaxT][r1]
    float* hr_dev[2] = {};
    if (!p2p) {
        CK(cudaHostAlloc((void**) &host_rows, (size_t) bk::TpSync::kHeadMaxT * r0 * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaHostGetDevicePointer((void**) &hr_dev[r], host_rows, 0));
        }
    }
    for (const int T : {1, 5, 9})
        for (const int keep : {0, 1, 64}) {
            Rng g{(uint64_t) (7000 + T * 131 + keep + (striped ? 17 : 0) + (p2p ? 0 : 3))};
            HeadCase c;
            c.T = T, c.V = V, c.r0 = r0, c.striped = striped;
            DBuf<float> logits(0, (size_t) T * V), r0_rows(0, (size_t) T * r0), y1(1, (size_t) T * r0);
            DBuf<int32_t> pick(0, 16), keep_d[2] = {{0, 1}, {1, 1}};
            for (auto& k : keep_d) k.up({keep});
            auto fresh = [&] {
                c.fill(g);
                std::vector<float> l0((size_t) T * V, -1.f);   // a stale row: what the head must overwrite
                if (!striped)
                    for (int t = 0; t < T; ++t) std::copy_n(c.loc[0].data() + (size_t) t * r0, r0, l0.data() + (size_t) t * V);
                logits.up(l0);
                r0_rows.up(c.loc[0]);
                y1.up(c.loc[1]);
            };
            auto op = [&](int r, cudaStream_t s) {
                if (r == 0)
                    bk::tp_head_finish(logits.p, pick.p, p2p ? nullptr : hr_dev[0], keep_d[0].p, T, r0, V, rk.sync[0], s,
                                       striped, striped ? r0_rows.p : nullptr);
                else
                    bk::tp_head_push(y1.p, p2p ? (striped ? logits.p : logits.p + r0) : hr_dev[1], keep_d[1].p, T, r0, r0,
                                     p2p ? V : r0, rk.sync[1], s, striped);
            };
            auto verify = [&](const char* mode) {
                const std::vector<int32_t> pk = pick.down(T);
                const std::vector<float> got = logits.down();
                size_t bad = 0, bad_pick = 0;
                if (keep <= 1)
                    for (int t = 0; t < T; ++t) bad_pick += pk[t] != c.arg[t];
                if (keep == 0) bad = std::memcmp(got.data(), c.G.data(), got.size() * 4) == 0 ? 0 : 1;
                if (keep == 64)
                    for (int t = 0; t < T; ++t) {
                        std::vector<float> want(c.G.begin() + (size_t) t * V, c.G.begin() + (size_t) (t + 1) * V);
                        for (int s = 0; s < kSub; ++s) {   // rank 1's slice s: local float4 range of tp_head_push
                            const int lo = (int) ((int64_t) s * (r0 / 4) / kSub) * 4, hi = (int) ((int64_t) (s + 1) * (r0 / 4) / kSub) * 4;
                            std::vector<std::pair<float, int64_t>> v;
                            for (int l = lo; l < hi; ++l) v.push_back({c.loc[1][(size_t) t * r0 + l], c.id_of(1, l)});
                            std::sort(v.begin(), v.end(), [](auto a, auto b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                            for (size_t i = keep; i < v.size(); ++i) want[(size_t) v[i].second] = -INFINITY;
                        }
                        bad += std::memcmp(got.data() + (size_t) t * V, want.data(), (size_t) V * 4) != 0;
                    }
                expect(bad == 0 && bad_pick == 0, "tp_head %s %s T %d keep %d %s: %zu rows differ, %zu picks differ", rk.name(),
                       lay, T, keep, mode, bad, bad_pick);
            };
            fresh();
            rk.run(op);
            verify("direct");
            Graphs gr(rk, op);
            for (int it = 0; it < 6; ++it) {
                fresh();
                gr.replay();
                char mode[32];
                std::snprintf(mode, sizeof mode, "graph replay %d", it);
                verify(mode);
            }
            if (keep == 1) {   // the lazy re-gather of the greedy window's rows, as ensure_full_logits_tp2 does it
                const size_t sb = 128 * 4;
                rk.run([&](int r, cudaStream_t s) {
                    if (r == 1) {
                        bk::tp_push_logits_f32(y1.p, p2p ? (striped ? logits.p : logits.p + r0) : hr_dev[1], T, r0,
                                               p2p ? V : r0, rk.sync[1], s, striped && p2p);
                        return;
                    }
                    bk::tp_wait_logits(rk.sync[0], s);
                    if (!p2p && striped)
                        CK(cudaMemcpy2DAsync(logits.p + 128, 2 * sb, hr_dev[0], sb, sb, (size_t) T * r0 / 128, cudaMemcpyDeviceToDevice, s));
                    else if (!p2p)
                        CK(cudaMemcpy2DAsync(logits.p + r0, (size_t) V * 4, hr_dev[0], (size_t) r0 * 4, (size_t) r0 * 4, T,
                                             cudaMemcpyDeviceToDevice, s));
                    if (striped)
                        CK(cudaMemcpy2DAsync(logits.p, 2 * sb, r0_rows.p, sb, sb, (size_t) T * r0 / 128, cudaMemcpyDeviceToDevice, s));
                });
                const std::vector<float> got = logits.down();
                expect(std::memcmp(got.data(), c.G.data(), got.size() * 4) == 0 && rk.healthy(),
                       "tp_push_logits_f32 + tp_wait_logits %s %s T %d: the re-gathered rows bit for bit", rk.name(), lay, T);
            }
        }
    expect(rk.healthy(), "tp_head %s %s: link healthy", rk.name(), lay);
    if (host_rows) cudaFreeHost(host_rows);
}

// ---- draft-in-verify's kernels: tp_mtp_sdsa_moe_ar over rows (each row the 1-row call's bits), tp_broadcast_i32 of n
// values, tp_accept_row, and the striped gather of draft head rows.

void test_mtp_rows(Ranks& rk) {
    const int we = 3072, wl = 768, k = 10;
    for (const int rows : {5, 16}) {
        Rng g{(uint64_t) (950 + rows)};
        LatCase c(g, rows, k, wl);
        LatDev d0(rk.dev[0], c), d1(rk.dev[1], c);
        LatDev* d[2] = {&d0, &d1};
        DBuf<float> x[2], sp[2], res[2], res1[2], lat1[2];
        std::vector<float> hx((size_t) rows * we), hs[2];
        for (int r = 0; r < 2; ++r) {
            for (auto* b : {&x[r], &sp[r], &res[r], &res1[r]}) b->alloc(rk.dev[r], (size_t) rows * we);
            lat1[r].alloc(rk.dev[r], (size_t) rows * wl);
        }
        auto fresh = [&] {
            c = LatCase(g, rows, k, wl);
            for (float& v : hx) v = g.uni(-2.f, 2.f);
            for (int r = 0; r < 2; ++r) {
                hs[r].resize(hx.size());
                for (float& v : hs[r]) v = g.uni(-2.f, 2.f);
                x[r].up(hx), sp[r].up(hs[r]), d[r]->up(c, r);
            }
        };
        auto op = [&](int r, cudaStream_t s) {
            m5::tp_mtp_sdsa_moe_ar(x[r].p, sp[r].p, res[r].p, d[r]->e.p, d[r]->w.p, d[r]->ids.p, d[r]->mask.p, k, we, wl,
                                   d[r]->norm.p, kEps, d[r]->out.p, rk.sync[r], s, rows);
        };
        auto one = [&](int r, cudaStream_t s) {   // the same rows one call each
            for (int i = 0; i < rows; ++i)
                m5::tp_mtp_sdsa_moe_ar(x[r].p + (size_t) i * we, sp[r].p + (size_t) i * we, res1[r].p + (size_t) i * we,
                                       d[r]->e.p + (size_t) i * k * wl, d[r]->w.p + i * k, d[r]->ids.p + i * k,
                                       d[r]->mask.p, k, we, wl, d[r]->norm.p, kEps, lat1[r].p + (size_t) i * wl, rk.sync[r], s);
        };
        auto verify = [&](const char* mode) {
            rk.run(one);
            const bool same = same_bits(res[0].down(), res[1].down()) && same_bits(d0.out.down(), d1.out.down());
            const bool as_one = same_bits(res[0].down(), res1[0].down()) && same_bits(d0.out.down(), lat1[0].down());
            expect(same && as_one && !has_nan(res[0].down()), "tp_mtp_sdsa_moe_ar %s rows %d %s: ranks bit-identical %d, "
                   "each row the 1-row call's bits %d", rk.name(), rows, mode, (int) same, (int) as_one);
            char what[96];
            std::snprintf(what, sizeof what, "tp_mtp_sdsa_moe_ar %s rows %d lat %s", rk.name(), rows, mode);
            check_lat(what, c, d);
        };
        fresh();
        rk.run(op);
        verify("direct");
        Graphs gr(rk, op);
        for (int it = 0; it < 6; ++it) {
            fresh();
            gr.replay();
            char mode[32];
            std::snprintf(mode, sizeof mode, "graph replay %d", it);
            verify(mode);
        }
    }
    expect(rk.healthy(), "tp_mtp_sdsa_moe_ar %s rows: link healthy", rk.name());
}

void test_div_misc(Ranks& rk, bool p2p, bool once) {
    DBuf<int32_t> d[2] = {{0, 16}, {1, 16}};
    for (const int n : {1, 5, 16}) {
        std::vector<int32_t> v(16, -999), want(16, -999);
        for (int i = 0; i < n; ++i) v[i] = want[i] = 262143 - 7 * i * i;
        d[0].up(v), d[1].up(std::vector<int32_t>(16, -999));
        rk.run([&](int r, cudaStream_t st) { m5::tp_broadcast_i32(d[r].p, rk.sync[r], st, n); });
        expect(d[1].down() == want && d[0].down() == want && rk.healthy(), "tp_broadcast_i32 %s n=%d", rk.name(), n);
    }
    if (!once) return;   // the one-card and gather checks once
    {
        const int W = 3072;
        DBuf<int32_t> pick(0, 16), tok(0, 32), a(0, 1);
        DBuf<float> h(0, (size_t) 16 * W), out(0, W);
        std::vector<float> hh((size_t) 16 * W);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = (float) i * 0.5f;
        h.up(hh);
        for (const int rows : {1, 4, 16})
            for (int m = 0; m <= rows; ++m) {   // picks match the next tokens up to row m (m == rows: all of them)
                std::vector<int32_t> pk(16), tk(32);
                for (int i = 0; i < 32; ++i) tk[i] = 1000 + i;
                for (int i = 0; i < 16; ++i) pk[i] = i < m ? tk[i + 1] : 5;
                pick.up(pk), tok.up(tk);
                CK(cudaSetDevice(0));
                m5::tp_accept_row(pick.p, tok.p, rows, h.p, W, out.p, a.p, nullptr);
                CK(cudaDeviceSynchronize());
                const int want = std::min(m, rows - 1);
                const std::vector<float> o = out.down();
                expect(a.down()[0] == want && std::equal(o.begin(), o.end(), hh.begin() + (size_t) want * W),
                       "tp_accept_row rows %d matched %d: row %d", rows, m, a.down()[0]);
            }
    }
    if (!p2p) return;
    const int64_t r0 = 4096, rb = 3168, V = 2 * r0;   // striped halves: global row id at rank tp_head_stripe_rank(id)
    DBuf<uint8_t> hv[2] = {{0, (size_t) r0 * rb}, {1, (size_t) r0 * rb}};
    for (int r = 0; r < 2; ++r) {
        std::vector<uint8_t> half((size_t) r0 * rb);
        for (int64_t l = 0; l < r0; ++l)
            for (int64_t b = 0; b < rb; ++b) half[(size_t) (l * rb + b)] = pat(bk::tp_head_stripe_id(r, l), b);
        hv[r].up(half);
    }
    Rng g{77};
    std::vector<int32_t> ids(64);
    const int edge[6] = {0, 127, 128, 255, 256, (int) V - 1};   // the stripes' bounds
    for (int i = 0; i < 64; ++i) ids[i] = i < 6 ? edge[i] : g.below((int) V);
    for (int dev = 0; dev < 2; ++dev) {
        DBuf<int32_t> d_ids(dev, ids.size());
        DBuf<uint8_t> dst(dev, ids.size() * rb);
        d_ids.up(ids);
        CK(cudaSetDevice(dev));
        m5::gather_rows_tp2(hv[0].p, hv[1].p, r0, rb, d_ids.p, (int64_t) ids.size(), dst.p, nullptr, true);
        CK(cudaDeviceSynchronize());
        const std::vector<uint8_t> got = dst.down();
        size_t bad = 0;
        for (size_t i = 0; i < ids.size(); ++i)
            for (int64_t b = 0; b < rb; ++b) bad += got[i * rb + b] != pat(ids[i], b);
        expect(bad == 0, "gather_rows_tp2 striped on GPU %d: %zu bytes differ", dev, bad);
    }
}
