// src/models/mistral5/kernels/tp_ops_test_d3.inc - tp_ops_test.cpp's checks of the D3 decode fusions: the up
// projection with its clamped ReLU^2 q8_1 epilogue (native_mxfp8_mmvq_relu2_q8_1), and the producer-fused all-reduce
// (native_mxfp8_mmvq_tp_push / bf16_gemv_fp32_mmvf_add_tp_push + tp_ar_stream_step_consume) against the separate GEMV
// and tp_ar_stream_step on the BF16 wire: the same bytes everywhere (streams, reads, q8_1 codes), both ranks the same,
// direct and 6 graph replays with fresh inputs (past the 4-slot ring's wrap). With BASALT_BENCH_AR=1 (or --bench-ar), a
// graph of kD3Calls of each, old and fused. Included by tp_ops_test.cpp inside its anonymous namespace, after
// tp_ops_test_wire.inc (tp_dec_ar_wire_mode).

// MXFP8 rows: 4 UE8M0 scales (2^-9 .. 2^-6) then 128 E4M3 codes (no NaN) a 128 values.
std::vector<uint8_t> mx_rows(Rng& g, int rows, int n_in) {
    std::vector<uint8_t> w((size_t) rows * (n_in / 128) * 132);
    for (size_t b = 0; b < w.size(); b += 132) {
        for (int i = 0; i < 4; ++i) w[b + i] = (uint8_t) (118 + g.below(4));
        for (int i = 4; i < 132; ++i) {
            uint8_t c = (uint8_t) g.below(256);
            if ((c & 0x7f) == 0x7f) c ^= 1;
            w[b + i] = c;
        }
    }
    return w;
}

// q8_1 activations of `cols` random rows of n_in, quantized on the card into dq.
void q8_rows(Rng& g, int dev, int n_in, int cols, DBuf<uint8_t>& dq, cudaStream_t st) {
    std::vector<float> x((size_t) cols * n_in);
    for (float& v : x) v = g.uni(-1.f, 1.f);
    DBuf<float> dx(dev, x.size());
    dx.up(x);
    CK(cudaSetDevice(dev));
    bk::native_quantize_q8_1(dx.p, dq.p, n_in, cols, st);
    CK(cudaStreamSynchronize(st));
}

void test_mx_relu2_fused(cudaStream_t st) {
    Rng g{0xd3e1u};
    constexpr float cap = 30.f;
    for (int n_in : {3072, 1024})
        for (int n_out : {2048, 6144}) {
            if (n_in == 1024 && n_out == 6144) continue;
            DBuf<uint8_t> dw(0, (size_t) n_out * (n_in / 128) * 132);
            dw.up(mx_rows(g, n_out, n_in));
            for (int nc : {1, 2, 4, 8, 9, 16}) {
                const size_t qb = (size_t) nc * n_out / 32 * 36;
                DBuf<uint8_t> dx(0, (size_t) nc * n_in / 32 * 36), q0(0, qb), q1(0, qb);
                DBuf<float> dy(0, (size_t) nc * n_out);
                q8_rows(g, 0, n_in, nc, dx, st);
                bk::native_mxfp8_mmvq(dw.p, dx.p, dy.p, n_in, n_out, nc, st);
                m5::relu2_q8_1(dy.p, nullptr, q0.p, (int64_t) nc * n_out, cap, st);
                bk::native_mxfp8_mmvq_relu2_q8_1(dw.p, dx.p, q1.p, n_in, n_out, nc, cap, st);
                CK(cudaStreamSynchronize(st));
                const auto a = q0.down(), b = q1.down();
                const auto y = dy.down();
                int diff = 0, pos = 0, clamp = 0;
                for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
                for (float v : y) pos += v > 0.f, clamp += v > cap;
                expect(diff == 0 && pos > 0 && clamp > 0,
                       "mxfp8_mmvq_relu2_q8_1 n_in=%d n_out=%d ncols=%d cap=%.0f: %d of %zu bytes differ from mmvq + "
                       "relu2_q8_1 (%d outputs > 0, %d > cap)", n_in, n_out, nc, cap, diff, a.size(), pos, clamp);
            }
        }
}

// The decode step's operands for one rank: streams, gates, two reads (with q8_1 codes), and a copy for the D3 run.
struct D3Step {
    static constexpr int W = 3072;
    int rows;
    DBuf<float> s_ref, s_d3, gate, n0, n1, o0r, o1r, o0d, o1d;
    DBuf<uint8_t> q0r, q1r, q0d, q1d;
    D3Step(int dev, int rows_, const std::vector<float>& g, const std::vector<float>& nm0, const std::vector<float>& nm1)
        : rows(rows_), s_ref(dev, (size_t) rows_ * m5::kStreams * W), s_d3(dev, (size_t) rows_ * m5::kStreams * W),
          gate(dev, g.size()), n0(dev, W), n1(dev, W), o0r(dev, (size_t) rows_ * W), o1r(dev, (size_t) rows_ * W),
          o0d(dev, (size_t) rows_ * W), o1d(dev, (size_t) rows_ * W), q0r(dev, (size_t) rows_ * W / 32 * 36),
          q1r(dev, (size_t) rows_ * W / 32 * 36), q0d(dev, (size_t) rows_ * W / 32 * 36), q1d(dev, (size_t) rows_ * W / 32 * 36) {
        gate.up(g); n0.up(nm0); n1.up(nm1);
    }
    void reads(bool d3, m5::StreamRead (&rd)[2]) const {
        const float* l = gate.p + 2 * m5::kStreams;
        rd[0] = {l, n0.p, d3 ? o0d.p : o0r.p, d3 ? q0d.p : q0r.p};
        rd[1] = {l + m5::kStreams, n1.p, d3 ? o1d.p : o1r.p, d3 ? q1d.p : q1r.p};
    }
    void step(bool d3, const float* upd, const float* upd2, const uint16_t* u16, const bk::TpSync& sync, cudaStream_t st) {
        m5::StreamRead rd[2];
        reads(d3, rd);
        const float *wr = gate.p, *ret = gate.p + m5::kStreams;
        if (d3) m5::tp_ar_stream_step_consume(s_d3.p, u16, wr, ret, 0.9f, rd, 2, 1e-5f, rows, W, sync, st);
        else m5::tp_ar_stream_step(s_ref.p, upd, upd2, wr, ret, 0.9f, rd, 2, 1e-5f, rows, W, sync, st);
    }
    // the same bytes in the reference's and the D3 run's streams, reads and codes
    bool same() const {
        return s_ref.down() == s_d3.down() && o0r.down() == o0d.down() && o1r.down() == o1d.down() &&
               q0r.down() == q0d.down() && q1r.down() == q1d.down();
    }
    std::vector<float> state() const { return s_d3.down(); }
};

std::vector<float> rnd(Rng& g, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) x = g.uni(lo, hi);
    return v;
}

// `mmvf`: the MoE FFN's all-reduce (lat_up n_in 384 of a 768-wide latent + the shared expert's update), else an
// MXFP8 output projection (n_in 2048) feeding it alone.
void test_d3_ar(Ranks& rk, bool mmvf) {
    constexpr int W = D3Step::W, kRuns = 7, LT = 768, KH = LT / 2, KM = 2048;
    Rng g{mmvf ? 0xd3f0u : 0xd3a0u};
    m5::tp_dec_ar_wire_mode(1, true);   // bf16
    const auto gates = rnd(g, 4 * m5::kStreams, -1.f, 1.f), nm0 = rnd(g, W, 0.5f, 1.5f), nm1 = rnd(g, W, 0.5f, 1.5f);
    // the weights: MXFP8 [W][KM] or BF16 [W][KH] a rank (row 5 zero: its sum is add_in's subnormal alone)
    DBuf<uint8_t> wm[2] = {{0, (size_t) W * (KM / 128) * 132}, {1, (size_t) W * (KM / 128) * 132}};
    DBuf<uint16_t> wb[2] = {{0, (size_t) W * KH}, {1, (size_t) W * KH}};
    for (int r = 0; r < 2; ++r) {
        if (mmvf) {
            std::vector<uint16_t> h((size_t) W * KH);
            for (auto& v : h) v = bf16_rne(g.uni(-0.1f, 0.1f));
            std::fill(h.begin() + 5 * KH, h.begin() + 6 * KH, (uint16_t) 0);
            wb[r].up(h);
        } else {
            wm[r].up(mx_rows(g, W, KM));
        }
    }
    for (int rows : {1, 3, 5, 8, 9}) {
        const size_t nu = (size_t) rows * W;
        D3Step* sp[2] = {new D3Step(0, rows, gates, nm0, nm1), new D3Step(1, rows, gates, nm0, nm1)};
        DBuf<uint8_t> xq[2] = {{0, (size_t) rows * KM / 32 * 36}, {1, (size_t) rows * KM / 32 * 36}};
        DBuf<float> xl[2] = {{0, (size_t) rows * LT}, {1, (size_t) rows * LT}}, add[2] = {{0, nu}, {1, nu}},
                    y[2] = {{0, nu}, {1, nu}};
        DBuf<uint16_t> y16[2] = {{0, nu}, {1, nu}};
        auto ref = [&](int r, cudaStream_t st) {
            if (mmvf) bk::bf16_gemv_fp32_mmvf_multi(xl[r].p + r * KH, LT, wb[r].p, y[r].p, W, KH, W, rows, st);
            else bk::native_mxfp8_mmvq(wm[r].p, xq[r].p, y[r].p, KM, W, rows, st);
            sp[r]->step(false, mmvf ? add[r].p : y[r].p, mmvf ? y[r].p : nullptr, nullptr, rk.sync[r], st);
        };
        bool launched[2] = {true, true};
        auto d3 = [&](int r, cudaStream_t st) {
            launched[r] = mmvf ? bk::bf16_gemv_fp32_mmvf_add_tp_push(xl[r].p + r * KH, LT, wb[r].p, add[r].p, y16[r].p,
                                                                     KH, W, rows, rk.sync[r], st)
                               : bk::native_mxfp8_mmvq_tp_push(wm[r].p, xq[r].p, y16[r].p, KM, W, rows, rk.sync[r], st);
            sp[r]->step(true, nullptr, nullptr, y16[r].p, rk.sync[r], st);
        };
        Graphs gref(rk, ref), gd3(rk, d3);
        bool same = true, ranks = true, moved = true, nan = false;
        for (int run = 0; run < kRuns; ++run) {
            const auto s0 = rnd(g, (size_t) rows * m5::kStreams * W, -1.f, 1.f);
            for (int r = 0; r < 2; ++r) {
                sp[r]->s_ref.up(s0), sp[r]->s_d3.up(s0);
                if (mmvf) {
                    auto a = rnd(g, nu, -1.f, 1.f);
                    a[5] = 1e-39f;   // a subnormal partial (row 5's GEMV sum is 0): no flush to zero
                    add[r].up(a);
                    xl[r].up(rnd(g, (size_t) rows * LT, -1.f, 1.f));
                } else {
                    q8_rows(g, rk.dev[r], KM, rows, xq[r], rk.st[r]);
                }
            }
            if (run == 0) rk.run(ref), rk.run(d3);
            else gref.replay(), gd3.replay();
            const auto st0 = sp[0]->state();
            same = same && sp[0]->same() && sp[1]->same();
            ranks = ranks && st0 == sp[1]->state() && sp[0]->o0d.down() == sp[1]->o0d.down() &&
                    sp[0]->q1d.down() == sp[1]->q1d.down() && sp[0]->o1d.down() == sp[1]->o1d.down();
            moved = moved && st0 != s0;
            nan = nan || has_nan(st0);
            if (mmvf) {   // the subnormal crossed: y16's element 5 holds it (row 5 of token 0)
                const auto h = y16[0].down(1 * 8);
                moved = moved && h[5] != 0;
            }
        }
        expect(same && ranks && moved && !nan && launched[0] && launched[1] && rk.healthy(),
               "D3 %s push + tp_ar_stream_step_consume %s rows=%d (direct + %d graph replays): same bytes as %s + "
               "tp_ar_stream_step(bf16) %d, ranks bit_same %d, streams moved %d, nan %d",
               mmvf ? "bf16_gemv_fp32_mmvf_add_tp" : "native_mxfp8_mmvq_tp", rk.name(), rows, kRuns - 1,
               mmvf ? "mmvf_multi" : "mmvq", same, ranks, moved, nan);
        delete sp[0];
        delete sp[1];
    }
    m5::tp_dec_ar_wire_mode(-1, true);
}

// The fallbacks: a host-link pair or a fp32 pin turns D3 off; nothing launches.
void test_d3_gates(Ranks& rk) {
    m5::StreamRead rd[1] = {{nullptr, nullptr, reinterpret_cast<float*>(16), nullptr}};
    m5::tp_dec_ar_wire_mode(0, true);
    const bool fp32 = m5::tp_ar_d3_ok(4, 3072, rd, 1, rk.sync[0]);
    m5::tp_dec_ar_wire_mode(1, true);
    const bool bf16 = m5::tp_ar_d3_ok(4, 3072, rd, 1, rk.sync[0]), wide = m5::tp_ar_d3_ok(17, 3072, rd, 1, rk.sync[0]);
    m5::tp_dec_ar_wire_mode(-1, true);
    const bool want = rk.link == bk::TpLink::P2P && m5::tp_ar_d3_push_on();
    expect(!fp32 && bf16 == want && !wide, "tp_ar_d3_ok %s: fp32 pin %d, bf16 %d (want %d), 17 rows %d", rk.name(), fp32,
           bf16, want, wide);
}

constexpr int kD3Calls = 100;

// us a call of a graph of kD3Calls, best of 5 (cudaEvent on card 0's stream).
double d3_time(Ranks* rk, cudaStream_t st0, const std::function<void(int, cudaStream_t)>& f) {
    cudaEvent_t e0, e1;
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double best = 1e30;
    auto body = [&](int r, cudaStream_t st) {
        for (int c = 0; c < kD3Calls; ++c) f(r, st);
    };
    if (rk) {
        Graphs gr(*rk, body);
        gr.replay();
        for (int it = 0; it < 5; ++it) {
            rk->pair([&](int i) {
                if (i == 0) CK(cudaEventRecord(e0, rk->st[0]));
                CK(cudaGraphLaunch(gr.ex[i], rk->st[i]));
                if (i == 0) CK(cudaEventRecord(e1, rk->st[0]));
                (void) cudaStreamQuery(rk->st[i]);
            });
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, (double) ms * 1000.0 / kD3Calls);
        }
    } else {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        CK(cudaStreamBeginCapture(st0, cudaStreamCaptureModeThreadLocal));
        body(0, st0);
        CK(cudaStreamEndCapture(st0, &g));
        CK(cudaGraphInstantiate(&ex, g, 0));
        CK(cudaGraphLaunch(ex, st0));
        for (int it = 0; it < 5; ++it) {
            CK(cudaEventRecord(e0, st0));
            CK(cudaGraphLaunch(ex, st0));
            CK(cudaEventRecord(e1, st0));
            CK(cudaStreamSynchronize(st0));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, (double) ms * 1000.0 / kD3Calls);
        }
        CK(cudaGraphExecDestroy(ex));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return best;
}

void bench_d3(Ranks* rk, cudaStream_t st0) {
    Rng g{0xbd3u};
    if (!rk) {
        std::printf("bench D3 relu2 (us a call, a graph of %d, best of 5): mmvq + relu2_q8_1 | fused\n", kD3Calls);
        for (int n_out : {2048, 6144}) {
            DBuf<uint8_t> dw(0, (size_t) n_out * 24 * 132), dx(0, (size_t) 16 * 3072 / 32 * 36), q(0, (size_t) 16 * n_out / 32 * 36);
            DBuf<float> dy(0, (size_t) 16 * n_out);
            dw.up(mx_rows(g, n_out, 3072));
            q8_rows(g, 0, 3072, 16, dx, st0);
            for (int nc : {1, 5, 9}) {
                const double a = d3_time(nullptr, st0, [&](int, cudaStream_t st) {
                    bk::native_mxfp8_mmvq(dw.p, dx.p, dy.p, 3072, n_out, nc, st);
                    m5::relu2_q8_1(dy.p, nullptr, q.p, (int64_t) nc * n_out, 30.f, st);
                });
                const double b = d3_time(nullptr, st0, [&](int, cudaStream_t st) {
                    bk::native_mxfp8_mmvq_relu2_q8_1(dw.p, dx.p, q.p, 3072, n_out, nc, 30.f, st);
                });
                std::printf("  n_out %4d ncols %2d: %7.2f | %7.2f  (%.3fx)\n", n_out, nc, a, b, b / a);
            }
        }
        return;
    }
    constexpr int W = 3072, KM = 1536, LT = 768, KH = 384;   // KM: gdp.out's half of 24 x 128
    m5::tp_dec_ar_wire_mode(1, true);
    std::printf("bench D3 all-reduce %s W=%d (us a call on card 0, a graph of %d, best of 5): separate | D3\n", rk->name(),
                W, kD3Calls);
    const auto gates = rnd(g, 4 * m5::kStreams, -1.f, 1.f), nm = rnd(g, W, 0.5f, 1.5f);
    DBuf<uint8_t> wm[2] = {{0, (size_t) W * (KM / 128) * 132}, {1, (size_t) W * (KM / 128) * 132}};
    DBuf<uint16_t> wb[2] = {{0, (size_t) W * KH}, {1, (size_t) W * KH}};
    for (int r = 0; r < 2; ++r) {
        wm[r].up(mx_rows(g, W, KM));
        std::vector<uint16_t> h((size_t) W * KH);
        for (auto& v : h) v = bf16_rne(g.uni(-0.1f, 0.1f));
        wb[r].up(h);
    }
    for (int rows : {1, 5, 9}) {
        const size_t nu = (size_t) rows * W;
        D3Step* sp[2] = {new D3Step(0, rows, gates, nm, nm), new D3Step(1, rows, gates, nm, nm)};
        DBuf<uint8_t> xq[2] = {{0, (size_t) rows * KM / 32 * 36}, {1, (size_t) rows * KM / 32 * 36}};
        DBuf<float> xl[2] = {{0, (size_t) rows * LT}, {1, (size_t) rows * LT}}, add[2] = {{0, nu}, {1, nu}}, y[2] = {{0, nu}, {1, nu}};
        DBuf<uint16_t> y16[2] = {{0, nu}, {1, nu}};
        for (int r = 0; r < 2; ++r) {
            q8_rows(g, rk->dev[r], KM, rows, xq[r], rk->st[r]);
            xl[r].up(rnd(g, (size_t) rows * LT, -1.f, 1.f));
            add[r].up(rnd(g, nu, -1e-3f, 1e-3f));
        }
        for (int mmvf = 0; mmvf < 2; ++mmvf) {
            const double a = d3_time(rk, st0, [&](int r, cudaStream_t st) {
                if (mmvf) bk::bf16_gemv_fp32_mmvf_multi(xl[r].p + r * KH, LT, wb[r].p, y[r].p, W, KH, W, rows, st);
                else bk::native_mxfp8_mmvq(wm[r].p, xq[r].p, y[r].p, KM, W, rows, st);
                sp[r]->step(false, mmvf ? add[r].p : y[r].p, mmvf ? y[r].p : nullptr, nullptr, rk->sync[r], st);
            });
            const double b = d3_time(rk, st0, [&](int r, cudaStream_t st) {
                if (mmvf) bk::bf16_gemv_fp32_mmvf_add_tp_push(xl[r].p + r * KH, LT, wb[r].p, add[r].p, y16[r].p, KH, W, rows, rk->sync[r], st);
                else bk::native_mxfp8_mmvq_tp_push(wm[r].p, xq[r].p, y16[r].p, KM, W, rows, rk->sync[r], st);
                sp[r]->step(true, nullptr, nullptr, y16[r].p, rk->sync[r], st);
            });
            std::printf("  %-24s rows %2d: %7.2f | %7.2f  (%.3fx)\n", mmvf ? "mmvf 384 + upd (lat_up)" : "mmvq 1536 (gdp.out)",
                        rows, a, b, b / a);
        }
        delete sp[0];
        delete sp[1];
    }
    m5::tp_dec_ar_wire_mode(-1, true);
    expect(rk->healthy(), "bench D3 %s: the pair stayed healthy", rk->name());
}
