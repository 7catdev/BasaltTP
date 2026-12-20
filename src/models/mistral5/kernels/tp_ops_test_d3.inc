// src/models/mistral5/kernels/tp_ops_test_d3.inc - tp_ops_test.cpp's checks of the up projection with its clamped
// ReLU^2 q8_1 epilogue (native_mxfp8_mmvq_relu2_q8_1) against native_mxfp8_mmvq + relu2_q8_1: the same q8_1 bytes. With
// BASALT_BENCH_AR=1 (or --bench-ar), a graph of kD3Calls of each, separate and fused. Included by tp_ops_test.cpp inside
// its anonymous namespace.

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

constexpr int kD3Calls = 100;

// us a call of a graph of kD3Calls on st0, best of 5.
double d3_time(cudaStream_t st0, const std::function<void(cudaStream_t)>& f) {
    cudaEvent_t e0, e1;
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double best = 1e30;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    CK(cudaStreamBeginCapture(st0, cudaStreamCaptureModeThreadLocal));
    for (int c = 0; c < kD3Calls; ++c) f(st0);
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
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return best;
}

void bench_d3(cudaStream_t st0) {
    Rng g{0xbd3u};
    std::printf("bench D3 relu2 (us a call, a graph of %d, best of 5): mmvq + relu2_q8_1 | fused\n", kD3Calls);
    for (int n_out : {2048, 6144}) {
        DBuf<uint8_t> dw(0, (size_t) n_out * 24 * 132), dx(0, (size_t) 16 * 3072 / 32 * 36), q(0, (size_t) 16 * n_out / 32 * 36);
        DBuf<float> dy(0, (size_t) 16 * n_out);
        dw.up(mx_rows(g, n_out, 3072));
        q8_rows(g, 0, 3072, 16, dx, st0);
        for (int nc : {1, 5, 9}) {
            const double a = d3_time(st0, [&](cudaStream_t st) {
                bk::native_mxfp8_mmvq(dw.p, dx.p, dy.p, 3072, n_out, nc, st);
                m5::relu2_q8_1(dy.p, nullptr, q.p, (int64_t) nc * n_out, 30.f, st);
            });
            const double b = d3_time(st0, [&](cudaStream_t st) {
                bk::native_mxfp8_mmvq_relu2_q8_1(dw.p, dx.p, q.p, 3072, n_out, nc, 30.f, st);
            });
            std::printf("  n_out %4d ncols %2d: %7.2f | %7.2f  (%.3fx)\n", n_out, nc, a, b, b / a);
        }
    }
}
