"""engine/asr/pa_tdt_cpu.hpp against a plain greedy TDT decode, on a small made-up network (no weights, no Metal)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ASR = Path(__file__).resolve().parent.parent / "engine" / "asr"
CXX = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")

HARNESS = r"""
#include <cstdio>
#include <cstdlib>
#include <random>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cstdint>
enum { CblasRowMajor, CblasNoTrans };
static void cblas_sgemv(int, int, int R, int C, float, const float * W, int, const float * x, int, float b, float * y, int) {
    for (int r = 0; r < R; ++r) { float s = b * y[r]; for (int c = 0; c < C; ++c) s += W[r * C + c] * x[c]; y[r] = s; }
}
#endif
#include "pa_tdt_cpu.hpp"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

struct Net {
    static constexpr uint32_t HD = 8, SD = 32, NTOK = 6, BLANK = 5, NOUT = 11;
    std::vector<uint32_t> ctoks;
    std::vector<float> cst, jw, jb;
    void first_step(float * o) { for (uint32_t i = 0; i < SD; ++i) o[i] = 0.1f * (float) (i % 5); }
    void step_batch(uint32_t, const float * s, const uint32_t * t, float * o) {
        for (uint32_t i = 0; i < SD; ++i) o[i] = tanhf(0.7f * s[(i + 3) % SD] + 0.3f * sinf((float) ((*t + 1) * (i + 1))));
    }
    void pred_batch(uint32_t, const float * s, float * g) { for (uint32_t i = 0; i < HD; ++i) g[i] = s[2 * HD + i] - 0.5f * s[i]; }
};

static std::vector<uint32_t> plain(Net & r, const float * E, uint32_t T, uint32_t max_symbols) {  // tokens and steps
    std::vector<uint32_t> o;
    float s[Net::SD], n[Net::SD], g[Net::HD];
    r.first_step(s);
    for (uint32_t t = 0, run = 0; t < T;) {
        r.pred_batch(1, s, g);
        float l[Net::NOUT];
        for (uint32_t k = 0; k < Net::NOUT; ++k) {
            l[k] = r.jb[k];
            for (uint32_t c = 0; c < Net::HD; ++c) l[k] += r.jw[k * Net::HD + c] * std::max(E[t * Net::HD + c] + g[c], 0.f);
        }
        const uint32_t k = (uint32_t) (std::max_element(l, l + Net::NTOK) - l);
        const uint32_t d = (uint32_t) (std::max_element(l + Net::NTOK, l + Net::NOUT) - l) - Net::NTOK;
        if (k == Net::BLANK) { t += std::max(d, 1u); run = 0; continue; }
        o.push_back(k);
        o.push_back(t);
        r.step_batch(1, s, &k, n);
        std::copy(n, n + Net::SD, s);
        t += d;
        if (d) run = 0;
        else if (++run >= max_symbols) { ++t; run = 0; }
    }
    return o;
}

int main() {
    std::mt19937 rng(7);
    auto rnd = [&] { return (float) (rng() % 20001) / 10000.f - 1.f; };
    uint32_t total = 0, reused = 0, refused = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const uint32_t T = 120, cap = 10 * T + 16;
        Net a;
        for (uint32_t i = 0; i < Net::NOUT * Net::HD; ++i) a.jw.push_back(rnd());
        for (uint32_t i = 0; i < Net::NOUT; ++i) a.jb.push_back(rnd() * 0.5f);
        a.jb[Net::BLANK] += 0.8f;
        Net b = a;
        std::vector<float> E(T * Net::HD);
        for (float & x : E) x = 2.f * rnd();
        TdtCpu warm;
        for (uint32_t t = 10; t <= T; t += 5) {  // one recording, re-decoded as it grows
            std::vector<uint32_t> w(1 + 6 * cap), c(1 + 6 * cap);
            TdtCpu cold;
            b.ctoks.clear();
            b.cst.clear();
            CHECK(cold.decode(b, E.data(), t, cap, 10, ~0u, c.data()));
            if (!warm.decode(a, E.data(), t, cap, 10, 3, w.data())) {  // over budget: what it cached must stay valid
                ++refused;
                CHECK(warm.steps == 3);
                CHECK(warm.decode(a, E.data(), t, cap, 10, ~0u, w.data()));
            }
            CHECK(warm.steps + warm.reused == w[0]);
            CHECK(std::equal(c.begin(), c.begin() + 1 + 6 * c[0], w.begin()));
            const auto p = plain(b, E.data(), t, 10);
            CHECK(p.size() == 2 * (size_t) w[0]);
            for (uint32_t i = 0; i < w[0]; ++i) CHECK(w[1 + 6 * i] == p[2 * i] && w[3 + 6 * i] == p[2 * i + 1]);
            total += w[0];
            reused += warm.reused;
        }
    }
    CHECK(total > 1000 && reused > total / 2 && refused > 0);

    // which windows it takes
    Net r;
    TdtCpu d;
    std::vector<float> x(TdtCpu::HEAD + 400, 0.25f), y(x);
    y[5] = 0.5f;
    std::vector<uint32_t> out(1 + 6 * 64);
    const uint32_t nx = (uint32_t) x.size();
    d.begin(nullptr, 0);
    CHECK(!d.worthwhile(r, 4));  // log-mel request: no audio to compare
    d.begin(x.data(), nx - 400);
    CHECK(d.worthwhile(r, TdtCpu::SHORT) && !d.worthwhile(r, TdtCpu::SHORT + 1));  // new recording
    out[0] = 40;
    for (uint32_t i = 0; i < 40; ++i) out[1 + 6 * i] = i % 5;
    d.note(out.data(), 64);
    d.begin(x.data(), nx);
    CHECK(!d.worthwhile(r, 100));  // same recording, nothing cached
    for (uint32_t i = 0; i < 38; ++i) r.ctoks.push_back(i % 5);
    CHECK(d.worthwhile(r, 100));   // same recording, cached up to the last two tokens
    r.ctoks[1] = 4;
    CHECK(!d.worthwhile(r, 100));  // cached for other tokens
    r.ctoks[1] = 1;
    d.begin(y.data(), nx);
    CHECK(!d.worthwhile(r, 100));  // another recording
    d.clear();
    CHECK(!d.worthwhile(r, 4));

    // a recording the GPU decoded first: caught up between windows, then decoded here with the same result
    Net a;
    for (uint32_t i = 0; i < Net::NOUT * Net::HD; ++i) a.jw.push_back(rnd());
    for (uint32_t i = 0; i < Net::NOUT; ++i) a.jb.push_back(i == Net::BLANK ? 0.3f : 0.f);
    Net b = a;
    std::vector<float> E(100 * Net::HD);
    for (float & v : E) v = 2.f * rnd();
    std::vector<uint32_t> want(1 + 6 * 1016), have(1 + 6 * 1016);
    TdtCpu gpu, c;
    CHECK(gpu.decode(b, E.data(), 100, 1016, 10, ~0u, want.data()) && want[0] > 2 * TdtCpu::CATCH_UP);
    c.begin(x.data(), nx);
    c.note(want.data(), 1016);
    c.begin(x.data(), nx);
    CHECK(c.same && !c.worthwhile(a, 100));
    int rounds = 0;
    while (!c.worthwhile(a, 100)) {
        c.catch_up(a);
        CHECK(c.steps <= TdtCpu::CATCH_UP && ++rounds < 100);
    }
    CHECK(rounds > 1 && c.decode(a, E.data(), 100, 1016, 10, TdtCpu::budget(100), have.data()));
    CHECK(std::equal(want.begin(), want.begin() + 1 + 6 * want[0], have.begin()));

    // a release window continued from the last window's state at its cut: with the same encoder frames, a full decode's rows
    uint32_t followed = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const uint32_t T0 = 150, T1 = 156;
        const int64_t off = trial % 3 ? 20 : 0;  // frames from the last window's start to the release window's
        Net n1;
        for (uint32_t i = 0; i < Net::NOUT * Net::HD; ++i) n1.jw.push_back(4.f * rnd());
        for (uint32_t i = 0; i < Net::NOUT; ++i) n1.jb.push_back(i == Net::BLANK ? 2.f : 0.f);
        Net n2 = n1;
        std::vector<float> F(T1 * Net::HD);
        for (float & v : F) v = 2.f * rnd();
        std::vector<uint32_t> a0(1 + 6 * 1600), full(1 + 6 * 1600), got2(1 + 6 * 1600);
        TdtCpu f, plainer;
        f.begin(x.data(), nx);
        CHECK(f.decode(n1, F.data(), T0, 1600, 10, ~0u, a0.data()));
        f.note(a0.data(), 1600, T0 * 1280);
        const uint32_t k = f.kept();
        for (uint32_t i = 0; i < a0[0]; ++i) CHECK((a0[3 + 6 * i] < T0 - 25) == (i < k));
        int calls = 0;
        f.prepare(n1, k, [&] { return ++calls == 2; });  // interrupted, then finished
        f.prepare(n1, k, [] { return false; });
        CHECK(plainer.decode(n2, F.data(), T1, 1600, 10, ~0u, full.data()));
        if (!f.follow(n1, F.data() + off * Net::HD, T1 - (uint32_t) off, 1600, 10, ~0u, off * 1280, got2.data())) continue;
        ++followed;
        CHECK(f.steps + f.reused == full[0] && f.reused >= k);  // the kept tokens cost nothing
        uint32_t j = 0;
        for (uint32_t i = 0; i < full[0]; ++i) {
            const int64_t at = (int64_t) full[3 + 6 * i] - off;
            if (at < 0) continue;
            const uint32_t * r = got2.data() + 1 + 6 * j++;
            CHECK(r[0] == full[1 + 6 * i]);
            if (i < k) CHECK(r[2] == at && r[2] < T0 - 25 - off);
            else CHECK(r[2] == std::max<int64_t>(at, T0 - 25 - off + 1));
        }
        CHECK(j == got2[0]);
        // refused: nothing kept, or too few new tokens
        TdtCpu none;
        CHECK(!none.follow(n1, F.data(), T1, 1600, 10, ~0u, 0, got2.data()));
        CHECK(!f.follow(n1, F.data(), T0 - 40, 1600, 10, ~0u, 0, got2.data()));
    }
    CHECK(followed > 20);
    puts("ok");
}
"""


@pytest.mark.skipif(CXX is None, reason="no C++ compiler")
def test_cpu_tdt_decode_matches_plain_decode_and_reuses_states(tmp_path):
    src = tmp_path / "t.cpp"
    src.write_text(HARNESS)
    exe = tmp_path / "t"
    cmd = [CXX, "-std=c++17", "-O1", "-Wall", "-I", str(ASR), str(src), "-o", str(exe)]
    if shutil.which("xcrun"):
        cmd += ["-framework", "Accelerate"]
    built = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([str(exe)], check=False, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == "ok"
