// Greedy TDT decode on the CPU: pa.metal's tdt_* kernels without dictionary boosting, on the Rescorer's float32 weights.
// Decoder state depends only on the tokens emitted so far, so states cached from an earlier window with the same
// leading tokens (the usual case while one recording is re-transcribed) are reused exactly.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct TdtCpu {
    std::vector<uint32_t> gtok;  // tokens whose pred rows g[1 ..] are valid
    std::vector<float> g;        // [gtok.size() + 1][HD]: joint.pred of the state after each token
    uint32_t steps = 0, reused = 0, frames = 0;  // of the last decode

    void clear() {
        std::vector<uint32_t>().swap(gtok);
        std::vector<float>().swap(g);
    }

    static float max_at(const float * v, uint32_t n, uint32_t & at) {
#ifdef __APPLE__
        float m;
        vDSP_Length i;
        vDSP_maxvi(v, 1, &m, &i, n);
        at = (uint32_t) i;
        return m;
#else
        at = 0;
        for (uint32_t i = 1; i < n; ++i) if (v[i] > v[at]) at = i;
        return v[at];
#endif
    }

    // The record of token `tok` chosen from logits l, whose entry for it is overwritten.
    template <class R> static void emit(float * l, uint32_t tok, uint32_t d, uint32_t step, uint32_t * row) {
        constexpr uint32_t NTOK = R::NTOK, BLANK = R::BLANK;
        const float max_entropy = logf((float) NTOK), m = l[tok];
        float e[NTOK], p[NTOK];
        for (uint32_t k = 0; k < NTOK; ++k) e[k] = l[k] - m;
#ifdef __APPLE__
        const int cnt = (int) NTOK;
        vvexpf(p, e, &cnt);
#else
        for (uint32_t k = 0; k < NTOK; ++k) p[k] = expf(e[k]);
#endif
        float Z = 0.f, Sx = 0.f;
        for (uint32_t k = 0; k < NTOK; ++k) { Z += p[k]; Sx += p[k] * e[k]; }
        l[tok] = -INFINITY;
        uint32_t ru;
        const float m2 = max_at(l, BLANK, ru);
        const float conf = 1.f - (logf(Z) - Sx / Z) / max_entropy, margin = m - m2;
        row[0] = tok;
        row[1] = d;
        row[2] = step;
        memcpy(row + 3, &conf, 4);
        memcpy(row + 4, &margin, 4);
        row[5] = ru;
    }

    // Decode E [T][HD] into out: [0] token count, then per token {id, duration index, step, confidence, top-2 margin,
    // runner-up id} (floats as bits), the layout tdt_decide writes.
    template <class R> void decode(R & rs, const float * E, uint32_t T, uint32_t maxout, uint32_t max_symbols, uint32_t * out) {
        constexpr uint32_t HD = R::HD, SD = R::SD, NOUT = R::NOUT, NTOK = R::NTOK, BLANK = R::BLANK;
        steps = reused = frames = 0;
        if (rs.cst.empty()) {
            rs.cst.assign(SD, 0.f);
            rs.first_step(rs.cst.data());
            rs.ctoks.clear();
        }
        if (g.empty()) {
            g.resize(HD);
            rs.pred_batch(1, rs.cst.data(), g.data());
            gtok.clear();
        }
        float z[HD], l[NOUT];
        uint32_t n = 0, step = 0, run = 0;
        while (step < T) {
            const float * er = E + (size_t) step * HD, * gr = g.data() + (size_t) n * HD;
            for (uint32_t k = 0; k < HD; ++k) z[k] = std::max(er[k] + gr[k], 0.f);
            memcpy(l, rs.jb.data(), sizeof l);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, NOUT, HD, 1.f, rs.jw.data(), HD, z, 1, 1.f, l, 1);
            ++frames;
            uint32_t tok, d;
            max_at(l, NTOK, tok);
            max_at(l + NTOK, NOUT - NTOK, d);
            if (tok == BLANK) {
                step += std::max(d, 1u);
                run = 0;
                continue;
            }
            if (n < maxout) emit<R>(l, tok, d, step, out + 1 + 6 * (size_t) n);
            advance(rs, n++, tok);
            step += d;
            if (d != 0) run = 0;
            else if (++run >= max_symbols) { ++step; run = 0; }
        }
        out[0] = n;
    }

private:
    // Make state and pred row n + 1 follow token `tok`, reusing the cached path while it matches.
    template <class R> void advance(R & rs, uint32_t n, uint32_t tok) {
        constexpr uint32_t HD = R::HD, SD = R::SD;
        if (n < rs.ctoks.size() && rs.ctoks[n] == tok) {
            ++reused;
        } else {
            rs.ctoks.resize(n);
            rs.cst.resize(((size_t) n + 2) * SD);
            rs.step_batch(1, rs.cst.data() + (size_t) n * SD, &tok, rs.cst.data() + ((size_t) n + 1) * SD);
            rs.ctoks.push_back(tok);
            ++steps;
        }
        if (n < gtok.size() && gtok[n] == tok) return;
        gtok.resize(n);
        g.resize(((size_t) n + 2) * HD);
        rs.pred_batch(1, rs.cst.data() + ((size_t) n + 1) * SD, g.data() + ((size_t) n + 1) * HD);
        gtok.push_back(tok);
    }
};
