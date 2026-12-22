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
    static constexpr uint32_t HEAD = 1600;  // samples that identify a recording: 0.1 s, pa's shortest audio request
    static constexpr uint32_t CATCH_UP = 16;  // LSTM steps between windows (about 2 ms on an M4 Max)
    static constexpr uint32_t SHORT = 16;   // encoder frames up to which a new recording starts here, filling the cache

    std::vector<uint32_t> gtok;  // tokens whose pred rows g[1 ..] are valid
    std::vector<float> g;        // [gtok.size() + 1][HD]: joint.pred of the state after each token
    std::vector<float> head;     // the first HEAD samples of the last window
    std::vector<uint32_t> last;  // the tokens of the last window, whichever decoder ran
    bool same = false;           // the window continues the last one's recording
    uint32_t steps = 0, reused = 0, frames = 0;  // of the last decode

    void clear() {
        std::vector<uint32_t>().swap(gtok);
        std::vector<float>().swap(g);
        std::vector<float>().swap(head);
        std::vector<uint32_t>().swap(last);
        same = false;
    }

    // LSTM steps a window of T frames may add before the GPU is faster (M4 Max: 0.12 ms a step here, 0.037 ms a frame there).
    static uint32_t budget(uint32_t T) { return std::max(8u, T / 5); }

    // Before each window, while its audio is intact: does it continue the last window's recording?
    void begin(const float * wav, uint32_t nwav) {
        const bool audio = wav && nwav >= HEAD;
        same = audio && head.size() == HEAD && memcmp(head.data(), wav, HEAD * sizeof(float)) == 0;
        if (same) return;
        last.clear();
        if (audio) head.assign(wav, wav + HEAD);
        else head.clear();
    }

    // Whether cached states should cover most of the window begin() saw, or it is short enough to start the cache.
    template <class R> bool worthwhile(const R & rs, uint32_t T) const {
        if (head.empty()) return false;
        if (!same) return T <= SHORT;
        size_t have = 0;
        while (have < last.size() && have < rs.ctoks.size() && rs.ctoks[have] == last[have]) ++have;
        return last.size() - have <= budget(T) / 2;
    }

    // Record the window's tokens from `out`, in the layout decode() writes, whichever decoder wrote it.
    void note(const uint32_t * out, uint32_t maxout) {
        last.resize(std::min(out[0], maxout));
        for (size_t i = 0; i < last.size(); ++i) last[i] = out[1 + 6 * i];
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

    // Decode E [T][HD] into out: [0] token count, then per token {id, duration index, step, confidence, top-2 margin,
    // runner-up id} (floats as bits), the layout tdt_decide writes. False once it needs more than max_new LSTM steps:
    // out is then incomplete, and the states computed so far stay cached.
    template <class R>
    bool decode(R & rs, const float * E, uint32_t T, uint32_t maxout, uint32_t max_symbols, uint32_t max_new, uint32_t * out) {
        constexpr uint32_t HD = R::HD, NOUT = R::NOUT, NTOK = R::NTOK, BLANK = R::BLANK;
        const float max_entropy = logf((float) NTOK);
        steps = reused = frames = 0;
        start(rs);
        float z[HD], l[NOUT], e[NTOK], p[NTOK];
        uint32_t n = 0, step = 0, run = 0;
        while (step < T) {
            const float * er = E + (size_t) step * HD, * gr = g.data() + (size_t) n * HD;
            for (uint32_t k = 0; k < HD; ++k) z[k] = std::max(er[k] + gr[k], 0.f);
            memcpy(l, rs.jb.data(), sizeof l);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, NOUT, HD, 1.f, rs.jw.data(), HD, z, 1, 1.f, l, 1);
            ++frames;
            uint32_t tok, d, ru;
            const float m = max_at(l, NTOK, tok);
            max_at(l + NTOK, NOUT - NTOK, d);
            if (tok == BLANK) {
                step += std::max(d, 1u);
                run = 0;
                continue;
            }
            if (n < maxout) {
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
                const float m2 = max_at(l, BLANK, ru);
                const float conf = 1.f - (logf(Z) - Sx / Z) / max_entropy, margin = m - m2;
                uint32_t * row = out + 1 + 6 * (size_t) n;
                row[0] = tok;
                row[1] = d;
                row[2] = step;
                memcpy(row + 3, &conf, 4);
                memcpy(row + 4, &margin, 4);
                row[5] = ru;
            }
            if (!advance(rs, n, tok, max_new)) return false;
            ++n;
            step += d;
            if (d != 0) run = 0;
            else if (++run >= max_symbols) { ++step; run = 0; }
        }
        out[0] = n;
        return true;
    }

    // Between windows of one recording: cache states for tokens the GPU decoded or an earlier word's change left stale.
    template <class R> void catch_up(R & rs) {
        start(rs);
        steps = reused = 0;
        for (uint32_t n = 0; n < last.size(); ++n)
            if (!advance(rs, n, last[n], CATCH_UP)) break;
    }

private:
    template <class R> void start(R & rs) {
        if (rs.cst.empty()) {
            rs.cst.assign(R::SD, 0.f);
            rs.first_step(rs.cst.data());
            rs.ctoks.clear();
        }
        if (g.empty()) {
            g.resize(R::HD);
            rs.pred_batch(1, rs.cst.data(), g.data());
            gtok.clear();
        }
    }

    // Make state and pred row n + 1 follow token `tok`, reusing the cached path while it matches.
    template <class R> bool advance(R & rs, uint32_t n, uint32_t tok, uint32_t max_new) {
        constexpr uint32_t HD = R::HD, SD = R::SD;
        if (n < rs.ctoks.size() && rs.ctoks[n] == tok) {
            ++reused;
        } else {
            if (steps >= max_new) return false;
            rs.ctoks.resize(n);
            rs.cst.resize(((size_t) n + 2) * SD);
            rs.step_batch(1, rs.cst.data() + (size_t) n * SD, &tok, rs.cst.data() + ((size_t) n + 1) * SD);
            rs.ctoks.push_back(tok);
            ++steps;
        }
        if (n < gtok.size() && gtok[n] == tok) return true;
        gtok.resize(n);
        g.resize(((size_t) n + 2) * HD);
        rs.pred_batch(1, rs.cst.data() + ((size_t) n + 1) * SD, g.data() + ((size_t) n + 1) * HD);
        gtok.push_back(tok);
        return true;
    }
};
