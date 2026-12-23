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
    static constexpr int64_t FRAME = 1280, CHUNK = 320, OVERLAP = 32000;  // samples: encoder frame, stream_asr FRAME, release_overlap_s
    static constexpr float SURE = 0.5f;   // least token confidence of a decode continued from the last window
    static constexpr uint32_t SHORT = 16;   // encoder frames up to which a new recording starts here, filling the cache

    std::vector<uint32_t> gtok;  // tokens whose pred rows g[1 ..] are valid
    std::vector<float> g;        // [gtok.size() + 1][HD]: joint.pred of the state after each token
    std::vector<float> head;     // the first HEAD samples of the last window
    std::vector<uint32_t> last;  // the tokens of the last window, whichever decoder ran
    std::vector<uint32_t> rows;  // its rows, as decode() writes them
    uint32_t samples = 0;        // its length
    bool same = false;           // the window continues the last one's recording
    uint32_t steps = 0, reused = 0, frames = 0;  // of the last decode

    void clear() {
        std::vector<uint32_t>().swap(gtok);
        std::vector<float>().swap(g);
        std::vector<float>().swap(head);
        std::vector<uint32_t>().swap(last);
        std::vector<uint32_t>().swap(rows);
        samples = 0;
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
    void note(const uint32_t * out, uint32_t maxout, uint32_t nwav = 0) {
        last.resize(std::min(out[0], maxout));
        for (size_t i = 0; i < last.size(); ++i) last[i] = out[1 + 6 * i];
        rows.assign(out + 1, out + 1 + 6 * last.size());
        samples = nwav;
    }

    // Tokens of the last window before its final OVERLAP samples: the ones a release window keeps.
    uint32_t kept() const {
        uint32_t k = 0;
        while (6 * (size_t) k < rows.size() && rows[6 * (size_t) k + 2] * FRAME < cut()) ++k;
        return k;
    }

    // Between windows: have the states of the kept tokens ready, until busy() reports the next request.
    template <class R, class F> void prepare(R & rs, uint32_t k, F && busy) {
        start(rs);
        steps = reused = 0;
        for (uint32_t n = 0; n < k; ++n) {
            const uint32_t before = steps;
            if (!advance(rs, n, rows[6 * (size_t) n], ~0u) || (steps != before && busy())) return;
        }
    }

    // Decode a release window starting `shift` samples after the last window did, from that window's state at its cut.
    // out gets the kept tokens, then the new ones at frames past the cut, so callers select words by time as usual.
    // False (decode the whole window) unless every new token is confident and they reach as far as the last window's.
    template <class R>
    bool follow(R & rs, const float * E, uint32_t T, uint32_t maxout, uint32_t max_symbols, uint32_t max_new, int64_t shift, uint32_t * out) {
        const uint32_t k = kept(), total = (uint32_t) (rows.size() / 6);
        steps = reused = frames = 0;
        if (!k || k == total) return false;
        const uint32_t * prev = rows.data() + 6 * (size_t) (k - 1);
        uint32_t run = 0;  // kept tokens already emitted at the frame it continues from
        while (run < k && prev[1] == 0 && (prev - 6 * (size_t) run)[1] == 0 && (prev - 6 * (size_t) run)[2] == prev[2]) ++run;
        const bool full = run >= max_symbols;
        const int64_t t0 = std::max<int64_t>(0, up((prev[2] + (int64_t) prev[1] + full) * FRAME - shift)), first = up(cut() - shift) + 1;
        if (t0 >= T || first >= T) return false;
        std::vector<uint32_t> pre(k), got(1 + 6 * (size_t) maxout);
        for (uint32_t i = 0; i < k; ++i) pre[i] = rows[6 * (size_t) i];
        if (!decode(rs, E, T, maxout, max_symbols, max_new, got.data(), pre.data(), k, (uint32_t) t0, full ? 0 : run)) return false;
        const uint32_t n = std::min(got[0], maxout);
        if (!n || n + 3 < total - k) return false;
        for (uint32_t i = 0; i < n; ++i) {
            float conf;
            memcpy(&conf, got.data() + 4 + 6 * (size_t) i, 4);
            if (!(conf >= SURE)) return false;
        }
        uint32_t m = 0;
        auto put = [&](const uint32_t * row, int64_t frame) {
            if (m >= maxout) return;
            uint32_t * o = out + 1 + 6 * (size_t) m++;
            memcpy(o, row, 24);
            o[2] = (uint32_t) frame;
        };
        for (uint32_t i = 0; i < k; ++i) {
            const int64_t at = rows[6 * (size_t) i + 2] * FRAME - shift;
            if (at >= 0) put(rows.data() + 6 * (size_t) i, at / FRAME);
        }
        for (uint32_t i = 0; i < n; ++i) put(got.data() + 1 + 6 * (size_t) i, std::max<int64_t>(first, got[3 + 6 * (size_t) i]));
        out[0] = m;
        return true;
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
    // out is then incomplete, and the states computed so far stay cached. With npre > 0 it continues at frame t0 after
    // the tokens `pre`, which are not written to out, `run` of them at that frame.
    template <class R>
    bool decode(R & rs, const float * E, uint32_t T, uint32_t maxout, uint32_t max_symbols, uint32_t max_new, uint32_t * out,
                const uint32_t * pre = nullptr, uint32_t npre = 0, uint32_t t0 = 0, uint32_t run = 0) {
        constexpr uint32_t HD = R::HD, NOUT = R::NOUT, NTOK = R::NTOK, BLANK = R::BLANK;
        const float max_entropy = logf((float) NTOK);
        steps = reused = frames = 0;
        start(rs);
        float z[HD], l[NOUT], e[NTOK], p[NTOK];
        uint32_t n = 0, step = t0;
        for (; n < npre; ++n) if (!advance(rs, n, pre[n], max_new)) return false;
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
            if (n - npre < maxout) {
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
                uint32_t * row = out + 1 + 6 * (size_t) (n - npre);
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
        out[0] = n - npre;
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
    static int64_t up(int64_t s) { return s > 0 ? (s + FRAME - 1) / FRAME : s / FRAME; }
    int64_t cut() const { return (samples + CHUNK - 1) / CHUNK * CHUNK - OVERLAP; }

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
