// Drafted TDT decoding: a low-rank copy of the prediction net drafts the tokens, another device computes the true states
// for all of them in one call, and the exact joint walks those states. A wrong token is corrected and the draft kept from
// where the two agree again, so the next call usually settles the rest.
#pragma once

#include "pa_tdt_cpu.hpp"

#include <array>
#include <chrono>
#include <functional>

// Low-rank prediction net: every recurrent matrix W ~ A B + mean, the least squared error on states of random token runs.
struct TdtDrafter {
    static constexpr uint32_t HD = 640, G4 = 4 * HD, SD = 4 * HD;
    uint32_t R = 0;
    std::vector<float> a0, a12, ap, b01, b2p;  // [G4][R], [G4][2R], [HD][R]; [2R][HD] applied to h0 and to h1
    std::vector<float> k0, k1, kp;             // biases with the means folded in
    std::vector<float> mean_row;               // the average pred row
    uint32_t JR = 64;
    std::vector<float> ja, jb;                 // [1030][JR], [JR][HD]: the joint's output layer for changes of the pred row

    bool ready() const { return R != 0; }

    template <class Rs> void init(Rs & rs, uint32_t rank) {
        constexpr uint32_t N = 1024, L = 16;
        std::vector<float> s((size_t) N * SD), o(s.size()), x0((size_t) N * L * HD), x1(x0.size());
        std::vector<uint32_t> tok(N);
        rs.first_step(s.data());
        for (uint32_t i = 1; i < N; ++i) memcpy(s.data() + (size_t) i * SD, s.data(), SD * 4);
        uint32_t rng = 1;
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t & t : tok) { rng = rng * 1664525u + 1013904223u; t = (rng >> 12) % Rs::BLANK; }
            rs.step_batch(N, s.data(), tok.data(), o.data());
            s.swap(o);
            for (uint32_t i = 0; i < N; ++i) {
                memcpy(x0.data() + ((size_t) l * N + i) * HD, s.data() + (size_t) i * SD, HD * 4);
                memcpy(x1.data() + ((size_t) l * N + i) * HD, s.data() + (size_t) i * SD + 2 * HD, HD * 4);
            }
        }
        std::vector<float> m0, m1, c0, c1, a1, a2, k2;
        moments(x0, m0, c0);
        moments(x1, m1, c1);
        b01.assign((size_t) 2 * rank * HD, 0.f);
        b2p.assign((size_t) 2 * rank * HD, 0.f);
        reduce(rs.wh0.data(), G4, m0, c0, rank, a0, b01.data(), k0);
        reduce(rs.wx1.data(), G4, m0, c0, rank, a1, b01.data() + (size_t) rank * HD, k1);
        reduce(rs.wh1.data(), G4, m1, c1, rank, a2, b2p.data(), k2);
        reduce(rs.pw.data(), HD, m1, c1, rank, ap, b2p.data() + (size_t) rank * HD, kp);
        for (uint32_t r = 0; r < G4; ++r) k1[r] += k2[r] + rs.b1[r];
        for (uint32_t r = 0; r < HD; ++r) kp[r] += rs.pb[r];
        mean_row = rs.pb;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, HD, HD, 1.f, rs.pw.data(), HD, m1.data(), 1, 1.f, mean_row.data(), 1);
        std::vector<float> t((size_t) HD * HD), cg(t.size()), zero(HD, 0.f), kj;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, HD, HD, HD, 1.f, rs.pw.data(), HD, c1.data(), HD, 0.f, t.data(), HD);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, HD, HD, HD, 1.f, t.data(), HD, rs.pw.data(), HD, 0.f, cg.data(), HD);
        JR = 64;
        jb.resize((size_t) JR * HD);
        reduce(rs.jw.data(), Rs::NOUT, zero, cg, JR, ja, jb.data(), kj);
        a12.resize((size_t) G4 * 2 * rank);
        for (uint32_t r = 0; r < G4; ++r) {
            memcpy(a12.data() + (size_t) r * 2 * rank, a1.data() + (size_t) r * rank, rank * 4);
            memcpy(a12.data() + ((size_t) r * 2 + 1) * rank, a2.data() + (size_t) r * rank, rank * 4);
        }
        for (uint32_t i = 0; i < Rs::BLANK; ++i) rs.xrow(i);  // every token's input row, so no draft step waits for one
        R = rank;
        z0.resize(2 * R);
        z1.resize(2 * R);
        z.resize(2 * R);
    }

    // Read the weights once, so the first steps find them in cache.
    float touch() const {
        float s = 0.f;
        for (const std::vector<float> * v : { &a0, &a12, &ap, &b01, &b2p, &ja, &jb }) for (size_t i = 0; i < v->size(); i += 16) s += (*v)[i];
        return s;
    }

    void start(const float * state) {
        memcpy(st.data(), state, SD * 4);
        gemv(b01, 2 * R, HD, st.data(), z0.data());
        gemv(b2p, 2 * R, HD, st.data() + 2 * HD, z1.data());
    }

    // Advance by a token whose layer 0 input projection (bias included) is x; `g` gets the pred row.
    const float * step(const float * x, float * g) {
        for (uint32_t r = 0; r < G4; ++r) gate[r] = x[r] + k0[r];
        cblas_sgemv(CblasRowMajor, CblasNoTrans, G4, R, 1.f, a0.data(), R, z0.data(), 1, 1.f, gate.data(), 1);
        cell(gate.data(), st.data(), st.data() + HD);
        gemv(b01, 2 * R, HD, st.data(), z0.data());
        memcpy(z.data(), z0.data() + R, R * 4);
        memcpy(z.data() + R, z1.data(), R * 4);
        memcpy(gate.data(), k1.data(), G4 * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, G4, 2 * R, 1.f, a12.data(), 2 * R, z.data(), 1, 1.f, gate.data(), 1);
        cell(gate.data(), st.data() + 2 * HD, st.data() + 3 * HD);
        gemv(b2p, 2 * R, HD, st.data() + 2 * HD, z1.data());
        memcpy(g, kp.data(), HD * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, HD, R, 1.f, ap.data(), R, z1.data() + R, 1, 1.f, g, 1);
        return st.data();
    }

private:
    std::vector<float> z0, z1, z;  // b01 h0, b2p h1, and layer 1's input
    std::array<float, SD> st{};
    std::array<float, G4> gate{};

    static void gemv(const std::vector<float> & w, uint32_t rows, uint32_t cols, const float * x, float * y) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.f, w.data(), cols, x, 1, 0.f, y, 1);
    }
    // Rational tanh, within a few float ulps; auto-vectorizes.
    static inline float fast_tanh(float v) {
        const float x = std::min(7.90533f, std::max(-7.90533f, v)), q = x * x;
        const float p = x * (4.89352455891786e-3f + q * (6.37261928875436e-4f + q * (1.48572235717979e-5f + q * (5.12229709037114e-8f +
                        q * (-8.60467152213735e-11f + q * (2.00018790482477e-13f + q * -2.76076847742355e-16f))))));
        return p / (4.89352518554385e-3f + q * (2.26843463243900e-3f + q * (1.18534705686654e-4f + q * 1.19825839466702e-6f)));
    }
    static inline float sigm(float v) { return 0.5f + 0.5f * fast_tanh(0.5f * v); }
    static void cell(const float * g, float * h, float * c) {  // gate rows [i | f | g | o]
        for (uint32_t u = 0; u < HD; ++u) {
            const float n = sigm(g[HD + u]) * c[u] + sigm(g[u]) * fast_tanh(g[2 * HD + u]);
            c[u] = n;
            h[u] = sigm(g[3 * HD + u]) * fast_tanh(n);
        }
    }

    static void moments(std::vector<float> & x, std::vector<float> & mu, std::vector<float> & cov) {
        const size_t n = x.size() / HD;
        mu.assign(HD, 0.f);
        for (size_t i = 0; i < n; ++i) for (uint32_t k = 0; k < HD; ++k) mu[k] += x[i * HD + k];
        for (float & v : mu) v /= (float) n;
        for (size_t i = 0; i < n; ++i) for (uint32_t k = 0; k < HD; ++k) x[i * HD + k] -= mu[k];
        cov.assign((size_t) HD * HD, 0.f);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, HD, HD, (int) n, 1.f / (float) n, x.data(), HD, x.data(), HD, 0.f, cov.data(), HD);
    }

    // A = the leading eigenvectors of W C W^T by subspace iteration, B = A^T W, k = W mu - A B mu.
    static void reduce(const float * w, uint32_t rows, const std::vector<float> & mu, const std::vector<float> & cov, uint32_t r,
                       std::vector<float> & a, float * b, std::vector<float> & k) {
        std::vector<float> wc((size_t) rows * HD), q((size_t) r * rows), t((size_t) r * HD);  // q: A^T, one basis vector per row
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, HD, HD, 1.f, w, HD, cov.data(), HD, 0.f, wc.data(), HD);
        uint32_t rng = 1;
        for (float & v : q) { rng = rng * 1664525u + 1013904223u; v = (float) (rng >> 8) / 8388608.f - 1.f; }
        for (int it = 0; it < 12; ++it) {
            orthonormalize(q, r, rows);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, HD, rows, 1.f, q.data(), rows, w, HD, 0.f, t.data(), HD);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, r, rows, HD, 1.f, t.data(), HD, wc.data(), HD, 0.f, q.data(), rows);
        }
        orthonormalize(q, r, rows);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, HD, rows, 1.f, q.data(), rows, w, HD, 0.f, b, HD);
        a.resize((size_t) rows * r);
        for (uint32_t i = 0; i < rows; ++i) for (uint32_t j = 0; j < r; ++j) a[(size_t) i * r + j] = q[(size_t) j * rows + i];
        std::vector<float> bm(r);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, r, HD, 1.f, b, HD, mu.data(), 1, 0.f, bm.data(), 1);
        k.assign(rows, 0.f);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, HD, 1.f, w, HD, mu.data(), 1, 0.f, k.data(), 1);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, r, -1.f, a.data(), r, bm.data(), 1, 1.f, k.data(), 1);
    }

    static void orthonormalize(std::vector<float> & q, uint32_t r, uint32_t n) {  // rows; Gram-Schmidt, twice for float32
        for (uint32_t i = 0; i < r; ++i) {
            float * v = q.data() + (size_t) i * n;
            for (int pass = 0; pass < 2; ++pass)
                for (uint32_t j = 0; j < i; ++j) {
                    const float * u = q.data() + (size_t) j * n;
                    float d = 0.f;
                    for (uint32_t k = 0; k < n; ++k) d += u[k] * v[k];
                    for (uint32_t k = 0; k < n; ++k) v[k] -= d * u[k];
                }
            float s = 0.f;
            for (uint32_t k = 0; k < n; ++k) s += v[k] * v[k];
            s = 1.f / std::sqrt(std::max(s, 1e-30f));
            for (uint32_t k = 0; k < n; ++k) v[k] *= s;
        }
    }
};

struct TdtDrafted {
    static constexpr uint32_t HD = 640, SD = 4 * HD;
    // States for n tokens from `root` [SD]. Token k's estimate is column from[k] of the previous solve, or guess row k
    // when from[k] < 0. Fills rows [n][HD] and step [n] (the solver's last change); state(k, out [SD]) reads one state.
    std::function<bool(uint32_t n, const uint32_t * tok, const float * root, const float * guess, const int32_t * from, float * rows, float * step)> solve;
    std::function<void(uint32_t k, float * out)> state;
    uint32_t K = 0;        // most tokens per solve
    uint32_t tail = 5;     // drafts this short are stepped exactly on the CPU instead
    uint32_t limit = 4;    // solves per window; speech no draft can follow (spelled letters) ends on exact CPU steps
    uint32_t rejoin = 1;   // redrafted tokens that must agree with the old draft before the rest of it is kept
    float band = 4.f;      // tokens this close to the best estimated logit are scored exactly
    float guard = 1.f;     // decisions closer than this many times the solver's last change are redone exactly
    TdtDrafter lr;
    uint32_t calls = 0, drafted = 0, steps = 0, close = 0, frames = 0;  // of the last decode
    double ms_draft = 0, ms_solve = 0, ms_check = 0, ms_score = 0;  // ms_score: the part of ms_draft spent choosing tokens

    // TdtCpu::decode's walk and output, with the states solved in blocks.
    template <class R> void decode(R & rs, const float * E, uint32_t T, uint32_t maxout, uint32_t max_symbols, uint32_t * out) {
        constexpr uint32_t NOUT = R::NOUT, NTOK = R::NTOK, BLANK = R::BLANK;
        calls = drafted = steps = close = frames = 0;
        ms_draft = ms_solve = ms_check = ms_score = 0;
        double t0 = ms();
        guess.resize((size_t) K * SD);
        rows.resize((size_t) K * HD);
        res.resize(K);
        std::vector<float> cur(SD), nxt(SD), g(HD), alt(HD);  // the state before column 0 and its row; alt: a recomputed row
        if (first.empty()) {
            first.resize(SD + HD);
            rs.first_step(first.data());
            rs.pred_batch(1, first.data(), first.data() + SD);
        }
        std::copy(first.begin(), first.begin() + SD, cur.begin());
        std::copy(first.begin() + SD, first.end(), g.begin());
        shortlist(rs, E, T);
        ms_score = ms() - t0;
        float z[HD], l[NOUT];
        uint32_t n = 0, step = 0, run = 0;
        auto advance = [&](uint32_t t, uint32_t d, uint32_t & s, uint32_t & r) {
            if (t == BLANK) { s += std::max(d, 1u); r = 0; return; }
            s += d;
            if (d != 0) r = 0;
            else if (++r >= max_symbols) { ++s; r = 0; }
        };
        auto pick = [&](const float * lg, uint32_t & t, uint32_t & d) {
            TdtCpu::max_at(lg, NTOK, t);
            TdtCpu::max_at(lg + NTOK, NOUT - NTOK, d);
        };
        Path p, q;  // the draft being checked, the next one
        uint32_t s = 0, r = 0;
        lr.start(cur.data());
        const float * row = g.data();
        // Draft on from (s, r) with the drafter's state; stops early once it rejoins `old` (k: tokens of it then consumed).
        auto sketch = [&](Path & to, const Path * old, uint32_t & k) {
            uint32_t agree = 0;
            while (s < T && to.tok.size() < K) {
                uint32_t t, d;
                const double ts = ms();
                pick_short(rs, E, s, row, z, t, d);
                ms_score += ms() - ts;
                to.seen.push_back({ s, (uint32_t) to.tok.size() });
                const uint32_t here = s;
                advance(t, d, s, r);
                if (t == BLANK) continue;
                push(rs, to, t, here);
                row = drow.data();
                if (!old) continue;
                while (k < old->tok.size() && old->at[k] < here) ++k;
                uint32_t j = k;
                while (j < old->tok.size() && old->at[j] == here && old->tok[j] != t) ++j;
                if (j == old->tok.size() || old->at[j] != here) { agree = 0; continue; }
                k = j + 1;
                if (++agree >= rejoin) return true;
            }
            return false;
        };
        uint32_t none = 0, given = 0;  // given: leading tokens of the draft already written out (the corrected one)
        sketch(p, nullptr, none);
        while (step < T) {
            const bool more = s < T;
            uint32_t m = (uint32_t) p.tok.size();
            double t1 = ms();
            ms_draft += t1 - t0;
            if ((!more && m <= tail) || calls >= limit + T / 256) m = 0;
            if (m) {
                ++calls;
                if (!solve(m, p.tok.data(), cur.data(), guess.data(), p.from.data(), rows.data(), res.data())) m = 0;
                const double t2 = ms();
                ms_solve += t2 - t1;
                t1 = t2;
            }
            if (!m && given) { exact(rs, cur.data(), p.tok[0], nxt, g); cur.swap(nxt); }
            if (m) {  // the joint for every (frame, row) the draft visited, as one product
                const uint32_t v = (uint32_t) p.seen.size();
                Z.resize((size_t) v * HD);
                L.resize((size_t) v * NOUT);
                for (uint32_t i = 0; i < v; ++i) {
                    const float * e = E + (size_t) p.seen[i].step * HD, * gr = p.seen[i].n ? rows.data() + (size_t) (p.seen[i].n - 1) * HD : g.data();
                    float * o = Z.data() + (size_t) i * HD;
                    for (uint32_t k = 0; k < HD; ++k) o[k] = std::max(e[k] + gr[k], 0.f);
                    memcpy(L.data() + (size_t) i * NOUT, rs.jb.data(), NOUT * 4);
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, v, NOUT, HD, 1.f, Z.data(), HD, rs.jw.data(), HD, 1.f, L.data(), NOUT);
            }
            // The exact joint at (step st, after k drafted tokens), from the batch when the draft was there.
            uint32_t at = 0;
            auto logits = [&](uint32_t st, uint32_t k) -> float * {
                while (m && at < p.seen.size() && (p.seen[at].step < st || (p.seen[at].step == st && p.seen[at].n < k))) ++at;
                if (m && at < p.seen.size() && p.seen[at].step == st && p.seen[at].n == k) return L.data() + (size_t) at * NOUT;
                joint(rs, E + (size_t) st * HD, k ? rows.data() + (size_t) (k - 1) * HD : g.data(), z, l);
                ++frames;
                return l;
            };
            // Walk with the solved rows while the tokens chosen are the drafted ones: k of them so far.
            uint32_t k = m ? given : 0, t = BLANK, d = 0, here = 0;
            bool redone = false, off = false;
            while (step < T && !(m && more && k == m)) {
                float * lg = l;
                if (redone) joint(rs, E + (size_t) step * HD, alt.data(), z, l);
                else lg = logits(step, k);
                uint32_t ru;
                const float top = TdtCpu::max_at(lg, NTOK, t), dt = TdtCpu::max_at(lg + NTOK, NOUT - NTOK, d);
                if (k && !redone && res[k - 1] > 1e-3f) {  // closer than the solver's error: take that token's step exactly
                    lg[t] = -INFINITY;
                    float gap = top - TdtCpu::max_at(lg, NTOK, ru);
                    lg[t] = top;
                    for (uint32_t i = 0; i < NOUT - NTOK; ++i) if (i != d) gap = std::min(gap, dt - lg[NTOK + i]);
                    if (gap < guard * res[k - 1]) {
                        if (k > 1) state(k - 2, nxt.data());
                        exact(rs, k > 1 ? nxt.data() : cur.data(), p.tok[k - 1], redo, alt);
                        redone = true;
                        ++close;
                        continue;
                    }
                }
                here = step;
                advance(t, d, step, run);
                if (t == BLANK) continue;
                if (n < maxout) TdtCpu::emit<R>(lg, t, d, here, out + 1 + 6 * (size_t) n);
                ++n;
                if (!m) { exact(rs, cur.data(), t, nxt, g); cur.swap(nxt); continue; }
                if (k < m && p.tok[k] == t) { ++k; redone = false; continue; }
                off = true;
                break;
            }
            t0 = ms();
            ms_check += t0 - t1;
            if (step >= T) break;
            // The next draft starts after the k tokens confirmed: the corrected token, a few redrafted ones, then what
            // the solved rows choose along the old draft, so one call repairs every mistake seen so far.
            if (redone) { cur = redo; g = alt; }
            else if (k) { state(k - 1, nxt.data()); cur.swap(nxt); std::copy_n(rows.data() + (size_t) (k - 1) * HD, HD, g.data()); }
            q.clear();
            s = step;
            r = run;
            const float * from = cur.data();
            row = g.data();
            uint32_t j = k;   // tokens of the old draft consumed
            bool follow = false;
            given = off;
            for (;;) {
                if (!follow) {
                    lr.start(from);
                    if (off) { push(rs, q, t, here); row = drow.data(); }
                    follow = sketch(q, &p, j);
                    if (!follow) break;
                }
                follow = off = false;
                while (s < T && q.tok.size() < K) {
                    if (j == p.tok.size() && more) break;
                    const float * lg = logits(s, j);
                    pick(lg, t, d);
                    q.seen.push_back({ s, (uint32_t) q.tok.size() });
                    here = s;
                    advance(t, d, s, r);
                    if (t == BLANK) continue;
                    if (j == p.tok.size() || p.tok[j] != t) { off = true; break; }
                    q.tok.push_back(t);
                    q.at.push_back(here);
                    q.from.push_back((int32_t) j++);
                }
                if (s >= T || q.tok.size() >= K) { if (off && q.tok.size() < K) { state(j - 1, nxt.data()); lr.start(nxt.data()); push(rs, q, t, here); } break; }
                state(j - 1, nxt.data());
                from = nxt.data();
                row = rows.data() + (size_t) (j - 1) * HD;
            }
            std::swap(p, q);
        }
        out[0] = n;
    }

private:
    struct Seen { uint32_t step, n; };  // a joint on the path: frame, tokens before it
    struct Path {
        std::vector<uint32_t> tok, at;  // tokens and the frames they were chosen at
        std::vector<int32_t> from;      // the old draft's token each one repeats, or -1
        std::vector<Seen> seen;
        void clear() { tok.clear(); at.clear(); from.clear(); seen.clear(); }
    };
    std::vector<float> first, guess, rows, res, Z, L, Z0, S0, redo = std::vector<float>(SD);
    std::array<float, HD> drow{};

    static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    template <class R> void push(R & rs, Path & to, uint32_t t, uint32_t here) {
        const float * st = lr.step(rs.xrow(t), drow.data());
        memcpy(guess.data() + to.tok.size() * SD, st, SD * 4);
        to.tok.push_back(t);
        to.at.push_back(here);
        to.from.push_back(-1);
        ++drafted;
    }
    // Every frame's logits at the mean row.
    template <class R> void shortlist(const R & rs, const float * E, uint32_t T) {
        constexpr uint32_t NOUT = R::NOUT;
        Z0.resize((size_t) T * HD);
        S0.resize((size_t) T * NOUT);
        for (uint32_t i = 0; i < T; ++i) {
            for (uint32_t k = 0; k < HD; ++k) Z0[(size_t) i * HD + k] = std::max(E[(size_t) i * HD + k] + lr.mean_row[k], 0.f);
            memcpy(S0.data() + (size_t) i * NOUT, rs.jb.data(), NOUT * 4);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, NOUT, HD, 1.f, Z0.data(), HD, rs.jw.data(), HD, 1.f, S0.data(), NOUT);
    }
    // The draft's choice at frame s: a low-rank estimate of every token's logit, then the exact ones of those near its best.
    template <class R> void pick_short(const R & rs, const float * E, uint32_t s, const float * row, float * z, uint32_t & t, uint32_t & d) {
        constexpr uint32_t NOUT = R::NOUT, NTOK = R::NTOK;
        const float * e = E + (size_t) s * HD, * z0 = Z0.data() + (size_t) s * HD;
        float dz[HD], y[256], v[NOUT];
        for (uint32_t k = 0; k < HD; ++k) { z[k] = std::max(e[k] + row[k], 0.f); dz[k] = z[k] - z0[k]; }
        cblas_sgemv(CblasRowMajor, CblasNoTrans, lr.JR, HD, 1.f, lr.jb.data(), HD, dz, 1, 0.f, y, 1);
        memcpy(v, S0.data() + (size_t) s * NOUT, NTOK * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, NTOK, lr.JR, 1.f, lr.ja.data(), lr.JR, y, 1, 1.f, v, 1);
        uint32_t c[NTOK + 1], n = 0;
        const float lim = TdtCpu::max_at(v, NTOK, t) - band;
        for (uint32_t k = 0; k < NTOK; ++k) { c[n] = k; n += v[k] >= lim; }
        auto score = [&](uint32_t o) { return rs.jb[o] + dot(rs.jw.data() + (size_t) o * HD, z); };
        float best = -INFINITY, bd = -INFINITY;
        if (n > 1) for (uint32_t i = 0; i < n; ++i) { const float x = score(c[i]); if (x > best) { best = x; t = c[i]; } }
        for (uint32_t i = NTOK; i < NOUT; ++i) { const float x = score(i); if (x > bd) { bd = x; d = i - NTOK; } }
    }
    static float dot(const float * a, const float * b) {
        float s[32] = {};
        for (uint32_t k = 0; k < HD; k += 32) for (uint32_t i = 0; i < 32; ++i) s[i] += a[k + i] * b[k + i];
        float t = 0.f;
        for (float v : s) t += v;
        return t;
    }
    template <class R> static void joint(const R & rs, const float * e, const float * g, float * z, float * l) {
        for (uint32_t k = 0; k < HD; ++k) z[k] = std::max(e[k] + g[k], 0.f);
        memcpy(l, rs.jb.data(), R::NOUT * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, R::NOUT, HD, 1.f, rs.jw.data(), HD, z, 1, 1.f, l, 1);
    }
    template <class R> void exact(R & rs, const float * from, uint32_t t, std::vector<float> & to, std::vector<float> & g) {
        std::vector<float> o(SD);
        rs.step_batch(1, from, &t, o.data());
        rs.pred_batch(1, o.data(), g.data());
        to.swap(o);
        ++steps;
    }
};
