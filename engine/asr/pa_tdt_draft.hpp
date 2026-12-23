// Drafted TDT decoding: a low-rank copy of the prediction net drafts the tokens, another device computes the true states
// for all of them in one call, and the exact joint walks those states. A wrong token is corrected and the draft kept from
// where the two agree again, so the next call usually settles the rest. Two options widen a call: `segments` drafts parts
// of the window side by side, `forks` adds the runner-up's continuation wherever the draft was least sure.
#pragma once

#include "pa_tdt_cpu.hpp"

#include <array>
#include <chrono>
#include <functional>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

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
    bool own = false;  // plain vector loops instead of BLAS, whose matrix unit all cores of a cluster share

    // y = W x + beta y (beta 0 or 1), W [rows][cols]
    void mv(uint32_t rows, uint32_t cols, const float * W, const float * x, float beta, float * y) const {
        if (!own) { cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.f, W, cols, x, 1, beta, y, 1); return; }
        for (uint32_t r = 0; r < rows; ++r) {
            const float * w = W + (size_t) r * cols;
            float s = beta == 0.f ? 0.f : y[r];
            uint32_t c = 0;
#ifdef __ARM_NEON
            float32x4_t a[4] = { vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f), vdupq_n_f32(0.f) };
            for (; c + 16 <= cols; c += 16) for (uint32_t i = 0; i < 4; ++i) a[i] = vfmaq_f32(a[i], vld1q_f32(w + c + 4 * i), vld1q_f32(x + c + 4 * i));
            s += vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
#endif
            for (; c < cols; ++c) s += w[c] * x[c];
            y[r] = s;
        }
    }

    struct Cursor {  // one draft's position; cursors step independently on different threads
        std::vector<float> z0, z1, z;  // b01 h0, b2p h1, and layer 1's input
        std::array<float, SD> st{};
        std::array<float, G4> gate{};
    };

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
    }

    // Read the weights once, so the first steps find them in cache.
    float touch() const {
        float s = 0.f;
        for (const std::vector<float> * v : { &a0, &a12, &ap, &b01, &b2p, &ja, &jb }) for (size_t i = 0; i < v->size(); i += 16) s += (*v)[i];
        return s;
    }

    void start(Cursor & c, const float * state) const {
        c.z0.resize(2 * R);
        c.z1.resize(2 * R);
        c.z.resize(2 * R);
        memcpy(c.st.data(), state, SD * 4);
        mv(2 * R, HD, b01.data(), c.st.data(), 0.f, c.z0.data());
        mv(2 * R, HD, b2p.data(), c.st.data() + 2 * HD, 0.f, c.z1.data());
    }

    // The pred row at the cursor.
    void row(const Cursor & c, float * g) const {
        memcpy(g, kp.data(), HD * 4);
        mv(HD, R, ap.data(), c.z1.data() + R, 1.f, g);
    }

    // Advance by a token whose layer 0 input projection (bias included) is x.
    void step(Cursor & c, const float * x) const {
        float * gate = c.gate.data();
        for (uint32_t r = 0; r < G4; ++r) gate[r] = x[r] + k0[r];
        mv(G4, R, a0.data(), c.z0.data(), 1.f, gate);
        cell(gate, c.st.data(), c.st.data() + HD);
        mv(2 * R, HD, b01.data(), c.st.data(), 0.f, c.z0.data());
        memcpy(c.z.data(), c.z0.data() + R, R * 4);
        memcpy(c.z.data() + R, c.z1.data(), R * 4);
        memcpy(gate, k1.data(), G4 * 4);
        mv(G4, 2 * R, a12.data(), c.z.data(), 1.f, gate);
        cell(gate, c.st.data() + 2 * HD, c.st.data() + 3 * HD);
        mv(2 * R, HD, b2p.data(), c.st.data() + 2 * HD, 0.f, c.z1.data());
    }

private:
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

// One solve: n token columns. Column k follows column parent[k], or `root` [SD] when that is -1; chains of k, k + 1, ..
// are contiguous and a chain that starts elsewhere is a fork. Column k's estimate is column from[k] of the previous
// solve, or guess[k] [SD] when from[k] < 0.
struct TdtSolve {
    uint32_t n;
    const uint32_t * tok;
    const float * root;
    const float * const * guess;
    const int32_t * from, * parent;
};

struct TdtDrafted {
    static constexpr uint32_t HD = 640, SD = 4 * HD;
    // Fills rows [n][HD] and step [n] (the solver's last change); state(k, out [SD]) reads column k's state.
    std::function<bool(const TdtSolve &, float * rows, float * step)> solve;
    std::function<void(uint32_t k, float * out)> state;
    // Runs f(0 .. n - 1), side by side where the platform can.
    std::function<void(uint32_t n, const std::function<void(uint32_t)> & f)> parallel =
        [](uint32_t n, const std::function<void(uint32_t)> & f) { for (uint32_t i = 0; i < n; ++i) f(i); };
    uint32_t K = 0;         // most tokens per solve
    uint32_t segments = 1;  // parts of the window drafted side by side
    uint32_t forks = 0;     // most alternatives per solve
    float unsure = 2.5f;    // a choice this close to its runner-up may fork
    uint32_t tail = 5;      // drafts this short are stepped exactly on the CPU instead
    uint32_t limit = 4;     // solves per window; speech no draft can follow (spelled letters) ends on exact CPU steps
    float band = 4.f;       // tokens this close to the best estimated logit are scored exactly
    float guard = 1.f;      // decisions closer than this many times the solver's last change are redone exactly
    TdtDrafter lr;
    // Of the last decode. longest: tokens drafted one after another, the rest being on other threads; taken: forks followed.
    uint32_t calls = 0, drafted = 0, longest = 0, forked = 0, taken = 0, columns = 0, steps = 0, close = 0, frames = 0;
    double ms_draft = 0, ms_solve = 0, ms_check = 0, ms_fork = 0;  // ms_fork: the part of ms_draft spent on alternatives

    // TdtCpu::decode's walk and output, with the states solved in blocks.
    template <class R> void decode(R & rs, const float * E, uint32_t T, uint32_t maxout, uint32_t max_symbols, uint32_t * out) {
        constexpr uint32_t NOUT = R::NOUT, NTOK = R::NTOK, BLANK = R::BLANK;
        calls = drafted = longest = forked = taken = columns = steps = close = frames = 0;
        ms_draft = ms_solve = ms_check = ms_fork = 0;
        double t0 = ms();
        maxsym = max_symbols;
        rows.resize((size_t) K * HD);
        res.resize(K);
        lanes.resize(std::max(segments, std::max(2 * forks, 1u)));
        std::vector<float> cur(SD), nxt(SD), g(HD), alt(HD);  // the state before column 0 and its row; alt: a recomputed row
        if (first.empty()) {
            first.resize(SD + HD);
            rs.first_step(first.data());
            rs.pred_batch(1, first.data(), first.data() + SD);
        }
        std::copy(first.begin(), first.begin() + SD, cur.begin());
        std::copy(first.begin() + SD, first.end(), g.begin());
        shortlist(rs, E, T);
        float z[HD], l[NOUT];
        uint32_t n = 0, step = 0, run = 0;
        auto pick = [&](const float * lg, uint32_t & t, uint32_t & d) {
            TdtCpu::max_at(lg, NTOK, t);
            TdtCpu::max_at(lg + NTOK, NOUT - NTOK, d);
        };
        Path p, q;  // the draft being checked, the next one
        bool more = first_draft(rs, E, T, cur.data(), g.data(), p);
        std::vector<Path> alts;
        uint32_t given = 0;  // leading tokens of the draft already written out (the corrected one)
        while (step < T) {
            uint32_t m = (uint32_t) p.tok.size();
            if ((!more && m <= tail) || calls >= limit + T / 256) m = 0;
            alts.clear();
            if (m && forks) {
                const double tf = ms();
                fork(rs, E, T, cur.data(), p, alts);
                ms_fork += ms() - tf;
            }
            double t1 = ms();
            ms_draft += t1 - t0;
            if (m) {
                ++calls;
                if (!solve_paths(cur.data(), p, alts)) m = 0;
                const double t2 = ms();
                ms_solve += t2 - t1;
                t1 = t2;
            }
            if (!m && given) { exact(rs, cur.data(), p.tok[0], nxt, g); cur.swap(nxt); }
            if (m) score(rs, E, p, 0, g.data());
            const float * rw = rows.data();
            auto row_at = [&](uint32_t k) { return k ? rw + (size_t) p.col[k - 1] * HD : g.data(); };
            // The exact joint at (step st, after k drafted tokens), from the batch when the draft was there.
            uint32_t at = 0;
            auto logits = [&](uint32_t st, uint32_t k) -> float * {
                while (m && at < p.seen.size() && (p.seen[at].step < st || (p.seen[at].step == st && p.seen[at].n < k))) ++at;
                if (m && at < p.seen.size() && at >= scored && p.seen[at].step == st && p.seen[at].n == k) return L.data() + (size_t) (at - scored) * NOUT;
                joint(rs, E + (size_t) st * HD, row_at(k), z, l);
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
                const float err = m && k ? res[p.col[k - 1]] : 0.f;
                if (k && !redone && err > 1e-3f) {  // closer than the solver's error: take that token's step exactly
                    lg[t] = -INFINITY;
                    float gap = top - TdtCpu::max_at(lg, NTOK, ru);
                    lg[t] = top;
                    for (uint32_t i = 0; i < NOUT - NTOK; ++i) if (i != d) gap = std::min(gap, dt - lg[NTOK + i]);
                    if (gap < guard * err) {
                        if (k > 1) state(p.col[k - 2], nxt.data());
                        exact(rs, k > 1 ? nxt.data() : cur.data(), p.tok[k - 1], redo, alt);
                        redone = true;
                        ++close;
                        continue;
                    }
                }
                here = step;
                advance<R>(t, d, step, run);
                if (t == BLANK) continue;
                if (n < maxout) TdtCpu::emit<R>(lg, t, d, here, out + 1 + 6 * (size_t) n);
                ++n;
                if (!m) { exact(rs, cur.data(), t, nxt, g); cur.swap(nxt); continue; }
                if (k < m && p.tok[k] == t) { ++k; redone = false; continue; }
                Path * hop = nullptr;
                for (Path & a : alts) if (a.shared == k && a.tok[k] == t) { hop = &a; break; }
                if (hop) {  // the runner-up was right: go on along its columns
                    std::swap(p, *hop);
                    alts.clear();
                    m = (uint32_t) p.tok.size();
                    more = p.open;
                    uint32_t i = 0;
                    while (i < p.seen.size() && p.seen[i].n <= k) ++i;
                    score(rs, E, p, i, g.data());
                    at = 0;
                    ++k;
                    ++taken;
                    redone = false;
                    continue;
                }
                off = true;
                break;
            }
            t0 = ms();
            ms_check += t0 - t1;
            if (step >= T) break;
            // The next draft starts after the k tokens confirmed: the corrected token, a few redrafted ones, then what
            // the solved rows choose along the old draft, so one call repairs every mistake seen so far.
            if (redone) { cur = redo; g = alt; }
            else if (k) { state(p.col[k - 1], nxt.data()); std::copy_n(row_at(k), HD, g.data()); cur.swap(nxt); }
            q.clear();
            for (Lane & x : lanes) x.used = 0;  // the solver holds every state from here on
            Lane & ln = lanes[0];
            const uint32_t before = drafted;
            uint32_t s = step, r = run, j = k;  // j: tokens of the old draft consumed
            const float * from = cur.data();
            const float * row = g.data();
            bool follow = false;
            given = off;
            for (;;) {
                if (!follow) {
                    lr.start(ln.c, from);
                    memcpy(ln.row.data(), row, HD * 4);
                    if (off) push(rs, ln, q, t, here);
                    follow = sketch(rs, E, ln, q, &p, j, s, r, T, K);
                    if (!follow) break;
                }
                follow = off = false;
                while (s < T && q.tok.size() < K) {
                    if (j == p.tok.size() && more) break;
                    const float * lg = logits(s, j);
                    pick(lg, t, d);
                    q.seen.push_back({ s, (uint32_t) q.tok.size(), r, BLANK, d, INFINITY });
                    here = s;
                    advance<R>(t, d, s, r);
                    if (t == BLANK) continue;
                    if (j == p.tok.size() || p.tok[j] != t) { off = true; break; }
                    q.tok.push_back(t);
                    q.at.push_back(here);
                    q.guess.push_back(nullptr);
                    q.from.push_back(p.col[j++]);
                }
                if (s >= T || q.tok.size() >= K) {
                    if (off && q.tok.size() < K) { state(p.col[j - 1], nxt.data()); lr.start(ln.c, nxt.data()); push(rs, ln, q, t, here); }
                    break;
                }
                if (j) state(p.col[j - 1], nxt.data());
                from = j ? nxt.data() : cur.data();
                row = row_at(j);
            }
            longest += drafted - before;
            more = s < T;
            std::swap(p, q);
        }
        out[0] = n;
    }

private:
    struct Seen { uint32_t step, n, run, alt, d; float gap; };  // a joint on the path: frame, tokens before it, the runner-up
    struct Path {
        std::vector<uint32_t> tok, at;      // tokens and the frames they were chosen at
        std::vector<int32_t> from, col;     // the last solve's column each one repeats, or -1; its column in this one
        std::vector<const float *> guess;   // the drafted state after it, when from < 0
        std::vector<Seen> seen;
        uint32_t shared = 0;                // an alternative's leading tokens that are the main draft's
        bool open = false;                  // ends before the window does
        void clear() { tok.clear(); at.clear(); from.clear(); col.clear(); guess.clear(); seen.clear(); shared = 0; open = false; }
        void cut(uint32_t n) { tok.resize(n); at.resize(n); from.resize(n); guess.resize(n); }
        void take(const Path & o, uint32_t k) { tok.push_back(o.tok[k]); at.push_back(o.at[k]); from.push_back(o.from[k]); guess.push_back(o.guess[k]); }
    };
    struct Lane {  // what one drafting thread writes
        TdtDrafter::Cursor c;
        std::array<float, HD> row{};
        std::vector<float> store;  // drafted states, never moved while a path points at them
        size_t used = 0;
        uint32_t count = 0;
        Path path;
        bool open = false;
    };
    static constexpr uint32_t LEAD = 25, GUESSED = 13, OVER = 8;  // frames a segment starts early, of them on context-free tokens; run past its end
    std::vector<Lane> lanes;
    std::vector<float> first, rows, res, Z, L, Z0, S0, redo = std::vector<float>(SD);
    std::vector<uint32_t> top0;  // each frame's token at the mean row
    std::vector<uint32_t> ctok;
    std::vector<int32_t> cfrom, cparent;
    std::vector<const float *> cguess;
    size_t scored = 0;           // the first entry of p.seen that L covers
    uint32_t maxsym = 10;

    static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    template <class R> void advance(uint32_t t, uint32_t d, uint32_t & s, uint32_t & r) const {
        if (t == R::BLANK) { s += std::max(d, 1u); r = 0; return; }
        s += d;
        if (d != 0) r = 0;
        else if (++r >= maxsym) { ++s; r = 0; }
    }
    template <class R> void push(R & rs, Lane & ln, Path & to, uint32_t t, uint32_t here, bool count = true) {
        lr.step(ln.c, rs.xrow(t));
        lr.row(ln.c, ln.row.data());
        const size_t need = (size_t) (2 * K + 64) * SD;
        if (ln.store.size() < need) ln.store.resize(need);
        float * o = ln.store.data() + ln.used;
        ln.used += SD;
        memcpy(o, ln.c.st.data(), SD * 4);
        to.tok.push_back(t);
        to.at.push_back(here);
        to.from.push_back(-1);
        to.guess.push_back(o);
        if (count) ++drafted;
    }
    // Draft on from (s, r) at the lane's cursor up to frame `end`. True once a token repeats one of `old` at the same
    // frame (k: tokens of it then consumed).
    template <class R> bool sketch(R & rs, const float * E, Lane & ln, Path & to, const Path * old, uint32_t & k, uint32_t & s, uint32_t & r,
                                   uint32_t end, uint32_t cap, bool count = true) {
        while (s < end && to.tok.size() < cap) {
            Seen v{ s, (uint32_t) to.tok.size(), r, 0, 0, 0.f };
            uint32_t t;
            pick_short(rs, E, s, ln.row.data(), t, v);
            to.seen.push_back(v);
            const uint32_t here = s;
            advance<R>(t, v.d, s, r);
            if (t == R::BLANK) continue;
            push(rs, ln, to, t, here, count);
            if (!count) ++ln.count;
            if (!old) continue;
            while (k < old->tok.size() && old->at[k] < here) ++k;
            uint32_t j = k;
            while (j < old->tok.size() && old->at[j] == here && old->tok[j] != t) ++j;
            if (j == old->tok.size() || old->at[j] != here) continue;
            k = j + 1;
            return true;
        }
        return false;
    }

    // The window's first draft, in `segments` parts. A later part starts LEAD frames early from the empty state, takes
    // the first GUESSED frames' tokens from the mean row as its history, and is joined where both parts visit a frame.
    // Returns whether the window goes on past it.
    template <class R> bool first_draft(R & rs, const float * E, uint32_t T, const float * state0, const float * row0, Path & p) {
        const uint32_t P = std::max(1u, std::min(segments, T / 32));
        std::vector<uint32_t> cut(P + 1, 0);
        cut[P] = T;
        for (uint32_t i = 1; i < P; ++i) {  // the middle of the longest context-free silence nearby
            const uint32_t want = i * T / P;
            float best = -INFINITY;
            for (uint32_t a = want - 8, b; a < want + 8; a = b) {
                for (b = a; b < want + 8 && top0[b] == R::BLANK; ++b) {}
                if (b == a) { ++b; continue; }
                const uint32_t mid = (a + b) / 2;
                const float v = (float) (b - a) - 0.25f * (float) (mid > want ? mid - want : want - mid);
                if (v > best) { best = v; cut[i] = mid; }
            }
            if (best == -INFINITY) cut[i] = want;
        }
        parallel(P, [&](uint32_t i) {
            Lane & ln = lanes[i];
            ln.used = ln.count = 0;
            ln.path.clear();
            lr.start(ln.c, state0);
            memcpy(ln.row.data(), row0, HD * 4);
            uint32_t s = 0, r = 0, none = 0;
            if (i) {
                uint32_t last = R::BLANK;
                for (s = cut[i] - std::min(cut[i], LEAD); s + LEAD - GUESSED < cut[i]; ) {
                    const uint32_t t = top0[s], d = dur0(rs, s);
                    if (t != R::BLANK && t != last) { lr.step(ln.c, rs.xrow(t)); ++ln.count; }
                    last = t;
                    s += std::max(d, 1u);
                }
                lr.row(ln.c, ln.row.data());
            }
            sketch(rs, E, ln, ln.path, nullptr, none, s, r, i + 1 < P ? std::min(T, cut[i + 1] + OVER) : T, K + 64, false);
            ln.open = s < T && i + 1 == P;
        });
        p.clear();
        uint32_t most = 0, lead = 0;  // lead: the entry of lane i's path that follows what is joined so far
        for (uint32_t i = 0; i < P; ++i) {
            const Path & a = lanes[i].path;
            drafted += lanes[i].count;
            most = std::max(most, lanes[i].count);
            size_t end = a.seen.size(), next = 0;
            uint32_t upto = (uint32_t) a.tok.size();
            if (i + 1 < P) {  // the first frame at or past the cut that both visit, else the cut
                const Path & b = lanes[i + 1].path;
                size_t x = lead, y = 0;
                while (x < a.seen.size() && a.seen[x].step < cut[i + 1]) ++x;
                while (y < b.seen.size() && b.seen[y].step < cut[i + 1]) ++y;
                end = x;
                next = y;
                while (x < a.seen.size() && y < b.seen.size()) {
                    if (a.seen[x].step == b.seen[y].step) { end = x; next = y; break; }
                    if (a.seen[x].step < b.seen[y].step) ++x; else ++y;
                }
                if (end < a.seen.size()) upto = a.seen[end].n;
            }
            const uint32_t n0 = lead < a.seen.size() ? a.seen[lead].n : (uint32_t) a.tok.size(), base = (uint32_t) p.tok.size();
            for (size_t e = lead; e < end; ++e) { p.seen.push_back(a.seen[e]); p.seen.back().n += base - n0; }
            for (uint32_t k = n0; k < upto; ++k) p.take(a, k);
            lead = (uint32_t) next;
        }
        longest += most;
        bool open = lanes[P - 1].open;
        if (p.tok.size() > K) {
            p.cut(K);
            while (!p.seen.empty() && p.seen.back().n >= K) p.seen.pop_back();
            open = true;
        }
        return open;
    }

    // Alternatives at the draft's least certain choices: the runner-up there, redrafted until it meets the draft again,
    // then the draft's own tokens to its end.
    template <class R> void fork(R & rs, const float * E, uint32_t T, const float * root, const Path & p, std::vector<Path> & alts) {
        const uint32_t m = (uint32_t) p.tok.size();
        std::vector<const Seen *> at;
        for (const Seen & v : p.seen) if (v.gap < unsure && v.n < m && v.alt != p.tok[v.n]) at.push_back(&v);  // the same token elsewhere is no alternative
        std::sort(at.begin(), at.end(), [](const Seen * a, const Seen * b) { return a->gap < b->gap; });
        if (at.size() > 2 * forks) at.resize(2 * forks);  // some redraft to the same token and drop out
        if (at.empty()) return;
        std::vector<std::vector<float>> roots(at.size());  // read before the threads start: state() is the solver's
        for (size_t i = 0; i < at.size(); ++i) {
            const uint32_t k = at[i]->n;
            if (k && p.from[k - 1] >= 0) { roots[i].resize(SD); state((uint32_t) p.from[k - 1], roots[i].data()); }
        }
        parallel((uint32_t) at.size(), [&](uint32_t i) {
            Lane & ln = lanes[i];
            const Seen & v = *at[i];
            Path & a = ln.path;
            ln.count = 0;
            a.clear();
            a.shared = v.n;
            a.open = true;
            lr.start(ln.c, v.n == 0 ? root : roots[i].empty() ? p.guess[v.n - 1] : roots[i].data());
            lr.row(ln.c, ln.row.data());
            uint32_t s = v.step, r = v.run, j = v.n;
            const uint32_t here = s, cap = std::min(m - v.n + 8, K);
            advance<R>(v.alt, v.d, s, r);
            if (v.alt != R::BLANK) { push(rs, ln, a, v.alt, here, false); ++ln.count; }
            if (a.tok.empty() && s < T) {
                uint32_t none = 0;
                while (s < T && a.tok.empty()) sketch(rs, E, ln, a, nullptr, none, s, r, s + 1, cap, false);
                if (!a.tok.empty() && a.tok[0] == p.tok[v.n]) return;
            }
            if (sketch(rs, E, ln, a, &p, j, s, r, T, cap, false)) {
                size_t e = 0;
                while (e < p.seen.size() && p.seen[e].n < j) ++e;
                const int32_t shift = (int32_t) a.tok.size() - (int32_t) j;
                for (; e < p.seen.size(); ++e) { a.seen.push_back(p.seen[e]); a.seen.back().n = (uint32_t) ((int32_t) a.seen.back().n + shift); }
                for (; j < m; ++j) a.take(p, j);
                a.open = p.open;
            } else if (s >= T) {
                a.open = false;
            }
        });
        uint32_t most = 0, room = K - m;
        for (size_t i = 0; i < at.size(); ++i) {
            const Path & a = lanes[i].path;
            const uint32_t k = a.shared, own = (uint32_t) a.tok.size();
            drafted += lanes[i].count;
            most = std::max(most, lanes[i].count);
            bool dup = !own || own > room || p.tok[k] == a.tok[0] || alts.size() == forks;
            for (const Path & o : alts) dup = dup || (o.shared == k && o.tok[k] == a.tok[0]);
            if (dup) continue;
            room -= own;
            Path f;  // the whole sequence: the shared tokens, then its own
            f.shared = k;
            f.open = a.open;
            for (uint32_t x = 0; x < k; ++x) f.take(p, x);
            for (const Seen & v : p.seen) { if (&v == at[i]) break; f.seen.push_back(v); }
            f.seen.push_back(*at[i]);
            for (const Seen & v : a.seen) { f.seen.push_back(v); f.seen.back().n += k; }
            for (uint32_t x = 0; x < own; ++x) f.take(a, x);
            alts.push_back(std::move(f));
            ++forked;
        }
        longest += most;
    }

    bool solve_paths(const float * root, Path & p, std::vector<Path> & alts) {
        ctok.clear();
        cfrom.clear();
        cparent.clear();
        cguess.clear();
        auto add = [&](Path & a, const Path * main) {
            const uint32_t k0 = main ? a.shared : 0;
            a.col.clear();
            for (uint32_t k = 0; k < k0; ++k) a.col.push_back(main->col[k]);
            for (uint32_t k = k0; k < a.tok.size(); ++k) {
                cparent.push_back(k ? a.col[k - 1] : -1);
                a.col.push_back((int32_t) ctok.size());
                ctok.push_back(a.tok[k]);
                cfrom.push_back(a.from[k]);
                cguess.push_back(a.guess[k]);
            }
        };
        add(p, nullptr);
        for (Path & a : alts) add(a, &p);
        columns += (uint32_t) ctok.size();
        return solve(TdtSolve{ (uint32_t) ctok.size(), ctok.data(), root, cguess.data(), cfrom.data(), cparent.data() }, rows.data(), res.data());
    }

    // The joint for the (frame, row) pairs the path visited from entry `from` on, as one product.
    template <class R> void score(const R & rs, const float * E, const Path & p, size_t from, const float * g) {
        constexpr uint32_t NOUT = R::NOUT;
        const uint32_t v = (uint32_t) (p.seen.size() - from);
        scored = from;
        if (!v) return;
        Z.resize((size_t) v * HD);
        L.resize((size_t) v * NOUT);
        for (uint32_t i = 0; i < v; ++i) {
            const Seen & e = p.seen[from + i];
            const float * er = E + (size_t) e.step * HD, * gr = e.n ? rows.data() + (size_t) p.col[e.n - 1] * HD : g;
            float * o = Z.data() + (size_t) i * HD;
            for (uint32_t k = 0; k < HD; ++k) o[k] = std::max(er[k] + gr[k], 0.f);
            memcpy(L.data() + (size_t) i * NOUT, rs.jb.data(), NOUT * 4);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, v, NOUT, HD, 1.f, Z.data(), HD, rs.jw.data(), HD, 1.f, L.data(), NOUT);
    }

    // Every frame's logits at the mean row.
    template <class R> void shortlist(const R & rs, const float * E, uint32_t T) {
        constexpr uint32_t NOUT = R::NOUT;
        Z0.resize((size_t) T * HD);
        S0.resize((size_t) T * NOUT);
        top0.resize(T);
        for (uint32_t i = 0; i < T; ++i) {
            for (uint32_t k = 0; k < HD; ++k) Z0[(size_t) i * HD + k] = std::max(E[(size_t) i * HD + k] + lr.mean_row[k], 0.f);
            memcpy(S0.data() + (size_t) i * NOUT, rs.jb.data(), NOUT * 4);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, NOUT, HD, 1.f, Z0.data(), HD, rs.jw.data(), HD, 1.f, S0.data(), NOUT);
        if (segments > 1) for (uint32_t i = 0; i < T; ++i) TdtCpu::max_at(S0.data() + (size_t) i * NOUT, R::NTOK, top0[i]);
    }
    template <class R> uint32_t dur0(const R &, uint32_t s) const {
        uint32_t d;
        TdtCpu::max_at(S0.data() + (size_t) s * R::NOUT + R::NTOK, R::NOUT - R::NTOK, d);
        return d;
    }
    // The draft's choice at frame v.step and its runner-up: a low-rank estimate of every token's logit, then the exact
    // ones of those near its best.
    template <class R> void pick_short(const R & rs, const float * E, uint32_t s, const float * row, uint32_t & t, Seen & o) const {
        constexpr uint32_t NOUT = R::NOUT, NTOK = R::NTOK;
        const float * e = E + (size_t) s * HD, * z0 = Z0.data() + (size_t) s * HD;
        float z[HD], dz[HD], y[256], v[NOUT];
        for (uint32_t k = 0; k < HD; ++k) { z[k] = std::max(e[k] + row[k], 0.f); dz[k] = z[k] - z0[k]; }
        lr.mv(lr.JR, HD, lr.jb.data(), dz, 0.f, y);
        memcpy(v, S0.data() + (size_t) s * NOUT, NTOK * 4);
        lr.mv(NTOK, lr.JR, lr.ja.data(), y, 1.f, v);
        uint32_t c[NTOK + 1], n = 0;
        const float lim = TdtCpu::max_at(v, NTOK, t) - band;
        for (uint32_t k = 0; k < NTOK; ++k) { c[n] = k; n += v[k] >= lim; }
        auto score = [&](uint32_t i) { return rs.jb[i] + dot(rs.jw.data() + (size_t) i * HD, z); };
        float best = -INFINITY, second = -INFINITY, bd = -INFINITY;
        if (n > 1) for (uint32_t i = 0; i < n; ++i) {
            const float x = score(c[i]);
            if (x > best) { second = best; o.alt = i ? t : R::BLANK; best = x; t = c[i]; }
            else if (x > second) { second = x; o.alt = c[i]; }
        }
        o.gap = second == -INFINITY ? INFINITY : best - second;
        for (uint32_t i = NTOK; i < NOUT; ++i) { const float x = score(i); if (x > bd) { bd = x; o.d = i - NTOK; } }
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
