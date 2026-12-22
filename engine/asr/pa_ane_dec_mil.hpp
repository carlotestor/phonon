// Core ML graph that greedily decodes a block of K TDT tokens per call: joint, blank skipping, token choice and LSTM.
// Proposals only: TdtCpu::decode_blocks replays the walk with the exact joint and keeps what matches.
#pragma once

#include "pa_ane_mil.hpp"

namespace pa_ane {

struct DecoderConfig {
    uint32_t HD = 640, NTOK = 1024;  // NTOK without the blank, which follows the tokens; then ND durations
    uint32_t ND = 5;
    uint32_t K = 32;     // tokens per call
    uint32_t F = 64;     // frames per call
    uint32_t hops = 4;   // blank skips followed per token step
    WeightMode mode = WeightMode::Fp16;
    bool w4 = false;     // int4 LSTM weights (macOS 15+)
    uint32_t SV() const { return 5 * HD; }  // state vector: h0 c0 h1 c1, then the pred row
};

// One step of the `tok_out` output as a token id, -1 (emitted nothing) or -2 (unusable, as is every step after it).
inline int32_t tdt_block_token(float id, float cnt, uint32_t ntok, bool & bad) {
    if (!bad && cnt == 0.f) return -1;
    if (!bad && cnt == 1.f && id >= 1.f && id <= (float) ntok && id == floorf(id)) return (int32_t) id - 1;
    bad = true;
    return -2;
}

// Inputs: enc [1,HD,1,F] (joint.enc output, frame 0 = current step), lstm_in [1,5*HD,1,1].
// Outputs: lstm_out [1,5*HD,1,K] after each step, tok_out [1,2,1,K]: id + 1 (0 when the
// step emitted nothing) and how many tokens it picked; a count other than 0 or 1 is an FP16 tie, invalid from there on.
inline bool build_decoder_mlpackage(const std::string & pkg_dir, const uint16_t * wptr,
                                    const std::map<std::string, uint32_t> & woff, const DecoderConfig & c) {
    auto W = [&](const std::string & n) -> const uint16_t * {
        auto it = woff.find(n);
        return it == woff.end() ? nullptr : wptr + it->second;
    };
    const std::string dp = "decoder.prediction.dec_rnn.lstm.";
    const uint16_t *emb = W("decoder.prediction.embed.weight"), *wx0 = W(dp + "0.Wx"), *wh0 = W(dp + "0.Wh"), *b0 = W(dp + "0.bias");
    const uint16_t *wx1 = W(dp + "1.Wx"), *wh1 = W(dp + "1.Wh"), *b1 = W(dp + "1.bias");
    const uint16_t *pw = W("joint.pred.weight"), *pb = W("joint.pred.bias");
    const uint16_t *jw = W("joint.joint_net.2.weight"), *jb = W("joint.joint_net.2.bias");
    if (!emb || !wx0 || !wh0 || !b0 || !wx1 || !wh1 || !b1 || !pw || !pb || !jw || !jb) return false;
    const uint32_t HD = c.HD, V = c.NTOK, ND = c.ND, F = c.F, G4 = 4 * HD, NOUT = V + 1 + ND;
    if (!HD || !V || V > 2047 || !ND || !F || !c.K) return false;

    const std::string data_dir = pkg_dir + "/Data/com.apple.CoreML";
    if (!mkdir_p(data_dir + "/weights")) return false;
    MilBlobWriter blobs;
    if (!blobs.open(data_dir + "/weights/weight.bin")) return false;
    MilBuilder mb(blobs);
    mb.w4 = c.w4;

    // Layer 0's input projection of every token, [G4, V]: a one-hot token picks its column.
    std::vector<uint16_t> xt((size_t) G4 * V);
    {
        std::vector<float> e((size_t) V * HD), w((size_t) G4 * HD);
        for (size_t i = 0; i < e.size(); ++i) e[i] = f16_to_f32(emb[i]);
        for (size_t i = 0; i < w.size(); ++i) w[i] = f16_to_f32(wx0[i]);
        parallel_rows(G4, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const float b = f16_to_f32(b0[r]);
                for (uint32_t t = 0; t < V; ++t) {
                    const float * x = e.data() + (size_t) t * HD, * y = w.data() + r * HD;
                    float acc = 0.f;
                    for (uint32_t k = 0; k < HD; ++k) acc += x[k] * y[k];
                    xt[r * V + t] = f32_to_f16(acc + b);
                }
            }
        });
    }
    auto wt = [&](const uint16_t * p, int64_t r, int64_t k) { return mb.c_weight_1x1(p, r, k, c.mode, 0, false); };
    const std::string w_x0 = wt(xt.data(), G4, V), w_h0 = wt(wh0, G4, HD), w_x1 = wt(wx1, G4, HD), w_h1 = wt(wh1, G4, HD);
    const std::string w_p = wt(pw, HD, HD);
    mb.w4 = false;
    const std::string w_j = wt(jw, NOUT, HD);
    // Biases of the one-column convs are separate adds: Core ML's CPU backend fails on such a conv with a bias.
    const std::string c_b1 = mb.c_blob_f16(b1, { 1, G4, 1, 1 }), c_pb = mb.c_blob_f16(pb, { 1, HD, 1, 1 }), c_jb = mb.c_blob_f16(jb, { NOUT });

    // Frame shifts as one [1, ND, 1, ND] conv: a blank advances max(d, 1) frames, a token d.
    std::vector<uint16_t> sb((size_t) ND * ND, 0u), st(sb), ids((size_t) 2 * V, f32_to_f16(1.f));
    for (uint32_t d = 0; d < ND; ++d) {
        sb[(size_t) d * ND + ND - 1 - std::max(d, 1u)] = f32_to_f16(1.f);
        st[(size_t) d * ND + ND - 1 - d] = f32_to_f16(1.f);
    }
    for (uint32_t t = 0; t < V; ++t) ids[t] = f32_to_f16((float) (t + 1));
    const std::string c_sb = mb.c_blob_f16(sb.data(), { 1, ND, 1, ND }), c_st = mb.c_blob_f16(st.data(), { 1, ND, 1, ND });
    const std::string c_id = mb.c_blob_f16(ids.data(), { 2, V, 1, 1 });
    std::vector<uint16_t> p0(F, 0u);
    p0[0] = f32_to_f16(1.f);
    std::string p = mb.c_blob_f16(p0.data(), { 1, 1, 1, F });  // one-hot frame pointer; all zero once past the window

    using S = std::vector<int64_t>;
    const S row = { 1, 1, 1, F }, dur = { 1, ND, 1, F }, one = { 1, 1, 1, 1 }, hd = { 1, HD, 1, 1 }, g4 = { 1, G4, 1, 1 };
    const std::string c1 = mb.c_f16(1.f), big = mb.c_f16(1024.f), neg = mb.c_f16(-1024.f);
    auto chan = [&](const std::string & x, uint32_t a, uint32_t b, uint32_t w) {
        return mb.op_slice(x, { 0, (int32_t) a, 0, 0 }, { 1, (int32_t) b, 1, (int32_t) w }, { 1, (int64_t) b - a, 1, w });
    };
    // 1 where x equals its maximum m, else 0: distinct logits above 1 differ by at least 2^-10 in FP16.
    auto is_max = [&](const std::string & x, const std::string & m, const S & s) {
        const std::string d = mb.op_binary("mul", mb.op_binary("sub", x, m, s), big, s);
        return mb.op_unary("relu", mb.op_binary("add", d, c1, s), s);
    };
    auto shift = [&](const std::string & x, const std::string & w) {
        return mb.op_conv2d(x, w, "", 1, 1, 0, 0, (int32_t) ND - 1, 0, 1, row);
    };
    auto cell = [&](const std::string & gate, const std::string & c0, std::string & h, std::string & cn) {
        const auto g = mb.op_split(gate, 4, 1, hd);  // i f g o
        const std::string in = mb.op_binary("mul", mb.op_unary("sigmoid", g[0], hd), mb.op_unary("tanh", g[2], hd), hd);
        cn = mb.op_binary("add", mb.op_binary("mul", mb.op_unary("sigmoid", g[1], hd), c0, hd), in, hd);
        h = mb.op_binary("mul", mb.op_unary("sigmoid", g[3], hd), mb.op_unary("tanh", cn, hd), hd);
    };

    std::string s = "lstm_in";
    std::vector<std::string> states, toks;
    const S sv = { 1, c.SV(), 1, 1 };
    for (uint32_t k = 0; k < c.K; ++k) {
        const auto v = mb.op_split(s, 5, 1, hd);  // h0 c0 h1 c1 g
        const S lz = { 1, HD, 1, F };
        std::string l = mb.op_unary("relu", mb.op_binary("add", "enc", v[4], lz), lz);
        l = mb.op_conv1x1(l, w_j, c_jb, { 1, NOUT, 1, F });
        const std::string lt = chan(l, 0, V, F), lb = chan(l, V, V + 1, F), ld = chan(l, V + 1, NOUT, F);
        // tk = 1 where a token beats the blank: relu(1 - relu(1 - 1024 * relu(max - blank)))
        std::string df = mb.op_unary("relu", mb.op_binary("sub", mb.op_reduce_max(lt, 1, row), lb, row), row);
        const std::string bl = mb.op_unary("relu", mb.op_binary("add", mb.op_binary("mul", df, neg, row), c1, row), row);
        const std::string tk = mb.op_binary("sub", c1, bl, row);
        const std::string du = is_max(ld, mb.op_reduce_max(ld, 1, row), dur);
        const std::string dub = mb.op_binary("mul", du, bl, dur), dut = mb.op_binary("mul", du, tk, dur);
        for (uint32_t h = 0; h < c.hops; ++h)
            p = mb.op_binary("add", mb.op_binary("mul", p, tk, row), shift(mb.op_binary("mul", dub, p, dur), c_sb), row);
        // The logits at the pointer, whether it rests on a token, and that token as a one-hot.
        const std::string pt = mb.op_binary("mul", p, tk, row);
        const std::string live = mb.op_matmul(pt, tk, false, true, one);
        const std::string ls = mb.op_reshape(mb.op_matmul(mb.op_reshape(lt, { 1, 1, V, F }), pt, false, true, { 1, 1, V, 1 }), { 1, V, 1, 1 });
        std::string y = is_max(ls, mb.op_reduce_max(ls, 1, one), { 1, V, 1, 1 });
        y = mb.op_binary("mul", y, live, { 1, V, 1, 1 });
        toks.push_back(mb.op_conv1x1(y, c_id, "", { 1, 2, 1, 1 }));
        p = mb.op_binary("add", mb.op_binary("mul", p, bl, row), shift(mb.op_binary("mul", dut, p, dur), c_st), row);

        std::string h0, c0, h1, cc1;
        cell(mb.op_binary("add", mb.op_conv1x1(y, w_x0, "", g4), mb.op_conv1x1(v[0], w_h0, "", g4), g4), v[1], h0, c0);
        const std::string gx = mb.op_binary("add", mb.op_conv1x1(h0, w_x1, "", g4), c_b1, g4);
        cell(mb.op_binary("add", gx, mb.op_conv1x1(v[2], w_h1, "", g4), g4), v[3], h1, cc1);
        const std::string n = mb.op_concat({ h0, c0, h1, cc1, mb.op_binary("add", mb.op_conv1x1(h1, w_p, "", hd), c_pb, hd) }, 1, sv);
        const std::string stay = mb.op_binary("sub", c1, live, one);
        s = mb.op_binary("add", mb.op_binary("mul", n, live, sv), mb.op_binary("mul", s, stay, sv), sv);
        states.push_back(s);
    }
    mb.op_concat(states, 3, { 1, c.SV(), 1, c.K }, "lstm_out");
    mb.op_concat(toks, 3, { 1, 2, 1, c.K }, "tok_out");
    if (!blobs.close() || !mb.ok()) return false;
    return write_mlpackage(pkg_dir, mb.finish({ { "enc", { 1, HD, 1, F } }, { "lstm_in", sv } },
                                              { { "lstm_out", { 1, c.SV(), 1, c.K } }, { "tok_out", { 1, 2, 1, c.K } } }, c.w4));
}

}  // namespace pa_ane
