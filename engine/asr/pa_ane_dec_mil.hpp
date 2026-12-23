// Core ML graph for the TDT prediction net on K drafted tokens at once: each LSTM layer is solved by fixed-point
// iteration over all columns, so its weights are read once per iteration instead of once per token.
#pragma once

#include "pa_ane_mil.hpp"

namespace pa_ane {

struct DecoderConfig {
    uint32_t HD = 640;
    uint32_t K = 64;       // tokens (columns) per call
    uint32_t iters = 6;    // fixed-point iterations per layer
    uint32_t levels = 3;   // the cell recurrence is exact over 2^levels columns per iteration
    bool slices = false;   // shift columns by slice + concat instead of a depthwise conv
    bool forks = false;    // columns may follow any earlier one: adds start_in, keep_in and link_in
    WeightMode mode = WeightMode::Fp16;
    uint32_t SD() const { return 4 * HD; }  // state vector: h0 c0 h1 c1
};

// Inputs: emb_in [1,HD,1,K] token embeddings, guess_in [1,SD,1,K] estimated states after each token, root_in [1,SD,1,1]
// the state before the first. Outputs: row_out [1,HD,1,K] joint.pred rows, lstm_out [1,SD,1,K] states, step_out [1,2,1,K]
// each layer's largest change of h in its last iteration. Column k depends only on columns 0 .. k. With forks, start_in
// [1,1,1,K] is 1 where a column follows the root, keep_in [1,1,1,K] where it follows its left neighbour, and link_in
// [1,1,K,K] at (p, k) where it follows another column p.
inline bool build_decoder_mlpackage(const std::string & pkg_dir, const uint16_t * wptr,
                                    const std::map<std::string, uint32_t> & woff, const DecoderConfig & c) {
    auto W = [&](const std::string & n) -> const uint16_t * {
        auto it = woff.find(n);
        return it == woff.end() ? nullptr : wptr + it->second;
    };
    const std::string dp = "decoder.prediction.dec_rnn.lstm.";
    const uint16_t *wx0 = W(dp + "0.Wx"), *wh0 = W(dp + "0.Wh"), *b0 = W(dp + "0.bias");
    const uint16_t *wx1 = W(dp + "1.Wx"), *wh1 = W(dp + "1.Wh"), *b1 = W(dp + "1.bias");
    const uint16_t *pw = W("joint.pred.weight"), *pb = W("joint.pred.bias");
    if (!wx0 || !wh0 || !b0 || !wx1 || !wh1 || !b1 || !pw || !pb) return false;
    const uint32_t HD = c.HD, K = c.K, G4 = 4 * HD, SD = c.SD();
    if (!HD || !c.iters || c.levels > 4 || K <= (1u << c.levels)) return false;

    const std::string data_dir = pkg_dir + "/Data/com.apple.CoreML";
    if (!mkdir_p(data_dir + "/weights")) return false;
    MilBlobWriter blobs;
    if (!blobs.open(data_dir + "/weights/weight.bin")) return false;
    MilBuilder mb(blobs);

    using S = std::vector<int64_t>;
    const S hd = { 1, HD, 1, K }, g4 = { 1, G4, 1, K }, sv = { 1, SD, 1, K }, row = { 1, 1, 1, K };
    const uint16_t one = f32_to_f16(1.f);
    std::vector<uint16_t> first(K, 0u);
    first[0] = one;
    const std::string c_first = c.forks ? "start_in" : mb.c_blob_f16(first.data(), { 1, 1, 1, K });  // columns that follow the root
    std::vector<std::string> shifter(c.levels + 1);  // [i]: moves columns 2^i to the right, filling with zeros
    for (uint32_t i = 0; i <= c.levels; ++i) {
        const uint32_t d = 1u << i;
        if (c.slices) {
            shifter[i] = mb.c_blob_f16(std::vector<uint16_t>((size_t) HD * d, 0u).data(), { 1, HD, 1, d });
        } else {
            std::vector<uint16_t> w((size_t) HD * (d + 1), 0u);
            for (uint32_t r = 0; r < HD; ++r) w[(size_t) r * (d + 1)] = one;
            shifter[i] = mb.c_blob_f16(w.data(), { HD, 1, 1, d + 1 });
        }
    }
    auto shift = [&](const std::string & x, uint32_t i) {
        const int32_t d = 1 << i;
        if (!c.slices) return mb.op_conv2d(x, shifter[i], "", 1, 1, 0, 0, d, 0, (int32_t) HD, hd);
        const std::string s = mb.op_slice(x, { 0, 0, 0, 0 }, { 1, (int32_t) HD, 1, (int32_t) K - d }, { 1, HD, 1, (int64_t) K - d });
        return mb.op_concat(shifter[i], s, 3, hd);
    };
    auto add = [&](const std::string & a, const std::string & b, const S & s) { return mb.op_binary("add", a, b, s); };
    auto mul = [&](const std::string & a, const std::string & b, const S & s) { return mb.op_binary("mul", a, b, s); };
    auto project = [&](const std::string & x, const uint16_t * w, const uint16_t * b, uint32_t rows) {
        return mb.op_conv1x1(x, mb.c_weight_1x1(w, rows, HD, c.mode, 0, false), b ? mb.c_blob_f16(b, { rows }) : "", { 1, rows, 1, K });
    };

    const auto guess = mb.op_split("guess_in", 4, 1, hd), root = mb.op_split("root_in", 4, 1, { 1, HD, 1, 1 });
    std::vector<std::string> steps;
    // One layer: gates from the input projection x and the previous iterate's h, then c by doubling, then h.
    auto layer = [&](const std::string & x, const uint16_t * wh, std::string & h, std::string & cc, const std::string & h_root,
                     const std::string & c_root) {
        const std::string w = mb.c_weight_1x1(wh, G4, HD, c.mode, 0, false);
        const std::string hr = mul(h_root, c_first, hd), cr = mul(c_root, c_first, hd);
        for (uint32_t it = 0; it < c.iters; ++it) {
            std::string prev = add(shift(h, 0), hr, hd), cp = cr;
            if (c.forks) {  // h and c of the columns forked from, out of the previous iterate
                const S wide = { 1, 2 * HD, 1, K }, flat = { 1, 1, 2 * HD, K };
                const auto l = mb.op_split(mb.op_reshape(mb.op_matmul(mb.op_reshape(mb.op_concat(h, cc, 1, wide), flat), "link_in", false, false, flat), wide), 2, 1, hd);
                prev = add(add(mul(shift(h, 0), "keep_in", hd), l[0], hd), hr, hd);
                cp = add(l[1], cr, hd);
            }
            const auto g = mb.op_split(add(x, mb.op_conv1x1(prev, w, "", g4), g4), 4, 1, hd);  // i f g o
            std::string u = mul(mb.op_unary("sigmoid", g[0], hd), mb.op_unary("tanh", g[2], hd), hd);
            std::string f = mb.op_unary("sigmoid", g[1], hd);
            u = add(u, mul(f, cp, hd), hd);
            if (c.forks) f = mul(f, "keep_in", hd);  // nothing passes a chain's start
            for (uint32_t l = 0; l < c.levels; ++l) {  // u, f: the recurrence composed over the last 2^l columns
                const std::string us = shift(u, l), fs = shift(f, l);
                u = add(u, mul(f, us, hd), hd);
                f = mul(f, fs, hd);
            }
            cc = add(u, mul(f, shift(cc, c.levels), hd), hd);  // beyond them: the previous iterate
            const std::string hn = mul(mb.op_unary("sigmoid", g[3], hd), mb.op_unary("tanh", cc, hd), hd);
            if (it + 1 == c.iters) steps.push_back(mb.op_reduce_max(mb.op_unary("abs", mb.op_binary("sub", hn, h, hd), hd), 1, row));
            h = hn;
        }
    };
    std::string h0 = guess[0], c0 = guess[1], h1 = guess[2], c1 = guess[3];
    layer(project("emb_in", wx0, b0, G4), wh0, h0, c0, root[0], root[1]);
    layer(project(h0, wx1, b1, G4), wh1, h1, c1, root[2], root[3]);
    mb.op_conv2d(h1, mb.c_weight_1x1(pw, HD, HD, c.mode, 0, false), mb.c_blob_f16(pb, { HD }), 1, 1, 0, 0, 0, 0, 1, hd, "row_out");
    mb.op_concat({ h0, c0, h1, c1 }, 1, sv, "lstm_out");
    mb.op_concat(steps, 1, { 1, 2, 1, K }, "step_out");
    if (!blobs.close() || !mb.ok()) return false;
    std::vector<std::pair<std::string, S>> in = { { "emb_in", hd }, { "guess_in", sv }, { "root_in", { 1, SD, 1, 1 } } };
    if (c.forks) { in.push_back({ "start_in", row }); in.push_back({ "keep_in", row }); in.push_back({ "link_in", { 1, 1, K, K } }); }
    return write_mlpackage(pkg_dir, mb.finish(in,
                                              { { "row_out", hd }, { "lstm_out", sv }, { "step_out", { 1, 2, 1, K } } }, false));
}

}  // namespace pa_ane
