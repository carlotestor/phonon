// Core ML runtime for the prediction-net solver (pa_ane_dec_mil.hpp): PA_DECODE=ane.
// PA_ANE_DEC=K[+K..],iterations,levels,fp16|int8,conv|slice,rank sets its shape; PA_ANE_DEC_WAKE=0 drops the wake-up call.
#pragma once

#ifdef __APPLE__

#include "pa_ane.hpp"
#include "pa_ane_dec_mil.hpp"
#include "pa_tdt_draft.hpp"

#include <memory>

namespace pa_ane {

class AneDecoder {
public:
    bool ready() const { return !nets_.empty(); }
    uint32_t K() const { return nets_.back()->K; }
    uint32_t rank() const { return rank_; }
    const std::string & label() const { return label_; }

    bool init(const std::string & wpath, const void * wptr, size_t wsize, const std::map<std::string, uint32_t> & woff, bool forks) {
        cfg_.forks = forks;
        char ks[64] = "32+64+96+128", mode[16] = "fp16", shift[16] = "conv";
        if (const char * e = getenv("PA_ANE_DEC")) {
            if (sscanf(e, "%63[0-9+],%u,%u,%15[a-z0-9],%15[a-z],%u", ks, &cfg_.iters, &cfg_.levels, mode, shift, &rank_) != 6 || rank_ < 8 || rank_ > 256) {
                fprintf(stderr, "pa ane: PA_ANE_DEC wants K[+K..],iterations,levels,fp16|int8,conv|slice,rank\n");
                return false;
            }
        }
        cfg_.mode = strcmp(mode, "int8") ? WeightMode::Fp16 : WeightMode::Int8;
        cfg_.slices = !strcmp(shift, "slice");
        label_ = std::string(ks) + "," + std::to_string(cfg_.iters) + "," + std::to_string(cfg_.levels) + "," + mode + "," + shift + "," + std::to_string(rank_);
        emb_ = (const uint16_t *) wptr + woff.at("decoder.prediction.embed.weight");
        wake_ = parse_bool_env(getenv("PA_ANE_DEC_WAKE"), true);
        queue_ = dispatch_queue_create("phonon.ane.decoder", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        std::vector<uint32_t> sizes;
        for (const char * p = ks; *p; ) {
            char * end;
            sizes.push_back((uint32_t) strtoul(p, &end, 10));
            p = *end == '+' ? end + 1 : end;
            if (p == end && *p) return false;
        }
        for (uint32_t k : sizes) if (k < 32 || k > 512 || k % 32) {  // whole 64-byte rows, whole 4 x 4 tiles
            fprintf(stderr, "pa ane: PA_ANE_DEC block sizes are multiples of 32 up to 512\n");
            return false;
        }
        std::sort(sizes.begin(), sizes.end());
        for (uint32_t k : sizes) {
            cfg_.K = k;
            char tail[160];
            snprintf(tail, sizeof tail, ".ane.dec4%s-%s-%s-k%u-i%u-l%u.%s.%016llx.%s.mlmodelc", forks ? "f" : "", mode, shift, k, cfg_.iters, cfg_.levels,
                     kAneCacheVersion, (unsigned long long) AneEncoder::compute_weight_fp(wptr, wsize),
                     AneEncoder::macos_version_string(NSProcessInfo.processInfo.operatingSystemVersion).c_str());
            const std::string path = wpath + tail;
            @autoreleasepool {
                if ((!AneEncoder::is_valid_mlmodelc(path) && !compile(path, (const uint16_t *) wptr, woff)) || !load(path)) {
                    nets_.clear();
                    return false;
                }
            }
            if (parse_bool_env(getenv("PA_ANE_PLAN"), false)) AneEncoder::print_compute_plan(path);
        }
        return true;
    }

    // Start one call on stale inputs, so the Neural Engine is powered when solve() follows within some tens of ms.
    void wake() {
        if (!ready() || !wake_) return;
        dispatch_async(queue_, ^{ if (!nets_.empty()) predict(*nets_[last_]); });
    }

    // TdtDrafted::solve
    bool solve(const TdtSolve & q, float * rows, float * step) {
        __block bool ok = false;
        const TdtSolve * p = &q;
        dispatch_sync(queue_, ^{ ok = solve_now(*p, rows, step); });
        return ok;
    }

    // TdtDrafted::state: the solved state after token k of the last solve.
    void state(uint32_t k, float * out) const {
        MLMultiArray * S = states_;
        const uint32_t SD = cfg_.SD();
        [S getBytesWithHandler:^(const void * ptr, NSInteger) {
            const size_t cs = S.strides[1].unsignedLongValue, ks = S.strides[3].unsignedLongValue;
            const _Float16 * s = (const _Float16 *) ptr + k * ks;
            for (uint32_t c = 0; c < SD; ++c) out[c] = s[c * cs];
        }];
    }

private:
    struct Net {
        uint32_t K = 0;
        MLModel * model = nil;
        MLMultiArray * emb = nil, * guess = nil, * root = nil, * start = nil, * keep = nil, * link = nil;
        MLDictionaryFeatureProvider * in = nil;
        MLPredictionOptions * opts = nil;
    };

    static float32x4_t load4(const float * p) { return vld1q_f32(p); }
    static float32x4_t load4(const uint16_t * p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
    static void store4(float * p, float32x4_t v) { vst1q_f32(p, v); }
    static void store4(uint16_t * p, float32x4_t v) { vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(v))); }
    // dst[c][r] = src row r, element c, over [rows][cols]. Both sides need room for whole 4 x 4 tiles (cols % 4 == 0).
    template <class A, class B, class Row> static void transpose(Row src, uint32_t rows, uint32_t cols, B * dst, size_t stride) {
        alignas(16) static const A zero[4] = {};
        for (uint32_t r = 0; r < rows; r += 4) {
            const A * p[4];
            for (uint32_t i = 0; i < 4; ++i) p[i] = r + i < rows ? src(r + i) : nullptr;
            if (!p[0] && !p[1] && !p[2] && !p[3]) continue;
            for (uint32_t c = 0; c < cols; c += 4) {
                float32x4_t v[4];
                for (uint32_t i = 0; i < 4; ++i) v[i] = load4(p[i] ? p[i] + c : zero);
                const float32x4x2_t a = vtrnq_f32(v[0], v[1]), b = vtrnq_f32(v[2], v[3]);
                store4(dst + (c + 0) * stride + r, vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0])));
                store4(dst + (c + 1) * stride + r, vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1])));
                store4(dst + (c + 2) * stride + r, vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0])));
                store4(dst + (c + 3) * stride + r, vcombine_f32(vget_high_f32(a.val[1]), vget_high_f32(b.val[1])));
            }
        }
    }

    bool solve_now(const TdtSolve & q, float * rows, float * step) {
        const uint32_t n = q.n, * tok = q.tok;
        const float * root = q.root, * const * guess = q.guess;
        const int32_t * from = q.from, * parent = q.parent;
        @autoreleasepool {
            last_ = 0;
            while (last_ + 1 < nets_.size() && nets_[last_]->K < n) ++last_;
            Net & t = *nets_[last_];
            if (n > t.K) return false;
            const uint32_t HD = cfg_.HD, SD = cfg_.SD();
            [t.emb getMutableBytesWithHandler:^(void * ptr, NSInteger, NSArray<NSNumber *> * st) {
                transpose<uint16_t>([&](uint32_t k) { return emb_ + (size_t) tok[k] * HD; }, n, HD, (uint16_t *) ptr, st[1].unsignedLongValue);
            }];
            [t.guess getMutableBytesWithHandler:^(void * ptr, NSInteger, NSArray<NSNumber *> * st) {
                const size_t cs = st[1].unsignedLongValue;
                transpose<float>([&](uint32_t k) { return from[k] < 0 ? guess[k] : nullptr; }, n, SD, (uint16_t *) ptr, cs);
                for (uint32_t k = 0, e; k < n; k = e) {  // runs of columns kept from the last solve
                    for (e = k + 1; e < n && from[k] >= 0 && from[e] == from[k] + (int32_t) (e - k); ++e) {}
                    if (from[k] < 0) continue;
                    [states_ getBytesWithHandler:^(const void * old, NSInteger) {
                        const size_t os = states_.strides[1].unsignedLongValue;
                        for (uint32_t c = 0; c < SD; ++c) memcpy((uint16_t *) ptr + c * cs + k, (const uint16_t *) old + c * os + from[k], (e - k) * 2);
                    }];
                }
            }];
            [t.root getMutableBytesWithHandler:^(void * ptr, NSInteger, NSArray<NSNumber *> * st) {
                const size_t cs = st[1].unsignedLongValue;
                for (uint32_t c = 0; c < SD; ++c) ((_Float16 *) ptr)[c * cs] = (_Float16) root[c];
            }];
            if (t.link) {
                [t.start getMutableBytesWithHandler:^(void * ptr, NSInteger, NSArray<NSNumber *> *) {
                    for (uint32_t k = 0; k < t.K; ++k) ((_Float16 *) ptr)[k] = k < n && parent[k] < 0 ? 1.f : 0.f;
                }];
                [t.keep getMutableBytesWithHandler:^(void * ptr, NSInteger, NSArray<NSNumber *> *) {
                    for (uint32_t k = 0; k < t.K; ++k) ((_Float16 *) ptr)[k] = k && (k >= n || parent[k] == (int32_t) k - 1) ? 1.f : 0.f;
                }];
                [t.link getMutableBytesWithHandler:^(void * ptr, NSInteger size, NSArray<NSNumber *> * st) {
                    memset(ptr, 0, (size_t) size);
                    const size_t rs = st[2].unsignedLongValue, ks = st[3].unsignedLongValue;
                    for (uint32_t k = 1; k < n; ++k)
                        if (parent[k] >= 0 && parent[k] != (int32_t) k - 1) ((_Float16 *) ptr)[(size_t) parent[k] * rs + k * ks] = 1.f;
                }];
            }
            id<MLFeatureProvider> out = predict(t);
            if (!out) return false;
            states_ = [out featureValueForName:@"lstm_out"].multiArrayValue;
            MLMultiArray * R = [out featureValueForName:@"row_out"].multiArrayValue, * D = [out featureValueForName:@"step_out"].multiArrayValue;
            for (MLMultiArray * a in @[ states_, R, D ])
                if (a.dataType != MLMultiArrayDataTypeFloat16 || a.strides[3].unsignedLongValue != 1) return disable("unexpected output layout");
            __block bool finite = true;
            [D getBytesWithHandler:^(const void * ptr, NSInteger) {
                const size_t cs = D.strides[1].unsignedLongValue;
                for (uint32_t k = 0; k < n; ++k) {
                    const float a = ((const _Float16 *) ptr)[k], b = ((const _Float16 *) ptr)[cs + k];
                    finite = finite && std::isfinite(a) && std::isfinite(b);
                    step[k] = std::max(a, b);
                }
            }];
            if (!finite) return disable("the decoder's output is not finite");
            [R getBytesWithHandler:^(const void * ptr, NSInteger) {
                const size_t cs = R.strides[1].unsignedLongValue;
                const uint16_t * p = (const uint16_t *) ptr;
                for (uint32_t c = 0; c < HD; c += 4) {  // [HD][K] back to [n][HD]
                    for (uint32_t k = 0; k < n; ++k) {
                        float * o = rows + (size_t) k * HD + c;
                        for (uint32_t i = 0; i < 4; ++i) o[i] = ((const _Float16 *) p)[(c + i) * cs + k];
                    }
                }
            }];
            return true;
        }
    }

    id<MLFeatureProvider> predict(Net & t) {
        NSError * err = nil;
        id<MLFeatureProvider> out = [t.model predictionFromFeatures:t.in options:t.opts error:&err];
        if (!out && t.opts.outputBackings.count) {
            t.opts.outputBackings = @{};
            out = [t.model predictionFromFeatures:t.in options:t.opts error:&err];
        }
        if (!out) disable(err ? err.localizedDescription.UTF8String : "prediction failed");
        return out;
    }

    bool disable(const char * why) {  // the exact CPU steps take over
        fprintf(stderr, "pa ane: decoder off: %s\n", why);
        failed_ = true;
        return false;
    }

    bool compile(const std::string & path, const uint16_t * w, const std::map<std::string, uint32_t> & woff) const {
        NSFileManager * fm = NSFileManager.defaultManager;
        const std::string pkg = path + "." + std::to_string((long) getpid()) + ".mlpackage";
        NSURL * url = [NSURL fileURLWithPath:@(pkg.c_str())];
        NSError * err = nil;
        bool ok = build_decoder_mlpackage(pkg, w, woff, cfg_);
        const double t0 = AneEncoder::steady_now();
        if (ok) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            NSURL * built = [MLModel compileModelAtURL:url error:&err];
#pragma clang diagnostic pop
            ok = built && [fm moveItemAtURL:built toURL:[NSURL fileURLWithPath:@(path.c_str())] error:&err];
        }
        [fm removeItemAtURL:url error:nil];
        if (ok) fprintf(stderr, "pa ane: compiled decoder K%u (%s) in %.1f s\n", cfg_.K, label_.c_str(), AneEncoder::steady_now() - t0);
        else fprintf(stderr, "pa ane: decoder build failed: %s\n", err ? err.localizedDescription.UTF8String : "package not written");
        return ok;
    }

    bool load(const std::string & path) {
        MLModelConfiguration * mc = [MLModelConfiguration new];
        mc.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError * err = nil;
        auto t = std::make_unique<Net>();
        t->K = cfg_.K;
        t->model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path.c_str())] configuration:mc error:&err];
        if (!t->model) {
            fprintf(stderr, "pa ane: decoder load failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        const uint32_t HD = cfg_.HD, SD = cfg_.SD(), K = cfg_.K;
        t->emb = AneEncoder::make_surface_f16(@[ @1, @(HD), @1, @(K) ], K, HD);
        t->guess = AneEncoder::make_surface_f16(@[ @1, @(SD), @1, @(K) ], K, SD);
        t->root = AneEncoder::make_array_f16(@[ @1, @(SD), @1, @1 ]);
        MLMultiArray * rows = AneEncoder::make_surface_f16(@[ @1, @(HD), @1, @(K) ], K, HD);
        MLMultiArray * states = AneEncoder::make_surface_f16(@[ @1, @(SD), @1, @(K) ], K, SD);
        MLMultiArray * step = AneEncoder::make_surface_f16(@[ @1, @2, @1, @(K) ], K, 2);
        if (!t->emb || !t->guess || !t->root || !rows || !states || !step) return false;
        NSMutableDictionary * in = [@{ @"emb_in" : t->emb, @"guess_in" : t->guess, @"root_in" : t->root } mutableCopy];
        if (cfg_.forks) {
            t->start = AneEncoder::make_array_f16(@[ @1, @1, @1, @(K) ]);
            t->keep = AneEncoder::make_array_f16(@[ @1, @1, @1, @(K) ]);
            t->link = AneEncoder::make_surface_f16(@[ @1, @1, @(K), @(K) ], K, K);
            if (!t->start || !t->keep || !t->link) return false;
            in[@"start_in"] = t->start;
            in[@"keep_in"] = t->keep;
            in[@"link_in"] = t->link;
        }
        for (MLMultiArray * a in in.allValues)
            [a getMutableBytesWithHandler:^(void * ptr, NSInteger size, NSArray<NSNumber *> *) { memset(ptr, 0, (size_t) size); }];
        t->in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:in error:&err];
        t->opts = [MLPredictionOptions new];
        t->opts.outputBackings = @{ @"row_out" : rows, @"lstm_out" : states, @"step_out" : step };
        if (!t->in || !predict(*t)) return false;  // the first call sets the model up
        nets_.push_back(std::move(t));
        return true;
    }

public:
    bool failed() const { return failed_; }

private:
    DecoderConfig cfg_;
    uint32_t rank_ = 96;
    bool wake_ = true, failed_ = false;
    std::string label_;
    const uint16_t * emb_ = nullptr;
    dispatch_queue_t queue_ = nil;
    std::vector<std::unique_ptr<Net>> nets_;  // by K
    size_t last_ = 0;                         // the net of the last solve
    MLMultiArray * states_ = nil;             // its lstm_out
};

}  // namespace pa_ane

#endif
