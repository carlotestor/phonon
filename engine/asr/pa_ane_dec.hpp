// Core ML runtime for the block TDT decoder (pa_ane_dec_mil.hpp): PA_DECODE=ane, sized by PA_ANE_DEC=K,F,fp16|int8|w4.
#pragma once

#ifdef __APPLE__

#include "pa_ane.hpp"
#include "pa_ane_dec_mil.hpp"

namespace pa_ane {

class AneDecoder {
public:
    bool ready() const { return model_ != nil; }
    uint32_t K() const { return cfg_.K; }
    uint32_t SV() const { return cfg_.SV(); }
    const std::string & label() const { return label_; }

    bool init(const std::string & wpath, const void * wptr, size_t wsize, const std::map<std::string, uint32_t> & woff) {
        char mode[16] = "fp16";
        if (const char * e = getenv("PA_ANE_DEC")) {
            if (sscanf(e, "%u,%u,%15s", &cfg_.K, &cfg_.F, mode) != 3 || cfg_.K < 1 || cfg_.K > 128 || cfg_.F < 8 || cfg_.F > 512) {
                fprintf(stderr, "pa ane: PA_ANE_DEC wants K,F,fp16|int8|w4\n");
                return false;
            }
        }
        const std::string m = mode;
        cfg_.w4 = m == "w4";
        cfg_.mode = m == "fp16" ? WeightMode::Fp16 : WeightMode::Int8;
        label_ = m + " K" + std::to_string(cfg_.K) + " F" + std::to_string(cfg_.F);
        char tail[160];
        snprintf(tail, sizeof tail, ".ane.dec-%s-k%u-f%u.%s.%016llx.%s.mlmodelc", mode, cfg_.K, cfg_.F, kAneCacheVersion,
                 (unsigned long long) AneEncoder::compute_weight_fp(wptr, wsize),
                 AneEncoder::macos_version_string(NSProcessInfo.processInfo.operatingSystemVersion).c_str());
        const std::string path = wpath + tail;
        @autoreleasepool {
            if (!AneEncoder::is_valid_mlmodelc(path) && !compile(path, (const uint16_t *) wptr, woff)) return false;
            if (!load(path)) return false;
        }
        if (parse_bool_env(getenv("PA_ANE_PLAN"), false)) AneEncoder::print_compute_plan(path);
        return true;
    }

    // Propose up to K tokens from E [n][HD] (frame 0 = the current step) and a state [SV]. states: [K][SV]; toks: id,
    // -1 for a step that emitted nothing, -2 from the first unusable step on.
    bool propose(const float * E, uint32_t n, const float * state, float * states, int32_t * toks) {
        @autoreleasepool {
            const uint32_t HD = cfg_.HD, F = cfg_.F, K = cfg_.K, SV = cfg_.SV(), use = std::min(n, F);
            [enc_ getMutableBytesWithHandler:^(void * ptr, NSInteger, NSArray<NSNumber *> * st) {
                const size_t cs = st[1].unsignedLongValue, ts = st[3].unsignedLongValue;
                for (uint32_t c = 0; c < HD; ++c) {
                    _Float16 * d = (_Float16 *) ptr + c * cs;
                    for (uint32_t t = 0; t < use; ++t) d[t * ts] = (_Float16) E[(size_t) t * HD + c];
                    for (uint32_t t = use; t < F; ++t) d[t * ts] = 0;
                }
            }];
            [state_ getMutableBytesWithHandler:^(void * ptr, NSInteger, NSArray<NSNumber *> * st) {
                const size_t cs = st[1].unsignedLongValue;
                for (uint32_t c = 0; c < SV; ++c) ((_Float16 *) ptr)[c * cs] = (_Float16) state[c];
            }];
            NSError * err = nil;
            id<MLFeatureProvider> out = [model_ predictionFromFeatures:in_ options:opts_ error:&err];
            if (!out && opts_.outputBackings.count) {
                opts_.outputBackings = @{};
                out = [model_ predictionFromFeatures:in_ options:opts_ error:&err];
            }
            if (!out) {
                fprintf(stderr, "pa ane: decoder prediction failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
                model_ = nil;
                return false;
            }
            MLMultiArray * S = [out featureValueForName:@"lstm_out"].multiArrayValue, * T = [out featureValueForName:@"tok_out"].multiArrayValue;
            if (S.dataType != MLMultiArrayDataTypeFloat16 || T.dataType != MLMultiArrayDataTypeFloat16) { model_ = nil; return false; }
            [T getBytesWithHandler:^(const void * ptr, NSInteger) {
                const size_t cs = T.strides[1].unsignedLongValue, ks = T.strides[3].unsignedLongValue;
                bool bad = false;
                for (uint32_t k = 0; k < K; ++k) {
                    const float id = ((const _Float16 *) ptr)[k * ks], cnt = ((const _Float16 *) ptr)[cs + k * ks];
                    toks[k] = tdt_block_token(id, cnt, cfg_.NTOK, bad);
                }
            }];
            [S getBytesWithHandler:^(const void * ptr, NSInteger) {
                const size_t cs = S.strides[1].unsignedLongValue, ks = S.strides[3].unsignedLongValue;
                for (uint32_t c = 0; c < SV; ++c) {
                    const _Float16 * s = (const _Float16 *) ptr + c * cs;
                    for (uint32_t k = 0; k < K; ++k) states[(size_t) k * SV + c] = s[k * ks];
                }
            }];
            return true;
        }
    }

private:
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
        if (ok) fprintf(stderr, "pa ane: compiled decoder (%s) in %.1f s\n", label_.c_str(), AneEncoder::steady_now() - t0);
        else fprintf(stderr, "pa ane: decoder build failed: %s\n", err ? err.localizedDescription.UTF8String : "package not written");
        return ok;
    }

    bool load(const std::string & path) {
        MLModelConfiguration * mc = [MLModelConfiguration new];
        mc.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError * err = nil;
        MLModel * m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path.c_str())] configuration:mc error:&err];
        if (!m) {
            fprintf(stderr, "pa ane: decoder load failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        const uint32_t HD = cfg_.HD, SV = cfg_.SV();
        enc_ = AneEncoder::make_surface_f16(@[ @1, @(HD), @1, @(cfg_.F) ], cfg_.F, HD);
        state_ = AneEncoder::make_array_f16(@[ @1, @(SV), @1, @1 ]);
        MLMultiArray * so = AneEncoder::make_surface_f16(@[ @1, @(SV), @1, @(cfg_.K) ], cfg_.K, SV);
        if (!enc_ || !state_ || !so) return false;
        in_ = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"enc" : enc_, @"lstm_in" : state_ } error:&err];
        opts_ = [MLPredictionOptions new];
        opts_.outputBackings = @{ @"lstm_out" : so };
        if (in_) model_ = m;
        return in_ != nil;
    }

    DecoderConfig cfg_;
    std::string label_;
    MLModel * model_ = nil;
    MLMultiArray * enc_ = nil, * state_ = nil;
    MLDictionaryFeatureProvider * in_ = nil;
    MLPredictionOptions * opts_ = nil;
};

}  // namespace pa_ane

#endif
