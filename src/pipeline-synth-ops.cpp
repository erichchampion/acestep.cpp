// pipeline-synth-ops.cpp: primitive operations of the synthesis pipeline
//
// Each op takes AceSynth (the pipeline context) and SynthState (the transient
// job state). See pipeline-synth-ops.h for the per-op contract and
// pipeline-synth-impl.h for the struct layouts.

#include "pipeline-synth-ops.h"

#include "dit-sampler.h"
#include "philox.h"
#include "pipeline-synth-impl.h"
#include "pipeline-synth.h"
#include "task-types.h"
#include "vae-enc.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <system_error>
#include <vector>

// Locale immune scalar reader. std::from_chars handles ints on every stdlib.
// Floats: Apple's libc++ annotates them unavailable below macOS 26 regardless
// of the header version -- availability follows the deployment target, not
// _LIBCPP_VERSION -- so the hand parser serves older libc++ AND any Apple
// deployment target below 26; the app floor is macOS 26 / iOS 26 (#21), which
// makes the library path the one that runs everywhere that matters. Do not
// re-widen the hand-parser guard to all Apple builds for an availability
// error: raise the deployment target instead. Supports decimal and optional
// exponent. Returns ptr past consumed bytes, or first on parse failure.
static const char * scan_num(const char * first, const char * last, int & v) {
    auto r = std::from_chars(first, last, v);
    return r.ec == std::errc{} ? r.ptr : first;
}

static const char * scan_num(const char * first, const char * last, float & v) {
#if defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 200000
    const char * p   = first;
    bool         neg = false;
    if (p < last && (*p == '+' || *p == '-')) {
        neg = (*p == '-');
        p++;
    }
    double m   = 0.0;
    bool   any = false;
    while (p < last && *p >= '0' && *p <= '9') {
        m   = m * 10.0 + (double) (*p - '0');
        any = true;
        p++;
    }
    if (p < last && *p == '.') {
        p++;
        double frac = 0.1;
        while (p < last && *p >= '0' && *p <= '9') {
            m += (double) (*p - '0') * frac;
            frac *= 0.1;
            any = true;
            p++;
        }
    }
    if (!any) {
        return first;
    }
    if (p < last && (*p == 'e' || *p == 'E')) {
        const char * eptr = p;
        p++;
        bool eneg = false;
        if (p < last && (*p == '+' || *p == '-')) {
            eneg = (*p == '-');
            p++;
        }
        int  e    = 0;
        bool eany = false;
        while (p < last && *p >= '0' && *p <= '9') {
            e    = e * 10 + (*p - '0');
            eany = true;
            p++;
        }
        if (!eany) {
            p = eptr;
        } else {
            double scale = 1.0;
            for (int i = 0; i < e; i++) {
                scale *= 10.0;
            }
            m = eneg ? m / scale : m * scale;
        }
    }
    v = (float) (neg ? -m : m);
    return p;
#else
    auto r = std::from_chars(first, last, v);
    return r.ec == std::errc{} ? r.ptr : first;
#endif
}

// CSV list parser tolerant to any whitespace around commas. Locale immune,
// bails on first parse error and returns the values consumed so far. Used
// for audio_codes (int) and custom_timesteps (float).
template <typename T> static std::vector<T> parse_csv(const std::string & s) {
    std::vector<T> out;
    const char *   first = s.data();
    const char *   last  = first + s.size();
    while (first < last) {
        while (first < last && (*first == ',' || *first == ' ')) {
            first++;
        }
        if (first == last) {
            break;
        }
        T            v{};
        const char * next = scan_num(first, last, v);
        if (next == first) {
            break;
        }
        out.push_back(v);
        first = next;
    }
    return out;
}

static std::atomic<int> g_test_run_length_most{ 0 };

void ace_test_set_run_length_most(int frames) {
    g_test_run_length_most.store(frames);
}

float ops_request_duration(const AceRequest & r) {
    return r.duration > 0 ? r.duration : ACE_DEFAULT_DURATION_SEC;
}

long long ops_codes_frames(const std::string & codes) {
    return (long long) parse_csv<int>(codes).size() * ACE_LATENT_FRAMES_PER_CODE;
}

bool ops_codes_given(const std::string & codes) {
    // The first code is enough: parse_csv's scan, stopped at it.
    const char * first = codes.data();
    const char * last  = first + codes.size();
    while (first < last && (*first == ',' || *first == ' ')) {
        first++;
    }
    int v = 0;
    return first < last && scan_num(first, last, v) != first;
}

int ops_encode_src(const AceSynth * ctx, const SynthInput & src, SynthState & s, AceProgress progress) {
    // Cover mode: ingest source either as pre-encoded latents (zero VAE work)
    // or by acquiring the VAE encoder and running it on src.audio. When both
    // are provided latents win: they were either produced by a previous run
    // or supplied verbatim by the client and need no further processing.
    s.have_cover = false;
    s.T_cover    = 0;
    if (src.has_latents()) {
        s.cover_latents.assign(src.latents, src.latents + (size_t) src.T_latent * 64);
        s.T_cover    = src.T_latent;
        s.have_cover = true;
        fprintf(stderr, "[Encode-Src] Latents in: T_cover=%d (%.2fs), VAE encode skipped\n", s.T_cover,
                latent_frames_sec(s.T_cover));
        return 0;
    }
    if (src.has_audio()) {
        s.timer.reset();
        int T_audio = src.len;

        VAEEncoder * vae_enc = store_require_vae_enc(ctx->store, ctx->vae_enc_key);
        if (!vae_enc) {
            fprintf(stderr, "[Encode-Src] FATAL: store_require_vae_enc failed\n");
            return synth_failed(s, AceSynthFailure::model_unavailable, kAceVaeEncoderUnavailable);
        }
        ModelHandle vae_enc_guard(ctx->store, vae_enc);

        int max_T_lat = (T_audio / ACE_LATENT_HOP) + ACE_VAE_ENC_SLACK_FRAMES;
        s.cover_latents.resize(max_T_lat * 64);

        s.T_cover = vae_enc_encode_tiled(vae_enc, src.audio, T_audio, s.cover_latents.data(), max_T_lat,
                                         ctx->params.vae_chunk, ctx->params.vae_overlap, progress);
        if (s.T_cover < 0) {
            // -1 is both cancel and failure; both abort here (unlike the timbre
            // path, which tolerates a failure by falling back to silence), so
            // this only sharpens the diagnostic -- and the failure the run
            // says: a cancel is run_task's to say, seen from the callback,
            // not an encode that failed (cadenza-audio #1092).
            if (ace_cancelled(progress, ACE_STAGE_VAE_ENCODE)) {
                fprintf(stderr, "[Encode-Src] Cancelled\n");
                return -1;
            }
            fprintf(stderr, "[Encode-Src] FATAL: encode failed\n");
            return synth_failed(s, AceSynthFailure::encode_failed, kAceVaeEncodeFailed);
        }
        s.cover_latents.resize(s.T_cover * 64);
        fprintf(stderr, "[Encode-Src] Encoded: T_cover=%d (%.2fs), %.1f ms\n", s.T_cover, latent_frames_sec(s.T_cover),
                s.timer.ms());
        // The checks before the encode -- the source's length bound and the
        // region's frames -- read SynthInput::frames(), the whole frames the
        // encoder keeps. Said should the encoder ever keep other than that
        // (cadenza-audio #1282).
        if ((long long) s.T_cover != src.frames()) {
            fprintf(stderr, "[Encode-Src] WARNING: encoded %d frames, not the %lld checked before the encode\n",
                    s.T_cover, src.frames());
        }

        s.have_cover = true;
    }

    return 0;
}

// The tests' fail-next hook for a take's tiled decode
// (ace_test_fail_next_vae_decode). A require's is the store's
// (store_test_fail_next_require, cadenza-audio #1089).
static std::atomic<bool> g_test_fail_vae_decode{ false };

void ace_test_fail_next_vae_decode(bool armed) {
    g_test_fail_vae_decode.store(armed);
}

// Whether this call is the one `hook` fails, disarming it: a relaxed load
// first, so a shipping run pays no read-modify-write (as ace_gpu_injected).
static bool failed_by_test(std::atomic<bool> & hook) {
    return hook.load(std::memory_order_relaxed) && hook.exchange(false);
}

int ops_fsq_roundtrip(const AceSynth * ctx, SynthState & s) {
    // FSQ roundtrip for cover: tokenize (25Hz->5Hz) + detokenize (5Hz->25Hz).
    // The lossy 5:1 temporal compression destroys micro-timings, ornaments and
    // transients. The DiT receives degraded latents and diverges from the source,
    // producing a free reinterpretation rather than a close remix.
    // cover-nofsq skips this call and feeds clean 25Hz VAE latents directly,
    // producing remixes that stay close to the source.
    // Other tasks (lego, extract, repaint, complete) also use clean latents.
    if (!s.have_cover) {
        return 0;
    }
    s.timer.reset();
    int              T_5Hz = (s.T_cover + 4) / 5;
    std::vector<int> codes(T_5Hz);

    // Tokenizer scope: acquire, encode 25Hz latents to 5Hz codes, release.
    int T_5Hz_actual;
    {
        TokGGML * tok = store_require_fsq_tok(ctx->store, ctx->fsq_tok_key);
        if (!tok) {
            fprintf(stderr, "[FSQ-Roundtrip] FATAL: store_require_fsq_tok failed\n");
            return synth_failed(s, AceSynthFailure::model_unavailable, "the FSQ tokenizer could not be loaded");
        }
        ModelHandle tok_guard(ctx->store, tok);
        if (!ctx->params.use_fa) {
            tok->use_flash_attn = false;
        }

        T_5Hz_actual =
            tok_ggml_encode(tok, s.cover_latents.data(), s.T_cover, codes.data(), ctx->meta->silence_full.data());
    }
    if (T_5Hz_actual <= 0) {
        fprintf(stderr, "[FSQ-Roundtrip] FATAL: the tokenizer made no codes\n");
        return synth_failed(s, AceSynthFailure::encode_failed, "the FSQ roundtrip's tokenizer made no codes");
    }

    // Detokenizer scope: acquire, decode 5Hz codes back to 25Hz latents, release.
    // Sized for the larger of what the roundtrip makes and the source, so
    // fitting it to the source below never reallocates.
    int                T_25Hz_rt = T_5Hz_actual * 5;
    std::vector<float> rt_latents((size_t) (T_25Hz_rt > s.T_cover ? T_25Hz_rt : s.T_cover) * 64);
    int                ret;
    {
        DetokGGML * detok = store_require_fsq_detok(ctx->store, ctx->fsq_detok_key);
        if (!detok) {
            fprintf(stderr, "[FSQ-Roundtrip] FATAL: store_require_fsq_detok failed\n");
            return synth_failed(s, AceSynthFailure::model_unavailable, "the FSQ detokenizer could not be loaded");
        }
        ModelHandle detok_guard(ctx->store, detok);
        if (!ctx->params.use_fa) {
            detok->use_flash_attn = false;
        }

        ret = detok_ggml_decode(detok, codes.data(), T_5Hz_actual, rt_latents.data());
    }
    if (ret < 0) {
        fprintf(stderr, "[FSQ-Roundtrip] FATAL: the detokenizer failed\n");
        return synth_failed(s, AceSynthFailure::encode_failed, "the FSQ roundtrip's detokenizer failed");
    }
    // The degraded latents condition the run from here; the clean ones move
    // to fsq_clean_latents, which clean_src_latents reads (#1042). Two
    // moves, no copy of the source's latents: frames past what the
    // roundtrip made keep their clean values, as the in-place copy left them.
    int copy_T = T_25Hz_rt < s.T_cover ? T_25Hz_rt : s.T_cover;
    rt_latents.resize((size_t) s.T_cover * 64);
    if (copy_T < s.T_cover) {
        memcpy(rt_latents.data() + (size_t) copy_T * 64, s.cover_latents.data() + (size_t) copy_T * 64,
               (size_t) (s.T_cover - copy_T) * 64 * sizeof(float));
    }
    s.fsq_clean_latents   = std::move(s.cover_latents);
    s.cover_latents       = std::move(rt_latents);
    fprintf(stderr, "[FSQ-Roundtrip] %d->%d->%d frames, %.1f ms\n", s.T_cover, T_5Hz_actual, copy_T, s.timer.ms());
    return 0;
}

int ops_resolve_params(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s) {
    // Extract shared params from first request
    s.duration = ops_request_duration(s.rr);

    // Resolve DiT sampling params: 0 = auto-detect from model type.
    // Turbo: 8 steps, guidance=1.0, s.shift=3.0
    // Base/SFT: 50 steps, guidance=1.0, s.shift=1.0
    s.num_steps      = s.rr.inference_steps;
    s.guidance_scale = s.rr.guidance_scale;
    s.shift          = s.rr.shift;

    if (s.num_steps <= 0) {
        s.num_steps = ctx->meta->is_turbo ? 8 : 50;
    }
    if (s.num_steps > 100) {
        fprintf(stderr, "[Resolve-Params] WARNING: inference_steps %d clamped to 100\n", s.num_steps);
        s.num_steps = 100;
    }

    if (s.guidance_scale <= 0.0f) {
        s.guidance_scale = 1.0f;
    } else if (ctx->meta->is_turbo && s.guidance_scale > 1.0f) {
        fprintf(stderr,
                "[Resolve-Params] WARNING: guidance_scale=%.1f on turbo model. "
                "Distilled turbo internalizes guidance; stacking CFG on top usually "
                "oversaturates. Use it only if you know what you do (typically a merge).\n",
                s.guidance_scale);
    }

    if (s.shift <= 0.0f) {
        s.shift = ctx->meta->is_turbo ? 3.0f : 1.0f;
    }

    // Audio codes: parse once per request and stash in s.per_codes so
    // ops_build_context does not have to re-parse. Also records the longest
    // set (drives s.T) and whether any batch item carries codes at all.
    // Shorter code sets are padded with silence, longer ones are never truncated.
    s.per_codes.assign(batch_n, {});
    s.max_codes_len     = 0;
    s.max_codes_request = -1;
    s.have_codes        = false;
    for (int b = 0; b < batch_n; b++) {
        s.per_codes[b] = parse_csv<int>(reqs[b].audio_codes);
        int sz         = (int) s.per_codes[b].size();
        if (sz > s.max_codes_len) {
            s.max_codes_len     = sz;
            s.max_codes_request = b;
        }
        if (sz > 0) {
            s.have_codes = true;
        }
    }
    if (s.have_codes) {
        fprintf(stderr, "[Resolve-Params] max audio codes across batch: %d (%.1fs @ 5Hz)\n", s.max_codes_len,
                (float) s.max_codes_len / 5.0f);
    }

    return 0;
}

void ops_build_schedule(SynthState & s) {
    // Custom timesteps override: CSV floats like
    // "0.97,0.76,0.615,0.5,0.395,0.28,0.18,0.085,0". Last value is the x0
    // endpoint handled implicitly by the sampler, so we drop it and take
    // schedule = first N-1 entries, num_steps = N-1.
    if (!s.rr.custom_timesteps.empty()) {
        std::vector<float> ts = parse_csv<float>(s.rr.custom_timesteps);
        if (ts.size() >= 2) {
            s.num_steps = (int) ts.size() - 1;
            s.schedule.assign(ts.begin(), ts.end() - 1);
            fprintf(stderr, "[Build-Schedule] Custom timesteps: %d steps\n", s.num_steps);
            return;
        }
        fprintf(stderr, "[Build-Schedule] WARN: custom_timesteps needs >= 2 values, falling back to shift\n");
    }
    // Default: t_i = shift * t / (1 + (shift-1)*t) with t = 1 - i/steps
    s.schedule.resize(s.num_steps);
    for (int i = 0; i < s.num_steps; i++) {
        float t       = 1.0f - (float) i / (float) s.num_steps;
        s.schedule[i] = s.shift * t / (1.0f + (s.shift - 1.0f) * t);
    }
}

int ops_resolve_T(const AceSynth * ctx, SynthState & s) {
    // s.T = number of 25Hz latent frames for DiT
    // Source tasks: from source audio. Codes: from code count. Else: from s.duration.
    if (s.use_source_context && s.have_cover) {
        s.T        = s.T_cover;
        // s.duration in metas must match actual source length, not JSON default
        s.duration = (float) s.T_cover / ACE_LATENT_FPS;
    } else if (s.have_codes) {
        s.T = s.max_codes_len * ACE_LATENT_FRAMES_PER_CODE;
    } else if (s.use_source_context) {
        // source context requested but neither cover_latents nor codes available.
        // duration fallthrough would produce a meaningless T for source tasks.
        fprintf(stderr, "[Resolve-T] FATAL: use_source_context but no cover_latents and no audio_codes\n");
        return -1;
    } else {
        s.T = sec_latent_frame(s.duration);
    }
    s.T     = (int) frames_to_patch(s.T, ctx->meta->cfg.patch_size);
    s.S     = s.T / ctx->meta->cfg.patch_size;
    s.enc_S = 0;

    fprintf(stderr, "[Resolve-T] T=%d, S=%d\n", s.T, s.S);
    fprintf(stderr, "[Resolve-T] seed=%lld, steps=%d, guidance=%.1f, shift=%.1f, duration=%.1fs\n",
            (long long) s.rr.seed, s.num_steps, s.guidance_scale, s.shift, s.duration);

    const int test_most = g_test_run_length_most.load();
    if (frames_past_run_most(s.T) || (test_most > 0 && s.T > test_most)) {
        fprintf(stderr, "[Resolve-T] ERROR: T=%d exceeds silence_latent max %d, skipping\n", s.T,
                test_most > 0 && test_most < ACE_MAX_LATENT_FRAMES ? test_most : ACE_MAX_LATENT_FRAMES);
        // A length the source set -- its encode kept frames past what its
        // samples were held to -- is the source's, said as that, the batch's;
        // else named by the take whose codes set it, if codes did (#1193).
        const bool by_source = s.use_source_context && s.have_cover;
        if (by_source) {
            synth_refuse(s, kAceRefusalSourceTooLong);
        } else {
            synth_refuse(s, kAceRefusalLengthTooLong, s.have_codes ? s.max_codes_request : -1);
        }
        return -1;
    }

    return 0;
}

// Written for upstream's three thirds: a count of segments other than three
// would need its starts below too.
static_assert(ACE_TIMBRE_SEGMENTS == 3, "timbre_crop reads one segment from each third");

bool timbre_crop(const float * in, int n, int width, int seg, std::vector<float> & out) {
    // Exactly three segments long is read whole: its crop is itself.
    if (!in || n <= 0 || width <= 0 || seg <= 0 || n == 3 * seg) {
        return false;
    }
    out.resize((size_t) 3 * seg * width);
    timbre_crop_into(in, n, width, seg, out.data());
    return true;
}

void timbre_crop_into(const float * in, int n, int width, int seg, float * out) {
    // Shorter, it is repeated until it is three segments long at least, as
    // upstream repeats it (#1172): frame i of the repeat is in's i % n.
    const int total    = n < 3 * seg ? n * ((3 * seg + n - 1) / n) : n;
    // Upstream's thirds: the first two total / 3 frames each, the last the rest.
    const int third    = total / 3;
    const int starts[] = { (third - seg) / 2, third + (third - seg) / 2, 2 * third + ((total - 2 * third) - seg) / 2 };
    for (int i = 0; i < 3; i++) {
        // In runs that don't wrap: one copy each for a long reference, one a
        // repeat for a short one.
        for (int f = 0; f < seg;) {
            const int pos = (starts[i] + f) % n, run = std::min(seg - f, n - pos);
            std::copy(in + (size_t) pos * width, in + (size_t) (pos + run) * width,
                      out + ((size_t) i * seg + f) * width);
            f += run;
        }
    }
}

float * timbre_crop_samples(float * in, int & len) {
    // No longer than the read: held as it is, the encode's repeat its own.
    if (!in || len <= ACE_TIMBRE_READ_SAMPLES) {
        return in;
    }
    float * out = (float *) malloc((size_t) ACE_TIMBRE_READ_SAMPLES * ACE_AUDIO_CHANNELS * sizeof(float));
    if (out) {
        timbre_crop_into(in, len, ACE_AUDIO_CHANNELS, ACE_TIMBRE_SEGMENT_SAMPLES, out);
        fprintf(stderr, "[Timbre] reference: %.1fs, cropped to %.1fs, the read\n", samples_sec(len),
                samples_sec(ACE_TIMBRE_READ_SAMPLES));
        len = ACE_TIMBRE_READ_SAMPLES;
    }
    free(in);
    return out;
}

static std::atomic<int>   g_test_last_timbre_frames{ -1 };
static std::atomic<float> g_test_last_timbre_heads[ACE_TIMBRE_SEGMENTS] = { NAN, NAN, NAN };

int ace_test_last_timbre_frames() {
    return g_test_last_timbre_frames.load();
}

float ace_test_last_timbre_segment_head(int k) {
    return k >= 0 && k < ACE_TIMBRE_SEGMENTS ? g_test_last_timbre_heads[k].load() : std::nanf("");
}

void ace_test_reset_last_timbre() {
    g_test_last_timbre_frames.store(-1);
    for (auto & h : g_test_last_timbre_heads) {
        h.store(std::nanf(""));
    }
}

// What ops_encode_timbre read, for the test hooks: its frames and each
// segment's first float -- every path's, the silence fallbacks' too.
static void record_timbre(const SynthState & s) {
    g_test_last_timbre_frames.store(s.S_ref_timbre);
    for (int k = 0; k < ACE_TIMBRE_SEGMENTS; k++) {
        const size_t at = (size_t) k * ACE_TIMBRE_SEGMENT_FRAMES * 64;
        g_test_last_timbre_heads[k].store(at < s.timbre_feats.size() ? s.timbre_feats[at] : std::nanf(""));
    }
}

// The timbre of no reference: upstream's 750 silence frames
// (ACE_TIMBRE_SILENCE_FRAMES, cadenza-audio #1180).
static void timbre_silence(const AceSynth * ctx, SynthState & s) {
    s.S_ref_timbre = ACE_TIMBRE_SILENCE_FRAMES;
    s.timbre_feats.assign(ctx->meta->silence_full.data(),
                          ctx->meta->silence_full.data() + (size_t) ACE_TIMBRE_SILENCE_FRAMES * 64);
}

// 0 on success (including the deliberate fall-back to silence when a ref_audio
// encode *fails*), -1 if the run was cancelled during the ref encode -- so the
// caller aborts rather than silently generating with silence timbre.
int ops_encode_timbre(const AceSynth * ctx, const SynthInput & ref, SynthState & s, AceProgress progress) {
    // Timbre features from ref.audio or ref.latents (independent of src).
    // Two paths converge into s.timbre_feats: pre-encoded latents skip the
    // VAE encoder entirely, raw audio takes the encoder path. Latents win
    // when both are set. Without either input -- or with audio that is all
    // silence, or whose encode failed -- the timbre is the silence latent's
    // first 750 frames, as upstream's (cadenza-audio #1180).
    // Either is cropped first to what the timbre path reads (#1147): an
    // hour's reference costs 30 s of encode, not an hour's.
    if (ref.has_latents()) {
        if (!timbre_crop(ref.latents, ref.T_latent, 64, ACE_TIMBRE_SEGMENT_FRAMES, s.timbre_feats)) {
            s.timbre_feats.assign(ref.latents, ref.latents + (size_t) ref.T_latent * 64);
        }
        s.S_ref_timbre = (int) (s.timbre_feats.size() / 64);
        record_timbre(s);
        fprintf(stderr, "[Encode-Timbre] Latents in: %d frames (%.1fs), %d read, VAE encode skipped\n", ref.T_latent,
                latent_frames_sec(ref.T_latent), s.S_ref_timbre);
        return 0;
    }
    // A reference of silence is no reference, as upstream reads one that is
    // all zeros: its encode is skipped (cadenza-audio #1180).
    if (ref.has_audio() && std::all_of(ref.audio, ref.audio + (size_t) ref.len * ACE_AUDIO_CHANNELS,
                                       [](float x) { return x == 0.0f; })) {
        fprintf(stderr, "[Encode-Timbre] ref_audio: %.1fs of silence, read as none, VAE encode skipped\n",
                samples_sec(ref.len));
        timbre_silence(ctx, s);
        record_timbre(s);
        return 0;
    }
    if (ref.has_audio()) {
        s.timer.reset();
        VAEEncoder * ref_vae = store_require_vae_enc(ctx->store, ctx->vae_enc_key);
        if (!ref_vae) {
            fprintf(stderr, "[Encode-Timbre] WARNING: store_require_vae_enc failed, using silence\n");
            timbre_silence(ctx, s);
            record_timbre(s);
            return 0;
        }
        ModelHandle ref_vae_guard(ctx->store, ref_vae);

        std::vector<float> cropped;
        const float *      audio = ref.audio;
        int                len   = ref.len;
        if (timbre_crop(ref.audio, ref.len, ACE_AUDIO_CHANNELS, ACE_TIMBRE_SEGMENT_SAMPLES, cropped)) {
            audio = cropped.data();
            len   = ACE_TIMBRE_READ_SAMPLES;
            fprintf(stderr, "[Encode-Timbre] ref_audio: %.1fs, %s to %.1fs\n", samples_sec(ref.len),
                    ref.len < len ? "repeated" : "cropped", samples_sec(len));
        }
        int                max_T_ref = (len / ACE_LATENT_HOP) + ACE_VAE_ENC_SLACK_FRAMES;
        std::vector<float> ref_lat_buf(max_T_ref * 64);
        int T_ref = vae_enc_encode_tiled(ref_vae, audio, len, ref_lat_buf.data(), max_T_ref, ctx->params.vae_chunk,
                                         ctx->params.vae_overlap, progress);
        if (T_ref < 0) {
            // vae_enc_encode_tiled returns -1 for both a cancel and a real encode
            // failure. A cancel must abort; only a genuine failure falls back to
            // silence (which the whole point of this path -- Cover import -- can
            // tolerate). Re-poll to tell them apart (cancel is level-triggered).
            if (ace_cancelled(progress, ACE_STAGE_VAE_ENCODE)) {
                return -1;
            }
            fprintf(stderr, "[Encode-Timbre] WARNING: ref_audio encode failed, using silence\n");
            timbre_silence(ctx, s);
        } else {
            s.S_ref_timbre   = T_ref;
            s.timbre_feats.assign(ref_lat_buf.data(), ref_lat_buf.data() + (size_t) T_ref * 64);
            s.timbre_encoded = true;
            fprintf(stderr, "[Encode-Timbre] ref_audio: %d frames (%.1fs), %.1f ms\n", T_ref, latent_frames_sec(T_ref),
                    s.timer.ms());
        }
    } else {
        timbre_silence(ctx, s);
    }
    record_timbre(s);
    return 0;
}

// Per-batch CPU-resident forward from the text encoder.
// Lives in a local array between the text_enc and cond_enc phases so the
// two GPU modules never need to coexist under EVICT_STRICT.
struct TextEncForward {
    std::vector<float> text_hidden;  // [S_text * H_text] f32
    std::vector<float> lyric_embed;  // [S_lyric * H_text] f32
    int                S_text;
    int                S_lyric;
};

// Build the text/lyric prompt pair that feeds the text encoder for one batch
// element. instruction is the DiT instruction header (main or non-cover).
static void build_prompt_strings(const AceRequest &  rb,
                                 const std::string & instruction,
                                 float               duration,
                                 std::string &       text_out,
                                 std::string &       lyric_out) {
    char bpm_b[16] = "N/A";
    if (rb.bpm > 0) {
        snprintf(bpm_b, sizeof(bpm_b), "%d", rb.bpm);
    }
    const char * keyscale_b = rb.keyscale.empty() ? "N/A" : rb.keyscale.c_str();
    const char * timesig_b  = rb.timesignature.empty() ? "N/A" : rb.timesignature.c_str();
    const char * language_b = rb.vocal_language.empty() ? "unknown" : rb.vocal_language.c_str();

    char metas_b[512];
    snprintf(metas_b, sizeof(metas_b), "- bpm: %s\n- timesignature: %s\n- keyscale: %s\n- duration: %d seconds\n",
             bpm_b, timesig_b, keyscale_b, (int) duration);
    text_out  = std::string("# Instruction\n") + instruction + "\n\n" + "# Caption\n" + rb.caption + "\n\n" +
                "# Metas\n" + metas_b + "<|endoftext|>\n";
    lyric_out = std::string("# Languages\n") + language_b + "\n\n# Lyric\n" + rb.lyrics + "<|endoftext|>";
}

int ops_encode_text(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s) {
    // Per-batch text encoding in two GPU phases to keep EVICT_STRICT at one
    // module resident at a time:
    //   Phase A: acquire text_enc, run all qwen3 forwards (main and optional
    //            non-cover) into CPU-resident TextEncForward, release.
    //   Phase B: acquire cond_enc, run all cond_ggml forwards consuming those
    //            cached hidden states into s.per_enc / s.per_enc_nc, release.
    // Intermediate CPU footprint peaks at roughly batch_n * 2 * S * H_text * 4
    // bytes (a few MB), negligible next to the GPU modules.
    if (s.instruction_str.empty()) {
        fprintf(stderr, "[Encode-Text] FATAL: instruction_str is empty (unknown task or orchestrator bug)\n");
        return -1;
    }

    // The switch rule leans on no run that reads the cover knobs splicing
    // its source back (#1187): one that would is failed here, before its
    // text encode, saying so -- its source's encodes have run by now.
    if (s.task.cover_knobs && splices_source_after_decode(s)) {
        fprintf(stderr, "[Encode-Text] FATAL: a run that reads the cover knobs splices its source\n");
        return synth_failed(s, AceSynthFailure::other, "a cover's run splices its source back");
    }
    s.need_enc_switch = cover_switches_context(s);

    BPETokenizer * bpe = store_bpe(ctx->store, ctx->params.text_encoder_path, ctx->text_enc_key.file_id);
    if (!bpe) {
        fprintf(stderr, "[Encode-Text] FATAL: store_bpe failed\n");
        return synth_failed(s, AceSynthFailure::model_unavailable, "the text encoder's tokenizer could not be loaded");
    }

    std::vector<TextEncForward> main_fwd(batch_n);
    std::vector<TextEncForward> nc_fwd(s.need_enc_switch ? batch_n : 0);
    int                         H_text = 0;

    // Phase A: text encoder.
    {
        Qwen3GGML * te = store_require_text_enc(ctx->store, ctx->text_enc_key);
        if (!te) {
            fprintf(stderr, "[Encode-Text] FATAL: store_require_text_enc failed\n");
            return synth_failed(s, AceSynthFailure::model_unavailable, "the text encoder could not be loaded");
        }
        ModelHandle te_guard(ctx->store, te);
        if (!ctx->params.use_fa) {
            te->use_flash_attn = false;
        }

        H_text = te->cfg.hidden_size;

        // Timed from here, the model in hand: the forwards themselves, as
        // Phase B's line times its own (cadenza-audio #95).
        s.timer.reset();
        for (int b = 0; b < batch_n; b++) {
            std::string text_str;
            std::string lyric_str;
            build_prompt_strings(reqs[b], s.instruction_str, s.duration, text_str, lyric_str);

            auto text_ids  = bpe_encode(bpe, text_str.c_str(), true);
            auto lyric_ids = bpe_encode(bpe, lyric_str.c_str(), true);
            int  S_text    = (int) text_ids.size();
            int  S_lyric   = (int) lyric_ids.size();

            main_fwd[b].S_text  = S_text;
            main_fwd[b].S_lyric = S_lyric;
            main_fwd[b].text_hidden.resize((size_t) H_text * S_text);
            qwen3_forward(te, text_ids.data(), S_text, main_fwd[b].text_hidden.data());
            main_fwd[b].lyric_embed.resize((size_t) H_text * S_lyric);
            qwen3_embed_lookup(te, lyric_ids.data(), S_lyric, main_fwd[b].lyric_embed.data());
        }

        if (s.need_enc_switch) {
            for (int b = 0; b < batch_n; b++) {
                std::string text_str;
                std::string lyric_str;
                build_prompt_strings(reqs[b], DIT_INSTR_TEXT2MUSIC, s.duration, text_str, lyric_str);

                auto text_ids  = bpe_encode(bpe, text_str.c_str(), true);
                auto lyric_ids = bpe_encode(bpe, lyric_str.c_str(), true);
                int  S_text    = (int) text_ids.size();
                int  S_lyric   = (int) lyric_ids.size();

                nc_fwd[b].S_text  = S_text;
                nc_fwd[b].S_lyric = S_lyric;
                nc_fwd[b].text_hidden.resize((size_t) H_text * S_text);
                qwen3_forward(te, text_ids.data(), S_text, nc_fwd[b].text_hidden.data());
                nc_fwd[b].lyric_embed.resize((size_t) H_text * S_lyric);
                qwen3_embed_lookup(te, lyric_ids.data(), S_lyric, nc_fwd[b].lyric_embed.data());
            }
        }

        fprintf(stderr, "[Encode-Text] Phase A: %d forward(s), %.1f ms\n",
                batch_n * (s.need_enc_switch ? 2 : 1), s.timer.ms());

        // Debug dump of sample 0 while text_hidden and lyric_embed are live.
        debug_dump_2d(&s.dbg, "text_hidden", main_fwd[0].text_hidden.data(), main_fwd[0].S_text, H_text);
        debug_dump_2d(&s.dbg, "lyric_embed", main_fwd[0].lyric_embed.data(), main_fwd[0].S_lyric, H_text);
    }

    // Phase B: condition encoder.
    int H_cond = 0;
    s.per_enc.resize(batch_n);
    s.per_enc_S.resize(batch_n);
    s.per_enc_nc.resize(batch_n);
    s.per_enc_S_nc.assign(batch_n, 0);
    {
        CondGGML * ce = store_require_cond_enc(ctx->store, ctx->cond_enc_key);
        if (!ce) {
            fprintf(stderr, "[Encode-Text] FATAL: store_require_cond_enc failed\n");
            return synth_failed(s, AceSynthFailure::model_unavailable, "the condition encoder could not be loaded");
        }
        ModelHandle ce_guard(ctx->store, ce);
        if (!ctx->params.use_fa) {
            ce->use_flash_attn = false;
        }
        ce->clamp_fp16 = ctx->params.clamp_fp16;

        H_cond = ce->lyric_cfg.hidden_size;

        // null_condition_emb lives on the DiTMeta. Empty when the model has none.
        s.null_cond_vec.resize(H_cond);
        if (!ctx->meta->null_cond_cpu.empty()) {
            memcpy(s.null_cond_vec.data(), ctx->meta->null_cond_cpu.data(), H_cond * sizeof(float));
        }

        for (int b = 0; b < batch_n; b++) {
            s.timer.reset();
            cond_ggml_forward(ce, main_fwd[b].text_hidden.data(), main_fwd[b].S_text, main_fwd[b].lyric_embed.data(),
                              main_fwd[b].S_lyric, s.timbre_feats.data(), s.S_ref_timbre, s.per_enc[b],
                              &s.per_enc_S[b]);
            fprintf(stderr, "[Encode-Text Batch%d] %d+%d tokens -> enc_S=%d, %.1f ms\n", b, main_fwd[b].S_text,
                    main_fwd[b].S_lyric, s.per_enc_S[b], s.timer.ms());
        }
        debug_dump_2d(&s.dbg, "enc_hidden", s.per_enc[0].data(), s.per_enc_S[0], H_cond);

        if (s.need_enc_switch) {
            for (int b = 0; b < batch_n; b++) {
                cond_ggml_forward(ce, nc_fwd[b].text_hidden.data(), nc_fwd[b].S_text, nc_fwd[b].lyric_embed.data(),
                                  nc_fwd[b].S_lyric, s.timbre_feats.data(), s.S_ref_timbre, s.per_enc_nc[b],
                                  &s.per_enc_S_nc[b]);
                fprintf(stderr, "[Encode-Text Batch%d] non-cover: %d+%d tokens -> enc_S=%d\n", b, nc_fwd[b].S_text,
                        nc_fwd[b].S_lyric, s.per_enc_S_nc[b]);
            }
        }
    }

    // find max s.enc_S across both encodings (cover + text2music),
    // pad shorter encodings with null_cond, stack into [H, s.max_enc_S, N]
    s.max_enc_S = 0;
    for (int b = 0; b < batch_n; b++) {
        if (s.per_enc_S[b] > s.max_enc_S) {
            s.max_enc_S = s.per_enc_S[b];
        }
        if (s.need_enc_switch && s.per_enc_S_nc[b] > s.max_enc_S) {
            s.max_enc_S = s.per_enc_S_nc[b];
        }
    }
    s.enc_S = s.max_enc_S;

    s.enc_hidden.resize((size_t) H_cond * s.max_enc_S * batch_n);
    for (int b = 0; b < batch_n; b++) {
        float * dst = s.enc_hidden.data() + (size_t) b * s.max_enc_S * H_cond;
        memcpy(dst, s.per_enc[b].data(), (size_t) s.per_enc_S[b] * H_cond * sizeof(float));
        for (int si = s.per_enc_S[b]; si < s.max_enc_S; si++) {
            memcpy(dst + si * H_cond, s.null_cond_vec.data(), H_cond * sizeof(float));
        }
    }

    // pad and stack text2music encoding (same s.max_enc_S for graph compatibility)
    if (s.need_enc_switch) {
        s.enc_hidden_nc.resize((size_t) H_cond * s.max_enc_S * batch_n);
        s.per_enc_S_nc_final.resize(batch_n);
        for (int b = 0; b < batch_n; b++) {
            float * dst = s.enc_hidden_nc.data() + (size_t) b * s.max_enc_S * H_cond;
            memcpy(dst, s.per_enc_nc[b].data(), (size_t) s.per_enc_S_nc[b] * H_cond * sizeof(float));
            for (int si = s.per_enc_S_nc[b]; si < s.max_enc_S; si++) {
                memcpy(dst + si * H_cond, s.null_cond_vec.data(), H_cond * sizeof(float));
            }
            s.per_enc_S_nc_final[b] = s.per_enc_S_nc[b];
        }
    }

    if (batch_n > 1) {
        fprintf(stderr, "[Encode-Text] Per-batch encoding done: max_enc_S=%d\n", s.max_enc_S);
    }

    return 0;
}

int ops_build_context(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s) {
    // Build s.context: [batch_n, s.T, s.ctx_ch] = src_latents[64] + chunk_mask[64]
    // Cover/Lego/Repaint: shared s.context replicated (s.cover_latents from src_audio).
    // Passthrough: per-batch detokenized FSQ codes + silence padding, mask = 1.0.
    // Text2music: silence only, mask = 1.0.
    const bool region = splices_source_after_decode(s);
    resolve_region_frames(s);
    if (region) {
        fprintf(stderr, "[Build-Context] Latent frames: [%d, %d) / %d\n", s.repaint_t0, s.repaint_t1, s.T);
        // A region with no frame -- within the frame slack of none, or past
        // the run's end -- would mask nothing and give back the source, unsaid
        // (#1129). prepare_region refuses it by the same rule,
        // before the encodes (#1137), for every task that splices today:
        // this is a backstop, uncounted, should a run reach here another way.
        if (s.repaint_t1 <= s.repaint_t0) {
            fprintf(stderr, "[Build-Context] ERROR: the region %.3fs..%.3fs covers no latent frame\n", s.rs, s.re);
            synth_refuse(s, kAceRefusalRegionNoFrame);
            return -1;
        }
    }

    // A task that reads the cover knobs works from its source's context:
    // its function sets use_source_context, held to here, where the context
    // is built from it (cadenza-audio #1187).
    if (s.task.cover_knobs && !s.use_source_context) {
        fprintf(stderr, "[Build-Context] FATAL: a cover's run without its source's context\n");
        return synth_failed(s, AceSynthFailure::other, "a cover's run without its source's context");
    }

    s.context.resize(batch_n * s.T * s.ctx_ch);

    if (s.use_source_context && s.have_cover) {
        // Cover/Lego/Repaint: build once, replicate (s.cover_latents are shared)
        std::vector<float> context_single(s.T * s.ctx_ch);
        for (int t = 0; t < s.T; t++) {
            // resolve_region_frames gave any other task [0, 0): out of it.
            bool          in_region = t >= s.repaint_t0 && t < s.repaint_t1;
            // repaint silences the zone (DiT generates fresh there).
            // lego keeps full cover everywhere (DiT hears the whole backing track).
            const float * src;
            if (s.is_repaint && in_region) {
                src = ctx->meta->silence_full.data() + t * s.Oc;
            } else {
                src = (t < s.T_cover) ? s.cover_latents.data() + t * s.Oc : ctx->meta->silence_full.data() + t * s.Oc;
            }
            // region tasks: explicit 0/1 mask. all others: 1.0 (training distribution).
            float mask_val;
            if (region) {
                mask_val = in_region ? 1.0f : 0.0f;
            } else {
                mask_val = 1.0f;  // training distribution: only 0/1 seen during training
            }
            for (int c = 0; c < s.Oc; c++) {
                context_single[t * s.ctx_ch + c] = src[c];
            }
            for (int c = 0; c < s.Oc; c++) {
                context_single[t * s.ctx_ch + s.Oc + c] = mask_val;
            }
        }
        for (int b = 0; b < batch_n; b++) {
            memcpy(s.context.data() + b * s.T * s.ctx_ch, context_single.data(), s.T * s.ctx_ch * sizeof(float));
        }
    } else {
        // Per-batch context from audio_codes or silence (text2music).
        // use_source_context with neither cover nor codes is an invalid state:
        // the orchestrator promised source context but provided nothing to condition on.
        if (s.use_source_context && !s.have_codes) {
            fprintf(stderr, "[Build-Context] FATAL: use_source_context but no cover_latents and no audio_codes\n");
            return -1;
        }

        // Decode batch items with audio codes through the FSQ detokenizer, cached
        // in CPU buffers before the fill loop so the detokenizer is held for the
        // shortest possible window under STRICT.
        std::vector<std::vector<float>> decoded_per_b(batch_n);
        std::vector<int>                decoded_T_per_b(batch_n, 0);

        // s.have_codes is already posed by ops_resolve_params over the same batch.
        bool any_codes = s.have_codes;

        if (any_codes) {
            DetokGGML * detok = store_require_fsq_detok(ctx->store, ctx->fsq_detok_key);
            if (!detok) {
                fprintf(stderr, "[Build-Context] FATAL: store_require_fsq_detok failed\n");
                return synth_failed(s, AceSynthFailure::model_unavailable, "the FSQ detokenizer could not be loaded");
            }
            ModelHandle detok_guard(ctx->store, detok);
            if (!ctx->params.use_fa) {
                detok->use_flash_attn = false;
            }

            for (int b = 0; b < batch_n; b++) {
                const std::vector<int> & codes_b = s.per_codes[b];
                if (codes_b.empty()) {
                    continue;
                }
                s.timer.reset();
                int T_5Hz        = (int) codes_b.size();
                int T_25Hz_codes = T_5Hz * 5;
                decoded_per_b[b].resize((size_t) T_25Hz_codes * s.Oc);

                int ret = detok_ggml_decode(detok, codes_b.data(), T_5Hz, decoded_per_b[b].data());
                if (ret < 0) {
                    fprintf(stderr, "[Build-Context Batch%d] FATAL: detokenizer decode failed\n", b);
                    return synth_failed(s, AceSynthFailure::encode_failed, "the audio codes' detokenizer decode failed");
                }
                fprintf(stderr, "[Build-Context Batch%d] Detokenizer: %.1f ms, %d codes\n", b, s.timer.ms(), T_5Hz);

                decoded_T_per_b[b] = T_25Hz_codes < s.T ? T_25Hz_codes : s.T;
                if (b == 0) {
                    debug_dump_2d(&s.dbg, "detok_output", decoded_per_b[b].data(), T_25Hz_codes, s.Oc);
                }
            }
        }

        // Fill s.context: decoded latents then silence, mask = 1.0 (training distribution).
        // The detokenizer is already released at this point; the CPU buffers in
        // decoded_per_b carry everything we need.
        for (int b = 0; b < batch_n; b++) {
            float *       ctx_dst   = s.context.data() + b * s.T * s.ctx_ch;
            const float * decoded   = decoded_per_b[b].data();
            int           decoded_T = decoded_T_per_b[b];

            for (int t = 0; t < s.T; t++) {
                const float * src =
                    (t < decoded_T) ? decoded + t * s.Oc : ctx->meta->silence_full.data() + (t - decoded_T) * s.Oc;
                for (int c = 0; c < s.Oc; c++) {
                    ctx_dst[t * s.ctx_ch + c] = src[c];
                }
                for (int c = 0; c < s.Oc; c++) {
                    ctx_dst[t * s.ctx_ch + s.Oc + c] = 1.0f;
                }
            }
        }
    }

    return 0;
}

int ops_build_context_silence(const AceSynth * ctx, int batch_n, SynthState & s) {
    // Cover mode: build silence s.context for audio_cover_strength switching
    // When step >= s.cover_steps, DiT switches from cover s.context to silence s.context
    // Repaint/lego_region: mask handles region; s.context switch never applies.
    // A cover's alone, by the task table (cover_switches_context, #1154): the
    // rule ops_encode_text decided its second encode by, on inputs nothing
    // between the two should change. Checked here (#1187): broken, the steps
    // after a switch would run on the wrong encoding, unsaid, so the run
    // fails, saying so. The rule's lean on no cover-knob run splicing its
    // source is checked before the text encode (ops_encode_text).
    s.cover_steps          = -1;
    const bool by_the_rule = cover_switches_context(s);
    if (by_the_rule != s.need_enc_switch) {
        fprintf(stderr, "[Context-Silence] FATAL: the switch rule says %d, the text encode decided %d\n", by_the_rule,
                s.need_enc_switch);
        return synth_failed(s, AceSynthFailure::other, "the cover's context switch and its text encode disagree");
    }
    if (by_the_rule) {
        float cover_strength = s.rr.audio_cover_strength;
        // Build silence s.context: all frames use silence_latent
        std::vector<float> silence_single(s.T * s.ctx_ch);
        for (int t = 0; t < s.T; t++) {
            const float * src = ctx->meta->silence_full.data() + t * s.Oc;
            for (int c = 0; c < s.Oc; c++) {
                silence_single[t * s.ctx_ch + c] = src[c];
            }
            for (int c = 0; c < s.Oc; c++) {
                silence_single[t * s.ctx_ch + s.Oc + c] = 1.0f;
            }
        }
        s.context_silence.resize(batch_n * s.T * s.ctx_ch);
        for (int b = 0; b < batch_n; b++) {
            memcpy(s.context_silence.data() + b * s.T * s.ctx_ch, silence_single.data(),
                   s.T * s.ctx_ch * sizeof(float));
        }
        s.cover_steps = (int) ((float) s.num_steps * cover_strength);
        fprintf(stderr, "[Context-Silence] audio_cover_strength=%.2f -> switch at step %d/%d\n", cover_strength,
                s.cover_steps, s.num_steps);
    }
    return 0;
}

void ops_init_noise(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s) {
    // Generate N s.noise samples (Philox4x32-10, matches torch.randn on CUDA with bf16).
    // Each batch item uses its own seed from the request.
    s.noise.resize(batch_n * s.Oc * s.T);
    s.seeds.resize(batch_n);
    for (int b = 0; b < batch_n; b++) {
        float * dst = s.noise.data() + b * s.Oc * s.T;
        s.seeds[b]  = reqs[b].seed;
        philox_randn(reqs[b].seed, dst, s.Oc * s.T, /*bf16_round=*/true);
        fprintf(stderr, "[Init-Noise Batch%d] Philox noise seed=%lld, [%d, %d] solver=%s\n", b,
                (long long) reqs[b].seed, s.T, s.Oc, s.rr.solver.c_str());
    }

    // cover_noise_strength: blend initial noise with clean source latents.
    // xt = nearest_t * noise + (1 - nearest_t) * clean_latents, then truncate schedule.
    // the FSQ roundtrip conditions on degraded latents, but noise blending needs
    // the clean VAE latents: clean_src_latents reads them wherever they are (the
    // roundtrip moves them to fsq_clean_latents; without one, cover_latents).
    // A cover's alone, by the task table (cover_blends_noise, #1154).
    if (cover_blends_noise(s)) {
        const std::vector<float> & blend_src             = clean_src_latents(s);
        float                      effective_noise_level = 1.0f - s.rr.cover_noise_strength;
        // find nearest timestep in s.schedule
        int                        start_idx             = 0;
        float                      best_dist             = fabsf(s.schedule[0] - effective_noise_level);
        for (int i = 1; i < s.num_steps; i++) {
            float dist = fabsf(s.schedule[i] - effective_noise_level);
            if (dist < best_dist) {
                best_dist = dist;
                start_idx = i;
            }
        }
        float nearest_t = s.schedule[start_idx];
        // blend: xt = nearest_t * s.noise + (1 - nearest_t) * clean_latents
        for (int b = 0; b < batch_n; b++) {
            float * n = s.noise.data() + b * s.Oc * s.T;
            for (int t = 0; t < s.T; t++) {
                int           t_src = t < s.T_cover ? t : s.T_cover - 1;
                const float * src   = blend_src.data() + t_src * s.Oc;
                for (int c = 0; c < s.Oc; c++) {
                    int idx = t * s.Oc + c;
                    n[idx]  = nearest_t * n[idx] + (1.0f - nearest_t) * src[c];
                }
            }
        }
        // truncate s.schedule
        s.schedule.erase(s.schedule.begin(), s.schedule.begin() + start_idx);
        s.num_steps = (int) s.schedule.size();
        // recalculate s.cover_steps with remaining steps
        if (s.cover_steps >= 0) {
            s.cover_steps = (int) ((float) s.num_steps * s.rr.audio_cover_strength);
        }
        fprintf(stderr,
                "[Init-Noise] cover_noise_strength=%.2f -> noise_level=%.4f, nearest_t=%.4f, remaining_steps=%d\n",
                s.rr.cover_noise_strength, effective_noise_level, nearest_t, s.num_steps);
    }

    // DiT Generate
    s.output.resize(batch_n * s.Oc * s.T);

    // Per-batch sequence lengths for attention padding masks.
    // Within a synth_batch_size group, all elements share the same s.T (same codes),
    // so s.per_S[b] = s.S for all b. The s.per_enc_S[] array has real encoder lengths
    // from per-batch text encoding above.
    // These become meaningful when the server/CLI batches requests with different s.T.
    s.per_S.assign(batch_n, s.S);

    // Debug dumps (sample 0)
    debug_dump_2d(&s.dbg, "noise", s.noise.data(), s.T, s.Oc);
    debug_dump_2d(&s.dbg, "context", s.context.data(), s.T, s.ctx_ch);

    fprintf(stderr, "[Init-Noise] Starting: T=%d, S=%d, enc_S=%d, steps=%d, batch=%d%s\n", s.T, s.S, s.enc_S,
            s.num_steps, batch_n, s.use_source_context ? " (cover)" : "");
}

int ops_dit_generate(const AceSynth * ctx, int batch_n, SynthState & s, AceProgress progress) {
    DiTGGML * dit = store_require_dit(ctx->store, ctx->dit_key);
    if (!dit) {
        fprintf(stderr, "[DiT-Generate] FATAL: store_require_dit failed\n");
        return synth_failed(s, AceSynthFailure::model_unavailable, "the DiT could not be loaded");
    }
    ModelHandle dit_guard(ctx->store, dit);
    if (!ctx->params.use_fa) {
        dit->use_flash_attn = false;
    }

    s.timer.reset();
    int dit_rc = dit_ggml_generate(
        dit, s.noise.data(), s.context.data(), s.enc_hidden.data(), s.enc_S, s.T, batch_n, s.num_steps,
        s.schedule.data(), s.output.data(), s.guidance_scale, &s.dbg,
        s.context_silence.empty() ? nullptr : s.context_silence.data(), s.cover_steps, progress, s.per_S.data(),
        s.per_enc_S.data(), s.enc_hidden_nc.empty() ? nullptr : s.enc_hidden_nc.data(),
        s.per_enc_S_nc_final.empty() ? nullptr : s.per_enc_S_nc_final.data(), s.seeds.data(), ctx->params.use_batch_cfg,
        s.rr.dcw_scaler, s.rr.dcw_high_scaler, s.rr.dcw_mode.c_str(), s.rr.solver.c_str(), s.rr.stork_substeps);
    if (dit_rc != 0) {
        // A cancel, or a graph the DiT could not allocate: run_task says a
        // cancel over this, as it saw the callback ask (cadenza-audio #1092).
        return synth_failed(s, AceSynthFailure::other, "the DiT's denoise did not run (a graph it could not allocate -- memory, most likely -- or a step that failed; on stderr)");
    }
    fprintf(stderr, "[DiT-Generate] Total: %.1f ms (%.1f ms/sample)\n", s.timer.ms(), s.timer.ms() / batch_n);

    // Latent post-processing before VAE decode: pred = pred * rescale + shift.
    // Skipped at defaults (1.0 / 0.0).
    if (s.rr.latent_rescale != 1.0f || s.rr.latent_shift != 0.0f) {
        fprintf(stderr, "[DiT-Generate] Latent post: shift=%.3f rescale=%.3f\n", s.rr.latent_shift,
                s.rr.latent_rescale);
        const int n = (int) s.output.size();
        for (int i = 0; i < n; i++) {
            s.output[i] = s.output[i] * s.rr.latent_rescale + s.rr.latent_shift;
        }
    }

    debug_dump_2d(&s.dbg, "dit_output", s.output.data(), s.T, s.Oc);
    return 0;
}

// Latent splice for ONE track: keep s.output for track b inside [t0, t1),
// copy s.cover_latents outside. Hard cut at frame boundary, the VAE tiled
// decoder smooths the seam in the waveform.
static void ops_vae_splice_track(SynthState & s, int b) {
    int copy_T = s.T_cover < s.T ? s.T_cover : s.T;
    float * dst = s.output.data() + (size_t) b * s.Oc * s.T;
    for (int t = 0; t < copy_T; t++) {
        if (t < s.repaint_t0 || t >= s.repaint_t1) {
            memcpy(dst + (size_t) t * 64, s.cover_latents.data() + (size_t) t * 64, 64 * sizeof(float));
        }
    }
}

// The crossfade at a latent region's edge, in samples (10 ms): no more than
// half the region.
static constexpr int kEdgeFadeSamples = 480;

// The frames of context either side of a latent region's edge frame that its
// source's decode there is given, so the samples about the edge decode as
// they do in the whole run.
static constexpr int kEdgeContextFrames = 16;

// The job's progress with its reports said only as cancel polls (step and
// total -1), and no PCM: a decode the take is not, which must not stream its
// audio to the player as more of the take, nor show as a decode pass.
struct CancelOnlyProgress {
    AceProgress inner;

    static bool poll(void * data, AceStage stage, int, int) {
        return ace_cancelled(static_cast<CancelOnlyProgress *>(data)->inner, stage);
    }

    AceProgress progress() {
        AceProgress p;
        p.fn   = &CancelOnlyProgress::poll;
        p.data = this;
        return p;
    }
};

// The source's latents (cover_latents, as the latent splice keeps them)
// decoded about frame `frame`, into s.edge_src[k] -- once a job, and once for
// both edges in one frame. 0, decoded or held already; 1, no source there or
// a decode that failed (the edge left as generated); -1, cancelled.
static int ops_edge_source(VAEGGML * vae, const AceSynth * ctx, SynthState & s, int k, int frame,
                           AceProgress progress) {
    if (s.edge_src_at[k] >= 0) {
        return 0;
    }
    if (s.edge_src_at[k] == -2) {
        return 1;
    }
    const int other = 1 - k;
    if (s.edge_src_at[other] >= 0 && s.edge_src_frame[other] == frame) {
        s.edge_src[k]       = s.edge_src[other];
        s.edge_src_at[k]    = s.edge_src_at[other];
        s.edge_src_T[k]     = s.edge_src_T[other];
        s.edge_src_frame[k] = frame;
        return 0;
    }
    // A frame past the source's (a patch's rounding, a pad's end) has no
    // source to decode.
    const int w0 = std::max(frame - kEdgeContextFrames, 0);
    const int w1 = std::min(frame + 1 + kEdgeContextFrames, s.T_cover);
    if (frame >= s.T_cover || w1 <= w0) {
        s.edge_src_at[k] = -2;
        return 1;
    }
    // A cancel is what the decode's own polls saw, not a poll after it.
    CancelSeen         seen{ progress };
    CancelOnlyProgress quiet{ seen.progress() };
    std::vector<float> win((size_t) 2 * (w1 - w0) * ACE_LATENT_HOP);
    // Planar at the decode's own length, as ops_vae_decode_track reads it.
    const int          got = vae_ggml_decode_tiled(vae, s.cover_latents.data() + (size_t) w0 * 64, w1 - w0, win.data(),
                                                   (w1 - w0) * ACE_LATENT_HOP, ctx->params.vae_chunk,
                                                   ctx->params.vae_overlap, quiet.progress());
    if (got <= 0) {
        if (seen.cancelled) {
            return -1;
        }
        fprintf(stderr, "[Latent-Edge] WARNING: the source's decode about frame %d failed: the edge as generated\n",
                frame);
        s.edge_src_at[k] = -2;
        return 1;
    }
    win.resize((size_t) 2 * got);
    s.edge_src[k]       = std::move(win);
    s.edge_src_at[k]    = w0 * ACE_LATENT_HOP;
    s.edge_src_T[k]     = got;
    s.edge_src_frame[k] = frame;
    return 0;
}

// A latent region's edges at their own samples (cadenza-audio #1140). With no
// source audio to splice from, its frames round out to every frame it
// touches, so a region 5.00..5.01 s was generated to 5.04 s. At an edge
// inside a frame, the samples between the edge and the frame's bound are
// the source's decode (ops_edge_source); the take crossfades to it over
// kEdgeFadeSamples inside the region, and back to the whole run's decode
// over as many past the frame's bound. An edge on a frame's bound is left
// as it was. 0, or -1 for a cancel.
static int ops_latent_edges(VAEGGML * vae, const AceSynth * ctx, SynthState & s, float * audio, int T_audio,
                            AceProgress progress) {
    const int start_s = std::clamp(sec_samples_nearest(s.rs), 0, T_audio);
    const int end_s   = std::clamp(sec_samples_nearest(s.re), start_s, T_audio);
    const int frame_s = std::min(s.repaint_t0 * ACE_LATENT_HOP, T_audio);
    const int frame_e = std::min(s.repaint_t1 * ACE_LATENT_HOP, T_audio);
    const int fade    = std::max(std::min(kEdgeFadeSamples, (end_s - start_s) / 2), 1);
    // The take's sample si on channel ch, from the source's decode k.
    auto      src     = [&](int k, int ch, int si) {
        const int at = si - s.edge_src_at[k];
        return at >= 0 && at < s.edge_src_T[k] ? s.edge_src[k][(size_t) ch * s.edge_src_T[k] + at] : 0.0f;
    };
    // Blend [a, b) from `from` to `to` (each: true the source's, false the
    // take's), linear.
    // Held to the source's decode: a blend past it is cut short there.
    auto      blend   = [&](int k, int a, int b, bool from_src, bool to_src) {
        a = std::max({ a, 0, s.edge_src_at[k] });
        b = std::min({ b, T_audio, s.edge_src_at[k] + s.edge_src_T[k] });
        for (int ch = 0; ch < 2; ch++) {
            float * pred = audio + (size_t) ch * T_audio;
            for (int si = a; si < b; si++) {
                const float w  = (b - a) > 0 ? ((float) (si - a) + 0.5f) / (float) (b - a) : 1.0f;
                const float sv = src(k, ch, si);
                const float f  = from_src ? sv : pred[si];
                const float tv = to_src ? sv : pred[si];
                pred[si]       = f + (tv - f) * w;
            }
        }
    };
    if (start_s > frame_s) {
        const int rc = ops_edge_source(vae, ctx, s, 0, s.repaint_t0, progress);
        if (rc < 0) {
            return -1;
        }
        if (rc == 0) {
            blend(0, frame_s - fade, frame_s, false, true);
            blend(0, frame_s, start_s, true, true);
            blend(0, start_s, start_s + fade, true, false);
            fprintf(stderr, "[Latent-Edge] start at sample %d, not frame %d's %d\n", start_s, s.repaint_t0, frame_s);
        }
    }
    if (end_s < frame_e) {
        const int rc = ops_edge_source(vae, ctx, s, 1, s.repaint_t1 - 1, progress);
        if (rc < 0) {
            return -1;
        }
        // The fade back needs the source's decode past the frame's bound: a
        // region ending in the source's last frame, the run going on past it
        // (a patch's rounding), has none, and is left as generated -- not
        // cut from the source's decode to the run's at the bound, a click.
        const int past = std::min(frame_e + fade, T_audio);
        if (rc == 0 && s.edge_src_at[1] + s.edge_src_T[1] >= past) {
            blend(1, end_s - fade, end_s, false, true);
            blend(1, end_s, frame_e, true, true);
            blend(1, frame_e, frame_e + fade, true, false);
            fprintf(stderr, "[Latent-Edge] end at sample %d, not frame %d's %d\n", end_s, s.repaint_t1, frame_e);
        }
    }
    return 0;
}

// Why a decode failed, as synth_failed says it (cadenza-audio #1286): a
// cancel, or (kAceVae*) the decoder the store could not give. A take's own
// decode that made nothing says why through ops_vae_decode_track's `empty`,
// and fails the decode, the batch's or the lone take's.
static constexpr const char * kDecodeCancelled = "the decode was cancelled";
static constexpr const char * kDecodeNoBuffer  = "the VAE decode's output could not be allocated (memory)";

// The VAE decoder from the store, or NULL said as model_unavailable.
static VAEGGML * require_vae_dec(const AceSynth * ctx, SynthState & s) {
    VAEGGML * vae = store_require_vae_dec(ctx->store, ctx->vae_dec_key);
    if (!vae) {
        fprintf(stderr, "[VAE-Decode] FATAL: store_require_vae_dec failed\n");
        synth_failed(s, AceSynthFailure::model_unavailable, kAceVaeDecoderUnavailable);
    }
    return vae;
}

// Why a take's decode made no audio: its kind and words, for synth_failed.
struct TakeEmpty {
    AceSynthFailure kind = AceSynthFailure::none;
    const char *    why  = nullptr;
};

// Decode ONE track: run the tiled VAE decoder over track b's latent and fill
// *out. A decode failure nulls *out, says why in *empty, and returns 0 -- its
// caller fails the decode for it (decode_take); a cancellation returns -1.
// out may point at one element of a batch array or at a standalone AceAudio
// -- the element is all this function sees.
static int ops_vae_decode_track(VAEGGML *        vae,
                                const AceSynth * ctx,
                                int              b,
                                AceAudio *       out,
                                SynthState &     s,
                                AceProgress      progress,
                                TakeEmpty &      empty) {
    int T_latent    = s.T;
    int T_audio_max = T_latent * ACE_LATENT_HOP;

    float * dit_out = s.output.data() + (size_t) b * s.Oc * s.T;

    // Decode straight into the take's own buffer: the decoder writes [2, T_audio]
    // packed, so no staging copy is needed. A staging vector held the take
    // twice at the end of every decode (~66 MB each at 180 s), on the stage
    // a 4 GB phone is closest to its page limit (erichchampion/cadenza-audio#752).
    out->samples     = NULL;
    out->n_samples   = 0;
    out->sample_rate = ACE_SAMPLE_RATE;
    float * audio    = (float *) malloc((size_t) 2 * T_audio_max * sizeof(float));
    if (!audio) {
        fprintf(stderr, "[VAE-Decode Batch%d] ERROR: OOM allocating output (%d samples)\n", b, 2 * T_audio_max);
        empty = { AceSynthFailure::out_of_memory, kDecodeNoBuffer };
        return 0;
    }

    s.timer.reset();
    // A cancel is what the decode's own polls saw, not a poll after it.
    CancelSeen seen{ progress };
    int        T_audio = failed_by_test(g_test_fail_vae_decode) ?
                             -1 :
                             vae_ggml_decode_tiled(vae, dit_out, T_latent, audio, T_audio_max, ctx->params.vae_chunk,
                                                   ctx->params.vae_overlap, seen.progress());
    // A decode of no sample is a take of no audio, as a failed one is.
    if (T_audio <= 0) {
        free(audio);
        if (seen.cancelled) {
            fprintf(stderr, "[VAE-Decode Batch%d] Cancelled\n", b);
            return synth_failed(s, AceSynthFailure::cancelled, kDecodeCancelled);
        }
        fprintf(stderr, "[VAE-Decode Batch%d] ERROR: decode failed\n", b);
        empty = { AceSynthFailure::other, kAceVaeDecodeFailed };
        return 0;
    }
    fprintf(stderr, "[VAE-Decode Batch%d] Decode: %.1f ms\n", b, s.timer.ms());

    if (b == 0) {
        debug_dump_2d(&s.dbg, "vae_audio", audio, 2, T_audio);
    }

    // A shorter decode gives back the tail; a failed shrink keeps the larger block.
    if (T_audio < T_audio_max) {
        if (float * fit = (float *) realloc(audio, (size_t) 2 * (T_audio > 0 ? T_audio : 1) * sizeof(float))) {
            audio = fit;
        }
    }
    out->samples   = audio;
    out->n_samples = T_audio;

    // A latent region, its edges at their own samples (#1140).
    if (splices_source_after_decode(s) && s.padded_src.empty() && s.have_cover && s.T_cover > 0 &&
        ops_latent_edges(vae, ctx, s, audio, T_audio, progress) != 0) {
        free(audio);
        out->samples   = NULL;
        out->n_samples = 0;
        fprintf(stderr, "[VAE-Decode Batch%d] Cancelled\n", b);
        return synth_failed(s, AceSynthFailure::cancelled, kDecodeCancelled);
    }

    // A take spliced from its source as audio is as long as its source with
    // its pads, in samples: not the whole frames the decode gives, which
    // drop the source's part frame or keep the pad's run-on to a frame, so
    // two takes of one source came out at different lengths (cadenza-audio
    // #1142). The decode is held to it; a part it gives short of it is the
    // source's, as every sample outside the region is. Planar: the second
    // channel moved to the new stride.
    if (splices_source_after_decode(s) && s.take_samples > 0 && T_audio != s.take_samples &&
        (size_t) s.take_samples * 2 <= s.padded_src.size()) {
        const int T_take = s.take_samples;
        bool      held   = false;
        if (T_take < T_audio) {
            memmove(audio + T_take, audio + T_audio, (size_t) T_take * sizeof(float));
            if (float * fit = (float *) realloc(audio, (size_t) 2 * T_take * sizeof(float))) {
                audio = fit;
            }
            held = true;
        } else if (float * grown = (float *) realloc(audio, (size_t) 2 * T_take * sizeof(float))) {
            audio = grown;
            memmove(audio + T_take, audio + T_audio, (size_t) T_audio * sizeof(float));
            for (int ch = 0; ch < 2; ch++) {
                for (int si = T_audio; si < T_take; si++) {
                    audio[(size_t) ch * T_take + si] = s.padded_src[(size_t) si * 2 + ch];
                }
            }
            held = true;
        } else {
            fprintf(stderr, "[VAE-Decode Batch%d] WARNING: OOM holding the take to %d samples\n", b, T_take);
        }
        if (held) {
            out->samples   = audio;
            out->n_samples = T_take;
            T_audio        = T_take;
        }
    }

    // Waveform hard splice (audio path only): replace out-of-zone samples
    // with the original source PCM. The VAE roundtrip is lossy, so this
    // restores bit-exact fidelity outside the region. Skipped on the
    // latent path (no original waveform available, single VAE decode is
    // already the cleanest output we can produce).
    if (splices_source_after_decode(s) && !s.padded_src.empty()) {
        int       T_src   = (int) (s.padded_src.size() / 2);
        // At the region's own samples, not its frames': the frames round out
        // to cover every frame the region touches, and cutting there would
        // put up to a frame (40 ms) of generated audio over the source past
        // the region asked for (#1129). Held inside the frames the DiT
        // generated, which the frame slack can leave a few samples short of
        // the region's own bounds.
        const int T_clip  = T_audio < T_src ? T_audio : T_src;
        const int gen_s   = std::min(s.repaint_t0 * ACE_LATENT_HOP, T_clip);
        const int gen_e   = std::clamp(s.repaint_t1 * ACE_LATENT_HOP, gen_s, T_clip);
        const int start_s = std::clamp(sec_samples_nearest(s.rs), gen_s, gen_e);
        const int end_s   = std::clamp(sec_samples_nearest(s.re), start_s, gen_e);
        for (int ch = 0; ch < 2; ch++) {
            float * pred = out->samples + (size_t) ch * T_audio;
            for (int si = 0; si < start_s && si < T_clip; si++) {
                pred[si] = s.padded_src[(size_t) si * 2 + ch];
            }
            for (int si = end_s; si < T_clip; si++) {
                pred[si] = s.padded_src[(size_t) si * 2 + ch];
            }
        }
        fprintf(stderr, "[WAV-Splice Batch%d] hard splice samples [%d, %d) / %d\n", b, start_s, end_s, T_clip);
    }
    return 0;
}

// One take decoded, a take that made no audio a failure said why -- never a
// success with an empty take, the batch's or a lone one's (cadenza-audio
// #1286): 0, or -1 with the decode's failure set.
static int decode_take(VAEGGML *        vae,
                       const AceSynth * ctx,
                       int              b,
                       AceAudio *       out,
                       SynthState &     s,
                       AceProgress      progress) {
    TakeEmpty empty;
    if (ops_vae_decode_track(vae, ctx, b, out, s, progress, empty) != 0) {
        return -1;
    }
    if (!out->samples || out->n_samples <= 0) {
        fprintf(stderr, "[VAE-Decode Batch%d] ERROR: the take decoded to no audio\n", b);
        s.failed_take = b;
        return synth_failed(s, empty.why ? empty.kind : AceSynthFailure::other,
                            empty.why ? empty.why : kAceVaeDecodeFailed);
    }
    return 0;
}

int ops_vae_decode(const AceSynth * ctx, int batch_n, AceAudio * out, SynthState & s, AceProgress progress) {
    VAEGGML * vae = require_vae_dec(ctx, s);
    if (!vae) {
        return -1;
    }
    ModelHandle vae_guard(ctx->store, vae);

    bool have_region = splices_source_after_decode(s);
    if (have_region && s.have_cover && s.T_cover > 0) {
        for (int b = 0; b < batch_n; b++) {
            ops_vae_splice_track(s, b);
        }
        fprintf(stderr, "[Latent-Splice] kept generated frames [%d, %d) / %d, source elsewhere\n", s.repaint_t0,
                s.repaint_t1, s.T);
    }

    for (int b = 0; b < batch_n; b++) {
        if (decode_take(vae, ctx, b, &out[b], s, progress) != 0) {
            return -1;
        }
    }
    return 0;
}

// Decode exactly one track of the job: same splice + tiled decode as the
// batch path, scoped to `track`. Decode-on-demand for embedders (#20 follow
// up): first audio for take 0 must not wait on the VAE decoding takes 1..n.
// The other tracks' latents stay parked in the job, decodable afterwards.
int ops_vae_decode_one(const AceSynth * ctx, int track, AceAudio * out, SynthState & s, AceProgress progress) {
    VAEGGML * vae = require_vae_dec(ctx, s);
    if (!vae) {
        return -1;
    }
    ModelHandle vae_guard(ctx->store, vae);

    if (splices_source_after_decode(s) && s.have_cover && s.T_cover > 0) {
        ops_vae_splice_track(s, track);
        fprintf(stderr, "[Latent-Splice] kept generated frames [%d, %d) / %d, source elsewhere\n", s.repaint_t0,
                s.repaint_t1, s.T);
    }

    return decode_take(vae, ctx, track, out, s, progress);
}
