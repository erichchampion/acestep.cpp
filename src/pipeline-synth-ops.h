#pragma once
// pipeline-synth-ops.h: primitive operations of the synthesis pipeline
//
// Each op is a single step of phase 1 or phase 2 (VAE encode, FSQ roundtrip,
// text encoding, context build, noise init, DiT generate, VAE decode). The
// orchestrator in pipeline-synth.cpp calls them in sequence. SynthState and
// AceSynth are defined in pipeline-synth-impl.h.

#include "audio-frames.h"
#include "pipeline-synth.h"
#include "progress.h"

#include <vector>

struct AceSynth;
struct SynthInput;
struct SynthState;

// Phase 1 primitives.

// Encode the source into cover_latents: its latents when given, else its
// audio. Sets s.have_cover, s.cover_latents, s.T_cover.
int ops_encode_src(const AceSynth * ctx, const SynthInput & src, SynthState & s, AceProgress progress = {});

// FSQ roundtrip on cover_latents (cover mode only).
// 0, or -1 when it could not run: a cover is not run on clean latents in its
// place, unsaid (cadenza-audio #1042).
int ops_fsq_roundtrip(const AceSynth * ctx, SynthState & s);

// Whether `codes` parse to any code, as ops_resolve_params reads them: a
// string of commas and spaces alone is none. The batch rule refuses a
// text2music's codes that are not empty yet hold none (cadenza-audio #1159).
bool ops_codes_given(const std::string & codes);

// The latent frames one audio code holds: codes at 5 Hz, latents at 25 Hz.
inline constexpr int ACE_LATENT_FRAMES_PER_CODE = 5;

// The duration a run of no source and no codes is as long as: its first
// request's, or the engine's default 30 s for none (ops_resolve_params).
inline constexpr float ACE_DEFAULT_DURATION_SEC = 30.0f;
float ops_request_duration(const AceRequest & r);

// The latent frames `codes` set a run to, before its patch: ops_resolve_T's
// length for a run from codes; 0 for none (cadenza-audio #1193).
long long ops_codes_frames(const std::string & codes);

// Resolve shared DiT params (steps, guidance, shift) and scan audio_codes.
int ops_resolve_params(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s);

// Build flow-matching timestep schedule.
void ops_build_schedule(SynthState & s);

// Resolve T (latent frame count) and S (patch count).
int ops_resolve_T(const AceSynth * ctx, SynthState & s);

// The part of a reference the timbre path reads, as upstream ACE-Step 1.5
// samples it (process_reference_audio): three segments of `seg` frames, one
// from each third of the reference -- upstream's 3 x 10 s. Upstream places
// each at random in its third; here each is centred, so a take is the same
// from its seed (cadenza-audio #1147). `in` holds `n` frames of `width`
// floats (2 for interleaved stereo samples, 64 for latents). A reference
// longer than 3 * seg frames is cropped into `out`; a shorter one is first
// repeated until it is that long at least, as upstream repeats it (#1172);
// either way true is returned. One exactly 3 * seg frames long is read
// whole -- its crop is itself -- as is an empty one: false, `out` untouched.
bool timbre_crop(const float * in, int n, int width, int seg, std::vector<float> & out);

// timbre_crop's crop of a reference that is not read whole (n > 0 and not
// 3 * seg frames), written to `out`, 3 * seg * width floats the caller holds.
void timbre_crop_into(const float * in, int n, int width, int seg, float * out);

// Upstream's segment: 10 s, in samples and in latent frames; a reference
// reads three of them, one from each third -- what the encode reads of any
// reference, cropped or repeated to it, and what cadenza-audio's memory plan
// charges for one (cadenza-audio #1173).
inline constexpr int ACE_TIMBRE_SEGMENT_SAMPLES = 10 * ACE_SAMPLE_RATE;
inline constexpr int ACE_TIMBRE_SEGMENT_FRAMES  = ACE_TIMBRE_SEGMENT_SAMPLES / ACE_LATENT_HOP;
inline constexpr int ACE_TIMBRE_SEGMENTS        = 3;
inline constexpr int ACE_TIMBRE_READ_SAMPLES    = ACE_TIMBRE_SEGMENTS * ACE_TIMBRE_SEGMENT_SAMPLES;
// What the timbre encoder reads with no reference, or one silent or whose
// encode failed: the silence latent's first 750 frames, 30 s -- upstream's
// infer_refer_latent (silence_latent[:, :750, :]), not one frame. The
// encoder attends across every frame before taking frame 0, so the two
// condition differently (cadenza-audio #1180).
inline constexpr int ACE_TIMBRE_SILENCE_FRAMES  = ACE_TIMBRE_SEGMENTS * ACE_TIMBRE_SEGMENT_FRAMES;
static_assert(ACE_TIMBRE_SILENCE_FRAMES == 750, "upstream's no-reference timbre is 750 frames");

// A reference's interleaved stereo samples, malloc'd, cut to what its timbre
// encode reads (timbre_crop at ACE_TIMBRE_SEGMENT_SAMPLES): one longer than
// the read has `in` freed and the crop returned, with `len` its samples,
// ACE_TIMBRE_READ_SAMPLES; one no longer is returned as it was, for the
// encode to repeat as it repeats any. The encode then reads the crop whole,
// so a take is the same as from the whole reference. For the tools, so a
// job holds 30 s of a reference, not an hour's decode (cadenza-audio #1173).
// NULL, with `in` freed, if the crop can't be had.
float * timbre_crop_samples(float * in, int & len);

// Encode timbre from the reference: its latents when given, else its audio
// via VAE, else silence, either cropped by timbre_crop first. Sets
// s.timbre_feats and s.S_ref_timbre.
int ops_encode_timbre(const AceSynth * ctx, const SynthInput & ref, SynthState & s, AceProgress progress = {});

// Per-batch text + lyric encoding (main pass + optional non-cover pass).
// Stacks results into s.enc_hidden / s.enc_hidden_nc.
int ops_encode_text(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s);

// Build DiT context tensor [batch_n, T, ctx_ch] = src_latents(64) | mask(64).
int ops_build_context(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s);

// Build silence context + cover_steps for audio_cover_strength switching.
// 0, or -1 through synth_failed when the switch rule and ops_encode_text's
// need_enc_switch disagree -- the steps after a switch would run on the
// wrong encoding (cadenza-audio #1187).
int ops_build_context_silence(const AceSynth * ctx, int batch_n, SynthState & s);

// Init noise tensor (Philox) + cover noise blend + per_S.
void ops_init_noise(const AceSynth * ctx, const AceRequest * reqs, int batch_n, SynthState & s);

// Run the DiT denoising loop.
int ops_dit_generate(const AceSynth * ctx, int batch_n, SynthState & s, AceProgress progress);

// Phase 2 primitive.

// Latent splice for repaint/lego (kept generated frames inside [t0, t1),
// source latents elsewhere) followed by VAE decode for every batch item.
// Returns 0 on success, -1 on error/cancel.
int ops_vae_decode(const AceSynth * ctx, int batch_n, AceAudio * out, SynthState & s, AceProgress progress);

// Decode exactly one track of the job into *out. Same splice and tiled decode
// as ops_vae_decode, scoped to `track`; the other tracks' latents stay parked
// in the job state and remain decodable. `track` must be within the batch.
int ops_vae_decode_one(const AceSynth * ctx, int track, AceAudio * out, SynthState & s, AceProgress progress);
