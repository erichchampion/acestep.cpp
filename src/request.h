#pragma once
// request.h: AceStep generation request (JSON serialization)
//
// Pure data container + JSON read/write. Zero business logic.

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

struct yyjson_mut_doc;
struct yyjson_mut_val;

struct AceRequest {
    // text content
    std::string caption;  // ""
    std::string lyrics;   // ""

    // metadata (user-provided or LLM-enriched)
    int         bpm;             // 0 = unset
    float       duration;        // 0 = unset
    std::string keyscale;        // "" = unset
    std::string timesignature;   // "" = unset
    std::string vocal_language;  // "" = unset

    // generation
    int     lm_batch_size;     // 1 (number of LLM variations)
    int     synth_batch_size;  // 1 (synth batch: number of DiT variations per request)
    int64_t seed;              // -1 = random. DiT Philox noise consumes the low
                               // 32 bits. Stored in int64_t to land positive
                               // after rd(). Range [0, UINT32_MAX], matches the
                               // Python ACE-Step reference (random.randint(0, 2**32 - 1)).

    // LM control
    float       lm_temperature;      // 0.85
    float       lm_cfg_scale;        // 2.0
    float       lm_top_p;            // 0.9
    int         lm_top_k;            // 0 = disabled (matches Python None)
    std::string lm_negative_prompt;  // ""
    int64_t     lm_seed;             // -1 = random. mt19937 consumes the low 32
                                     // bits. Same int64_t storage trick as seed
                                     // above: rd() lands positive, no -1
                                     // collision, no mask needed.
    bool        use_cot_caption;     // true = LLM enriches caption via CoT

    // codes (Python-compatible string: "3101,11837,27514,...")
    // empty = text2music (silence context), non-empty = cover mode
    std::string audio_codes;  // ""

    // DiT control (0 = auto-detect from model: turbo vs base/sft)
    int   inference_steps;  // 0 = auto (turbo: 8, base/sft: 50)
    float guidance_scale;   // 0 = auto (1.0 for all models)
    float shift;            // 0 = auto (turbo: 3.0, base/sft: 1.0)

    // Differential Correction in Wavelet domain (CVPR 2026, arXiv:2604.16044).
    // Sampler-side correction for SNR-t bias in flow matching.
    // dcw_mode = "low"|"high"|"double"|"pix". dcw_scaler applies to the low
    // band in "low" and "double", to all bands in "high" and "pix". In
    // "double", dcw_high_scaler is the independent scaler for the high
    // band. Both scalers are modulated by t_curr. 0.0 disables (bit-perfect
    // master). Paper-recommended starting value: 0.1.
    float       dcw_scaler;       // 0.0 (disabled)
    float       dcw_high_scaler;  // 0.0 (only read in mode "double")
    std::string dcw_mode;         // "low"

    // cover mode (active when source audio is provided)
    float audio_cover_strength;  // 1.0 (0-1, fraction of DiT steps using source context)
    float cover_noise_strength;  // 0.0 (0-1, how close to source: 0=pure noise, 1=source)

    // repaint region (requires source audio)
    // start: seconds offset. 0 = source start. Negative = outpaint before source.
    // end: seconds offset. Negative = source duration (sentinel).
    //      Values beyond source duration outpaint after source.
    float repainting_start;  // 0
    float repainting_end;    // -1

    // Latent post-processing applied after DiT sampling, before VAE decode:
    //   pred = pred * latent_rescale + latent_shift
    // Defaults are no-op.
    float latent_shift;    // 0.0
    float latent_rescale;  // 1.0

    // Custom flow matching schedule: comma-separated floats,
    // e.g. "0.97,0.76,0.615,0.5,0.395,0.28,0.18,0.085,0". When non-empty,
    // overrides inference_steps and shift. The trailing endpoint is the x0
    // target dropped by the sampler, so a CSV of N values yields N-1 steps.
    std::string custom_timesteps;  // ""

    // task type: one of text2music, cover, cover-nofsq, repaint, lego, extract, complete.
    // Default: text2music.
    std::string task_type;  // "text2music"

    // track name for lego/extract/complete (e.g. "vocals", "drums", "guitar")
    std::string track;  // ""

    // Solver name resolved by solver_lookup() (see src/solvers).
    // Accepted values: "euler", "sde", "dpm3m", "stork4".
    std::string solver;          // "euler"
    int         stork_substeps;  // 10, only used by the "stork4" solver

    // LM mode: "generate" (full: metadata + lyrics + codes),
    // "inspire" (short query -> metadata + lyrics, no codes),
    // "format" (caption + lyrics -> metadata + lyrics, no codes). Default: generate.
    std::string lm_mode;  // "generate"

    // Audio output format: "mp3", "wav16", "wav24", "wav32". Default: mp3.
    std::string output_format;  // "mp3"

    // model selection. synth_model, lm_model and vae are resolved through
    // the registry scanned from --models <dir>, by both the HTTP server and
    // the CLI binaries. An empty value falls to the first matching entry of
    // the registry. adapter and adapter_scale are read by server and
    // ace-synth and resolved against --adapters <dir> when set.
    std::string synth_model;    // ""
    std::string lm_model;       // ""
    std::string adapter;        // ""
    float       adapter_scale;  // 1.0
    std::string vae;            // ""

    // audio output: peak clip via percentile normalization.
    // 0 = peak normalization (100.0000th percentile, no clipping).
    // 10 = default (99.9990th percentile, clips top 0.001%).
    // 999 = max (99.9001th percentile, clips top 0.1%).
    int peak_clip;  // 10

    // audio output: MP3 encoder bitrate in kbps. Applies only when
    // output_format is "mp3". WAV outputs ignore this field.
    int mp3_bitrate;  // 128
};

// Initialize all fields to defaults (matches Python GenerationParams defaults)
void request_init(AceRequest * r);

// Whether a caption is one: not empty, and not white space alone -- the white
// space the app's models trim (Swift's .whitespacesAndNewlines: ASCII tab to
// carriage return, U+0085, and the Unicode space and line separators, Zs, Zl,
// Zp), read from the caption's UTF-8 (cadenza-audio #1123). Every caption
// check reads it: the synth's batch rule, the LM's, the server's.
bool request_caption_given(const std::string & caption);

// Parse JSON file into struct. Missing fields keep their defaults.
// Returns false on file error or malformed JSON.
bool request_parse(AceRequest * r, const char * path);

// Parse JSON string into struct. Missing fields keep their defaults.
// Returns false on malformed JSON.
bool request_parse_json(AceRequest * r, const char * json);

// Keys a caller adds to a request's JSON object beside its fields, through
// yyjson (`root` is the object, `doc` its document): a result's own report,
// such as understand's window (cadenza-audio #1179). Empty: none.
using RequestJsonExtra = std::function<void(yyjson_mut_doc * doc, yyjson_mut_val * root)>;

// Write struct to JSON file (overwrites), with `extra`'s keys if any.
// Returns false on file error.
bool request_write(const AceRequest * r, const char * path, const RequestJsonExtra & extra = {});

// Serialize struct to JSON string, with `extra`'s keys if any.
// sparse=true: omit fields at their default value (for cards and exports).
// sparse=false: serialize all fields (for /props documentation).
std::string request_to_json(const AceRequest * r, bool sparse = true, const RequestJsonExtra & extra = {});

// Parse JSON: single object {} or array [{}, ...] into a vector.
// Returns false on malformed JSON, a root that is neither object nor array,
// or an array holding a non-object, and then appends nothing; a valid empty
// array returns true with nothing appended, for the caller to refuse.
bool request_parse_json_array(const char * json, std::vector<AceRequest> * out);

// Dump human-readable summary to stream (debug)
void request_dump(const AceRequest * r, FILE * f);

// The seed of take i of a request seeded `base`: base + i. A resolved base
// wraps within int64's non-negative range, so one at or near INT64_MAX --
// where the parser holds a larger one -- never overflows into a negative
// seed, which means random (cadenza-audio #1182). A negative base, one no
// caller resolved, is kept as before: it can't overflow upward.
inline int64_t request_take_seed(int64_t base, int i) {
    if (base < 0) {
        return base + i;
    }
    return (int64_t) (((uint64_t) base + (uint64_t) i) & (uint64_t) INT64_MAX);
}

// Resolve seed: if negative, replace with a hardware random value.
void request_resolve_seed(AceRequest * r);

// Resolve LM seed: if negative, replace with a hardware random value.
void request_resolve_lm_seed(AceRequest * r);
