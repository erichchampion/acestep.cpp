// test-model-store.cpp: exercise ModelStore with real GGUF loads.
//
// Runs the store in both policies and prints what's resident at each step.
// Serves as living documentation of the expected require / release flow
// and catches regressions in eviction or refcounting logic.
//
// Usage:
//   ./test-model-store --models <dir>
//
// Scans the registry exactly like the CLI binaries and picks the first entry
// of each bucket (LM, DiT, VAE).

#include "audio-frames.h"
#include "backend-config.h"
#include "backend.h"
#include "model-registry.h"
#include "model-store.h"
#include "pipeline-lm.h"
#include "pipeline-synth-impl.h"
#include "pipeline-synth-ops.h"
#include "pipeline-synth.h"
#include "pipeline-understand.h"
#include "prompt.h"
#include "task-types.h"
#include "version.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>

static void dump(ModelStore * s, const char * tag) {
    fprintf(stderr, "[Test] %-24s modules=%d, vram=%.1f MB\n", tag, store_gpu_module_count(s),
            (float) store_vram_bytes(s) / (1024.0f * 1024.0f));
}

// Scenario 1: STRICT policy. Load three different modules in sequence,
// each should evict the previous. At no point should more than one GPU
// module be resident.
static int scenario_strict(const char * lm_path, const char * dit_path, const char * vae_path) {
    fprintf(stderr, "[Test] scenario 1: STRICT\n");
    ModelStore * s = store_create(EVICT_STRICT);
    dump(s, "empty");

    ModelKey k_vae_enc = { MODEL_VAE_ENC, vae_path, 0, 0, "", 1.0f, "" };
    auto *   vae_enc   = store_require_vae_enc(s, k_vae_enc);
    if (!vae_enc) {
        fprintf(stderr, "[Test] FAIL: VAE-Enc load\n");
        store_free(s);
        return 1;
    }
    dump(s, "after require VAE-Enc");
    if (store_gpu_module_count(s) != 1) {
        fprintf(stderr, "[Test] FAIL: expected 1 module, got %d\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }
    store_release(s, vae_enc);
    dump(s, "after release VAE-Enc");
    if (store_gpu_module_count(s) != 0) {
        fprintf(stderr, "[Test] FAIL: STRICT should unload on release, got %d modules\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    ModelKey k_fsq_tok = { MODEL_FSQ_TOK, dit_path, 0, 0, "", 1.0f, "" };
    auto *   fsq_tok   = store_require_fsq_tok(s, k_fsq_tok);
    if (!fsq_tok) {
        fprintf(stderr, "[Test] FAIL: FSQ-Tok load\n");
        store_free(s);
        return 1;
    }
    dump(s, "after require FSQ-Tok");
    store_release(s, fsq_tok);
    dump(s, "after release FSQ-Tok");

    ModelKey k_lm = { MODEL_LM, lm_path, 8192, 1, "", 1.0f, "" };
    auto *   lm   = store_require_lm(s, k_lm);
    if (!lm) {
        fprintf(stderr, "[Test] FAIL: LM load\n");
        store_free(s);
        return 1;
    }
    dump(s, "after require LM");
    if (store_gpu_module_count(s) != 1) {
        fprintf(stderr, "[Test] FAIL: expected 1 module, got %d\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }
    store_release(s, lm);
    dump(s, "after release LM");

    store_free(s);
    fprintf(stderr, "[Test] scenario 1: PASS\n");
    return 0;
}

// Scenario 2: NEVER policy. Same three modules, should accumulate and stay.
static int scenario_never(const char * lm_path, const char * dit_path, const char * vae_path) {
    fprintf(stderr, "[Test] scenario 2: NEVER\n");
    ModelStore * s = store_create(EVICT_NEVER);

    ModelKey k_vae_enc = { MODEL_VAE_ENC, vae_path, 0, 0, "", 1.0f, "" };
    auto *   vae_enc   = store_require_vae_enc(s, k_vae_enc);
    store_release(s, vae_enc);
    dump(s, "after 1st release VAE-Enc");

    ModelKey k_fsq_tok = { MODEL_FSQ_TOK, dit_path, 0, 0, "", 1.0f, "" };
    auto *   fsq_tok   = store_require_fsq_tok(s, k_fsq_tok);
    store_release(s, fsq_tok);
    dump(s, "after 1st release FSQ-Tok");

    ModelKey k_lm = { MODEL_LM, lm_path, 8192, 1, "", 1.0f, "" };
    auto *   lm   = store_require_lm(s, k_lm);
    store_release(s, lm);
    dump(s, "after 1st release LM");

    if (store_gpu_module_count(s) != 3) {
        fprintf(stderr, "[Test] FAIL: NEVER should keep 3 modules, got %d\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    // Second require on VAE-Enc: should cache-hit, no reload.
    auto * vae_enc_2 = store_require_vae_enc(s, k_vae_enc);
    if (vae_enc_2 != vae_enc) {
        fprintf(stderr, "[Test] FAIL: cache hit expected, got different pointer\n");
        store_free(s);
        return 1;
    }
    dump(s, "after 2nd require VAE-Enc");
    store_release(s, vae_enc_2);

    store_free(s);
    fprintf(stderr, "[Test] scenario 2: PASS\n");
    return 0;
}

// Scenario 3: CPU-resident modules are shared, never counted as GPU modules.
static int scenario_cpu(const char * lm_path, const char * dit_path) {
    fprintf(stderr, "[Test] scenario 3: CPU-resident\n");
    ModelStore * s = store_create(EVICT_STRICT);

    auto * bpe1 = store_bpe(s, lm_path);
    auto * bpe2 = store_bpe(s, lm_path);
    if (bpe1 != bpe2) {
        fprintf(stderr, "[Test] FAIL: BPE not cached\n");
        store_free(s);
        return 1;
    }

    auto * silence1 = store_silence(s, dit_path);
    auto * silence2 = store_silence(s, dit_path);
    if (silence1 != silence2) {
        fprintf(stderr, "[Test] FAIL: silence not cached\n");
        store_free(s);
        return 1;
    }

    auto * meta = store_dit_meta(s, dit_path);
    if (!meta) {
        fprintf(stderr, "[Test] FAIL: DiT meta load\n");
        store_free(s);
        return 1;
    }
    fprintf(stderr, "[Test] DiT meta: hidden=%d, layers=%d, turbo=%d, null_cond=%zu\n", meta->cfg.hidden_size,
            meta->cfg.n_layers, meta->is_turbo, meta->null_cond_cpu.size());

    if (store_gpu_module_count(s) != 0) {
        fprintf(stderr, "[Test] FAIL: CPU accessors should not allocate GPU modules\n");
        store_free(s);
        return 1;
    }

    store_free(s);
    fprintf(stderr, "[Test] scenario 3: PASS\n");
    return 0;
}

// Scenario 4: LM sharing invariant. The whole point of the refactor is that
// ace-lm and ace-understand share one LM instance through the store. The
// identity of an LM key is (path, max_seq, n_kv_sets); adapter_path and
// adapter_scale are DiT-only extras and must NOT participate in the LM key.
// Regression guard: if a future change reintroduces adapter_* into the LM
// hash/eq, this test fails and the LM silently duplicates in VRAM under
// --keep-loaded.
static int scenario_lm_sharing(const char * lm_path) {
    fprintf(stderr, "[Test] scenario 4: LM sharing invariant\n");
    ModelStore * s = store_create(EVICT_NEVER);

    // Two keys that differ ONLY in adapter_* fields. These are outside the
    // LM key by design. Must return the same pointer, must not reload.
    ModelKey k_a = { MODEL_LM, lm_path, 8192, 2, "", 1.0f, "" };
    ModelKey k_b = { MODEL_LM, lm_path, 8192, 2, "garbage-adapter-path", 99.0f, "" };

    auto * lm_a = store_require_lm(s, k_a);
    if (!lm_a) {
        fprintf(stderr, "[Test] FAIL: LM load with k_a\n");
        store_free(s);
        return 1;
    }
    auto * lm_b = store_require_lm(s, k_b);
    if (lm_b != lm_a) {
        fprintf(stderr, "[Test] FAIL: LM sharing broken: adapter_* leaked into LM key\n");
        store_free(s);
        return 1;
    }
    if (store_gpu_module_count(s) != 1) {
        fprintf(stderr, "[Test] FAIL: expected 1 LM instance, got %d\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    // A third key with a different max_seq is a different LM (max_seq IS part
    // of the key because the KV cache allocation depends on it).
    ModelKey k_c  = { MODEL_LM, lm_path, 4096, 2, "", 1.0f, "" };
    auto *   lm_c = store_require_lm(s, k_c);
    if (lm_c == lm_a) {
        fprintf(stderr, "[Test] FAIL: max_seq difference must produce distinct LM\n");
        store_free(s);
        return 1;
    }
    if (store_gpu_module_count(s) != 2) {
        fprintf(stderr, "[Test] FAIL: expected 2 LM instances, got %d\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    store_release(s, lm_a);
    store_release(s, lm_b);
    store_release(s, lm_c);
    store_free(s);
    fprintf(stderr, "[Test] scenario 4: PASS\n");
    return 0;
}

// Scenario 5: kind differentiation. The VAE GGUF holds both the encoder and
// the decoder; they share the same path but are different modules. The store
// must treat (kind, path) as distinct identities even when the path collides.
static int scenario_kind_split(const char * vae_path) {
    fprintf(stderr, "[Test] scenario 5: kind differentiation\n");
    ModelStore * s = store_create(EVICT_NEVER);

    ModelKey k_enc = { MODEL_VAE_ENC, vae_path, 0, 0, "", 1.0f, "" };
    ModelKey k_dec = { MODEL_VAE_DEC, vae_path, 0, 0, "", 1.0f, "" };

    // The tests' fail-next hook is the store's, by kind (cadenza-audio
    // #1089). A kind out of range is ignored: armed, it fails no require --
    // the encoder's loads -- and counts none. Armed for the decoder, it fails
    // the decoder's next require and not the encoder's, once, counted.
    const int dec_failed = store_test_requires_failed(MODEL_VAE_DEC);
    const int enc_failed = store_test_requires_failed(MODEL_VAE_ENC);
    // Every kind disarmed first: the hook is the process's, and one an
    // earlier scenario left armed is not the out-of-range arm's doing.
    for (int k = 0; k < MODEL_KIND_COUNT; k++) {
        store_test_fail_next_require((ModelKind) k, false);
    }
    store_test_fail_next_require(MODEL_KIND_COUNT, true);
    store_test_fail_next_require((ModelKind) -1, true);
    for (int k = 0; k < MODEL_KIND_COUNT; k++) {
        if (store_test_require_armed((ModelKind) k)) {
            fprintf(stderr, "[Test] FAIL: a kind out of range armed kind %d's hook\n", k);
            store_free(s);
            return 1;
        }
    }
    // A key of another kind is refused, the hook not asked: a decoder's
    // require given the encoder's key loads nothing, and leaves the
    // decoder's armed hook for its own next require (#1316).
    const int dec_before = store_test_requires_failed(MODEL_VAE_DEC);
    store_test_fail_next_require(MODEL_VAE_DEC, true);
    const bool took_key = store_require_vae_dec(s, k_enc) != nullptr;
    const bool kept_arm = store_test_require_armed(MODEL_VAE_DEC);
    store_test_fail_next_require(MODEL_VAE_DEC, false);
    if (took_key || store_gpu_module_count(s) != 0 || !kept_arm ||
        store_test_requires_failed(MODEL_VAE_DEC) != dec_before) {
        fprintf(stderr, "[Test] FAIL: the decoder's require took the encoder's key, or spent the hook on it\n");
        store_free(s);
        return 1;
    }
    auto * enc = store_require_vae_enc(s, k_enc);
    if (!enc || store_test_requires_failed(MODEL_VAE_ENC) != enc_failed ||
        store_test_requires_failed(MODEL_KIND_COUNT) || store_test_requires_failed((ModelKind) -1)) {
        fprintf(stderr, "[Test] FAIL: the VAE encoder did not load, or a kind out of range failed a require\n");
        if (enc) {
            store_release(s, enc);
        }
        store_free(s);
        return 1;
    }
    store_test_fail_next_require(MODEL_VAE_DEC, true);
    auto * refused = store_require_vae_dec(s, k_dec);
    if (refused || store_gpu_module_count(s) != 1 || store_test_requires_failed(MODEL_VAE_DEC) != dec_failed + 1 ||
        store_test_requires_failed(MODEL_VAE_ENC) != enc_failed) {
        fprintf(stderr, "[Test] FAIL: the decoder's armed require was not the one failed, or not once\n");
        store_test_fail_next_require(MODEL_VAE_DEC, false);
        if (refused) {
            store_release(s, refused);
        }
        store_release(s, enc);
        store_free(s);
        return 1;
    }
    auto * dec = store_require_vae_dec(s, k_dec);
    if (!enc || !dec) {
        fprintf(stderr, "[Test] FAIL: VAE enc or dec load\n");
        store_release(s, enc);
        store_free(s);
        return 1;
    }
    if ((void *) enc == (void *) dec) {
        fprintf(stderr, "[Test] FAIL: VAE enc and dec collapsed into one module\n");
        store_free(s);
        return 1;
    }
    if (store_gpu_module_count(s) != 2) {
        fprintf(stderr, "[Test] FAIL: expected 2 modules (enc + dec), got %d\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    store_release(s, enc);
    store_release(s, dec);
    store_free(s);
    fprintf(stderr, "[Test] scenario 5: PASS\n");
    return 0;
}

// Scenario 6: refcount correctness. Nested require of the same key returns
// the same pointer and bumps the refcount. Under STRICT the module only
// unloads when the refcount drops to zero, not on the first release.
//
// Not tested here: STRICT require of a DIFFERENT kind while another module
// has refcount > 0 is a programming error and the store asserts. abort()
// cannot be safely caught in this binary, so the invariant lives as a
// comment in model-store.cpp (evict_all_except).
static int scenario_refcount(const char * vae_path) {
    fprintf(stderr, "[Test] scenario 6: refcount correctness\n");
    ModelStore * s = store_create(EVICT_STRICT);

    ModelKey k = { MODEL_VAE_ENC, vae_path, 0, 0, "", 1.0f, "" };

    auto * p1 = store_require_vae_enc(s, k);
    auto * p2 = store_require_vae_enc(s, k);
    if (p1 != p2) {
        fprintf(stderr, "[Test] FAIL: nested require must return same pointer\n");
        store_free(s);
        return 1;
    }
    if (store_gpu_module_count(s) != 1) {
        fprintf(stderr, "[Test] FAIL: nested require must not load twice, got %d modules\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    // First release drops rc from 2 to 1: under STRICT the module must stay
    // resident because someone still holds the second handle.
    store_release(s, p1);
    if (store_gpu_module_count(s) != 1) {
        fprintf(stderr, "[Test] FAIL: STRICT evicted module with rc>0, got %d modules\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    // Second release drops rc to 0: STRICT unloads now.
    store_release(s, p2);
    if (store_gpu_module_count(s) != 0) {
        fprintf(stderr, "[Test] FAIL: STRICT kept module after last release, got %d modules\n",
                store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    store_free(s);
    fprintf(stderr, "[Test] scenario 6: PASS\n");
    return 0;
}

// Cancels an understand call at its LM's first poll: what it encoded and
// reported is known by then, and the decode is not waited for.
static bool cancel_at_lm(void * data, AceStage stage, int, int) {
    if (stage != ACE_STAGE_LM) {
        return false;
    }
    ++*(int *) data;
    return true;
}

// Scenario 7: ace-server integration invariant.
//
// The whole shared-LM guarantee depends on ace_lm and ace_understand building
// byte-identical LM ModelKeys from user params. If a future flag is wired into
// AceLmParams but forgotten in the AceUnderstandParams mirror that ace-server
// maintains, the two contexts will build divergent keys and the store will
// quietly load the LM twice under --keep-loaded.
//
// We simulate the exact propagation block from ace-server main() and compare
// the two keys by hand. The test must fail loudly when keys drift.
static int scenario_integration(const char * lm_path, const char * dit_path, const char * vae_path) {
    fprintf(stderr, "[Test] scenario 7: ace-server integration\n");
    ModelStore * s = store_create(EVICT_NEVER);

    AceLmParams lm_p;
    ace_lm_default_params(&lm_p);
    lm_p.model_path = lm_path;
    lm_p.max_seq    = 4096;  // non-default, exercises the propagation path
    lm_p.max_batch  = 2;

    AceUnderstandParams und_p;
    ace_understand_default_params(&und_p);
    und_p.model_path = lm_path;
    und_p.dit_path   = dit_path;
    und_p.vae_path   = vae_path;
    // Replicate ace-server main() propagation. Every LM-key field must land here.
    und_p.max_seq    = lm_p.max_seq;
    und_p.max_batch  = lm_p.max_batch;

    AceLm * lm = ace_lm_load(s, &lm_p);
    if (!lm) {
        fprintf(stderr, "[Test] FAIL: ace_lm_load\n");
        store_free(s);
        return 1;
    }
    AceUnderstand * und = ace_understand_load(s, &und_p);
    if (!und) {
        fprintf(stderr, "[Test] FAIL: ace_understand_load\n");
        ace_lm_free(lm);
        store_free(s);
        return 1;
    }

    const ModelKey * k_lm  = ace_lm_lm_key(lm);
    const ModelKey * k_und = ace_understand_lm_key(und);
    if (!k_lm || !k_und) {
        fprintf(stderr, "[Test] FAIL: lm_key accessor returned NULL\n");
        ace_understand_free(und);
        ace_lm_free(lm);
        store_free(s);
        return 1;
    }

    bool same = k_lm->kind == k_und->kind && k_lm->path == k_und->path && k_lm->max_seq == k_und->max_seq &&
                k_lm->n_kv_sets == k_und->n_kv_sets;
    if (!same) {
        fprintf(stderr, "[Test] FAIL: LM ModelKey divergence between pipelines\n");
        fprintf(stderr, "  ace-lm:         kind=%d max_seq=%d n_kv_sets=%d\n", (int) k_lm->kind, k_lm->max_seq,
                k_lm->n_kv_sets);
        fprintf(stderr, "  ace-understand: kind=%d max_seq=%d n_kv_sets=%d\n", (int) k_und->kind, k_und->max_seq,
                k_und->n_kv_sets);
        ace_understand_free(und);
        ace_lm_free(lm);
        store_free(s);
        return 1;
    }

    // The codes a call holds whole (cadenza-audio #648): the context less the
    // prompt's framing, its end token and the decode's reserve -- the
    // engine's when none is asked (1024, or 256 for the metadata alone).
    BPETokenizer * bpe = store_bpe(s, lm_path, k_und->file_id);
    const int framing = bpe ? (int) build_understand_prompt(*bpe, nullptr, 0).size() : -1;
    const int full    = ace_understand_code_capacity(und, false, 0);
    const int meta    = ace_understand_code_capacity(und, true, 0);
    const int asked   = ace_understand_code_capacity(und, false, 500);
    if (framing <= 0 || full != 4096 - framing - 1 - 1024 || meta != 4096 - framing - 1 - 256 ||
        asked != 4096 - framing - 1 - 500 || ace_understand_code_capacity(nullptr, false, 0) != -1) {
        fprintf(stderr, "[Test] FAIL: code capacity full=%d meta=%d asked=%d (framing %d)\n", full, meta, asked,
                framing);
        ace_understand_free(und);
        ace_lm_free(lm);
        store_free(s);
        return 1;
    }

    // window_only (cadenza-audio #1149): 30 s of audio, a reserve leaving the
    // context 50 codes (10 s). Windowed, only those 10 s -- the middle -- are
    // encoded: 250 latent frames, codes 50..100 of 150. Whole, all 750 frames
    // and every code, the report the same but for codes_start's base. Each
    // call is cancelled at its LM's first poll.
    {
        const int          n = 30 * ACE_SAMPLE_RATE;
        std::vector<float> audio((size_t) n * 2);
        // A chirp, 110 Hz rising to 880 Hz: no stretch repeats, so a window
        // cut from the wrong place encodes different audio. (A steady tone
        // repeats each code -- 9600 samples -- and would hide it.)
        for (int i = 0; i < n; i++) {
            const double t = (double) i / ACE_SAMPLE_RATE, f0 = 110.0, k = (880.0 - 110.0) / 30.0;
            audio[(size_t) i * 2] = audio[(size_t) i * 2 + 1] =
                0.3f * (float) sin(2.0 * 3.14159265358979 * (f0 * t + 0.5 * k * t * t));
        }
        AceRequest req;
        request_init(&req);
        req.lm_seed       = 1;
        const int reserve = 4096 - framing - 1 - 50;
        auto      call    = [&](bool window, AceUnderstandCall & c, std::vector<float> & lat, int & T,
                                const std::vector<float> * latents_in = nullptr) {
            ace_understand_default_call(&c);
            c.metadata_only  = 1;
            c.decode_reserve = reserve;
            c.window_only    = window;
            int        polls = 0;
            AceRequest out;
            const int  rc = latents_in ? ace_understand_generate(und, nullptr, 0, latents_in->data(),
                                                                 (int) (latents_in->size() / 64), &req, &out, &lat, &T,
                                                                 AceProgress{ cancel_at_lm, &polls }, &c) :
                                         ace_understand_generate(und, audio.data(), n, nullptr, 0, &req, &out, &lat, &T,
                                                                 AceProgress{ cancel_at_lm, &polls }, &c);
            return rc != 0 && polls == 1;
        };
        AceUnderstandCall  windowed, whole;
        std::vector<float> w_lat, h_lat;
        int                w_T = 0, h_T = 0;
        bool               failed = false;
        if (!call(true, windowed, w_lat, w_T) || !call(false, whole, h_lat, h_T)) {
            fprintf(stderr, "[Test] FAIL: an understand call was not cancelled at its LM's first poll\n");
            failed = true;
        } else if (w_T != 250 || (int) w_lat.size() != 250 * 64 || windowed.codes_total != whole.codes_total ||
                   whole.codes_total != 150 || windowed.codes_start != 50 || windowed.codes_used != 50) {
            fprintf(stderr,
                    "[Test] FAIL: windowed: %d frames, codes %d..+%d of %d; want 250 frames, codes 50..+50 of the "
                    "whole's %d\n",
                    w_T, windowed.codes_start, windowed.codes_used, windowed.codes_total, whole.codes_total);
            failed = true;
        } else if ((h_T + 4) / 5 != 150 || whole.codes_start != 50 || whole.codes_used != 50) {
            fprintf(stderr,
                    "[Test] FAIL: whole: %d frames, codes %d..+%d of %d; want 150 codes' frames, codes 50..+50\n", h_T,
                    whole.codes_start, whole.codes_used, whole.codes_total);
            failed = true;
        } else {
            // Where the window is: its latents are the whole's frames
            // 250..500, near enough -- the margin gives its edges their
            // neighbours, a tile seam may fall elsewhere -- and far from the
            // first 250 frames, which a window cut from the start would be.
            auto cosine = [&](int offset) {
                double dot = 0, a = 0, b = 0;
                for (size_t j = 0; j < w_lat.size(); j++) {
                    const double x = w_lat[j], y = h_lat[(size_t) offset * 64 + j];
                    dot += x * y;
                    a += x * x;
                    b += y * y;
                }
                return dot / (sqrt(a * b) + 1e-30);
            };
            const double here = cosine(250), first = cosine(0);
            if (here < 0.98 || first > here - 0.05) {
                fprintf(stderr,
                        "[Test] FAIL: the window's latents match the whole's frames 250..500 at %.4f and 0..250 "
                        "at %.4f; want the middle, near 1\n",
                        here, first);
                failed = true;
            }
        }
        // A windowed call's JSON says which window it holds; a whole call's
        // says none -- the server's and the CLI's words (#1179).
        if (!failed) {
            // Compared without the writer's whitespace.
            auto squeezed = [](std::string s) {
                s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char ch) { return isspace(ch); }), s.end());
                return s;
            };
            const std::string w_json = squeezed(request_to_json(&req, true, ace_understand_window_json(windowed)));
            const std::string h_json = squeezed(request_to_json(&req, true, ace_understand_window_json(whole)));
            if (w_json.find("\"understand_window\":{\"codes_start\":50,\"codes_used\":50,\"codes_total\":150}") ==
                    std::string::npos ||
                h_json.find("understand_window") != std::string::npos) {
                fprintf(stderr, "[Test] FAIL: the window's JSON: windowed %s, whole %s\n", w_json.c_str(),
                        h_json.c_str());
                failed = true;
            }
        }
        // Latents in, windowed: cut exactly, the same report -- and from the
        // middle, not only said so (#1179): the codes its prompt read are
        // the whole's middle codes, the ones a whole run given the same
        // latents clips to. A cut from the start reads the chirp's first
        // 10 s, which tokenize to other codes.
        AceUnderstandCall  from_latents, whole_latents;
        std::vector<float> l_lat, wl_lat;
        int                l_T = 0, wl_T = 0;
        ace_test_record_understand_codes(true);
        if (!failed && (!call(true, from_latents, l_lat, l_T, &h_lat) || from_latents.codes_total != (h_T + 4) / 5 ||
                        from_latents.codes_start != 50 || from_latents.codes_used != 50 || l_T != 0)) {
            fprintf(stderr,
                    "[Test] FAIL: latents in, windowed: codes %d..+%d of %d, %d frames handed back; want "
                    "codes 50..+50 of %d, none\n",
                    from_latents.codes_start, from_latents.codes_used, from_latents.codes_total, l_T, (h_T + 4) / 5);
            failed = true;
        }
        const std::vector<int> cut = ace_test_last_understand_codes();
        if (!failed && !call(false, whole_latents, wl_lat, wl_T, &h_lat)) {
            fprintf(stderr, "[Test] FAIL: latents in, whole: not cancelled at its LM's first poll\n");
            failed = true;
        }
        const std::vector<int> middle = ace_test_last_understand_codes();
        ace_test_record_understand_codes(false);
        if (!failed) {
            int agree = 0;
            for (size_t j = 0; j < cut.size() && j < middle.size(); j++) {
                agree += cut[j] == middle[j];
            }
            if (cut.size() != 50 || middle.size() != 50 || agree < 45) {
                fprintf(stderr,
                        "[Test] FAIL: latents in, the window read %zu codes and the whole's middle %zu, %d the "
                        "same; want 50 each, 45 the same at least\n",
                        cut.size(), middle.size(), agree);
                failed = true;
            }
        }
        if (failed) {
            ace_understand_free(und);
            ace_lm_free(lm);
            store_free(s);
            return 1;
        }
    }

    ace_understand_free(und);
    ace_lm_free(lm);
    store_free(s);
    fprintf(stderr, "[Test] scenario 7: PASS\n");
    return 0;
}

// Scenario 8: store_release_unheld (cadenza-audio #750). Under NEVER an idle
// module stays for reuse; release_unheld frees it -- but not one a caller
// still has required, nor one a live context holds (store_hold_key).
static int scenario_release_unheld(const char * vae_path) {
    fprintf(stderr, "[Test] scenario 8: release unheld\n");
    ModelStore * s = store_create(EVICT_NEVER);

    ModelKey k_enc = { MODEL_VAE_ENC, vae_path, 0, 0, "", 1.0f, "" };
    ModelKey k_dec = { MODEL_VAE_DEC, vae_path, 0, 0, "", 1.0f, "" };
    k_enc.file_id = store_key_identity(k_enc);  // stamped, as a pipeline's are
    k_dec.file_id = store_key_identity(k_dec);

    auto * enc = store_require_vae_enc(s, k_enc);
    auto * dec = store_require_vae_dec(s, k_dec);
    if (!enc || !dec) {
        fprintf(stderr, "[Test] FAIL: VAE enc or dec load\n");
        store_free(s);
        return 1;
    }
    store_hold_key(s, k_dec);  // a live context's

    // The encoder is still required: nothing goes.
    store_release_unheld(s);
    if (store_gpu_module_count(s) != 2) {
        fprintf(stderr, "[Test] FAIL: release_unheld freed a required module, %d left\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    // Both released: the held decoder stays, the idle encoder goes.
    store_release(s, enc);
    store_release(s, dec);
    if (store_gpu_module_count(s) != 2) {
        fprintf(stderr, "[Test] FAIL: NEVER unloaded on release, %d left\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }
    store_release_unheld(s);
    dump(s, "after release_unheld");
    if (store_gpu_module_count(s) != 1) {
        fprintf(stderr, "[Test] FAIL: expected the held decoder alone, got %d modules\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }
    if (store_require_vae_dec(s, k_dec) != dec) {
        fprintf(stderr, "[Test] FAIL: the held decoder was not the one kept\n");
        store_free(s);
        return 1;
    }
    store_release(s, dec);

    // Its context gone, the decoder is unheld: freed too.
    store_drop_key(s, k_dec);
    store_release_unheld(s);
    if (store_gpu_module_count(s) != 0 || store_vram_bytes(s) != 0) {
        fprintf(stderr, "[Test] FAIL: expected an empty store, got %d modules\n", store_gpu_module_count(s));
        store_free(s);
        return 1;
    }

    store_free(s);
    fprintf(stderr, "[Test] scenario 8: PASS\n");
    return 0;
}

// Scenario 9: store_vram_bytes_except (cadenza-audio #764). The resident sum
// without a run's own keys is the rest's: none of them, one of them, all of
// them left out, and a key not resident (or null) changes nothing.
static int scenario_vram_except(const char * vae_path) {
    fprintf(stderr, "[Test] scenario 9: vram except\n");
    ModelStore * s = store_create(EVICT_NEVER);

    ModelKey k_enc = { MODEL_VAE_ENC, vae_path, 0, 0, "", 1.0f, "" };
    ModelKey k_dec = { MODEL_VAE_DEC, vae_path, 0, 0, "", 1.0f, "" };
    ModelKey k_tok = { MODEL_FSQ_TOK, vae_path, 0, 0, "", 1.0f, "" };  // never loaded
    k_enc.file_id = store_key_identity(k_enc);
    k_dec.file_id = store_key_identity(k_dec);

    auto * enc = store_require_vae_enc(s, k_enc);
    auto * dec = store_require_vae_dec(s, k_dec);
    if (!enc || !dec) {
        fprintf(stderr, "[Test] FAIL: VAE enc or dec load\n");
        store_free(s);
        return 1;
    }
    const size_t total = store_vram_bytes(s);
    const size_t enc_only = store_vram_bytes_except(s, { &k_dec });
    const size_t dec_only = store_vram_bytes_except(s, { &k_enc });
    int          rc = 0;
    if (store_vram_bytes_except(s, {}) != total || store_vram_bytes_except(s, { &k_tok, nullptr }) != total) {
        fprintf(stderr, "[Test] FAIL: leaving out nothing resident changed the sum\n");
        rc = 1;
    }
    if (enc_only == 0 || dec_only == 0 || enc_only + dec_only != total) {
        fprintf(stderr, "[Test] FAIL: enc %zu + dec %zu is not the total %zu\n", enc_only, dec_only, total);
        rc = 1;
    }
    if (store_vram_bytes_except(s, { &k_enc, &k_dec, &k_tok }) != 0) {
        fprintf(stderr, "[Test] FAIL: leaving out every resident key left bytes\n");
        rc = 1;
    }
    store_release(s, enc);
    store_release(s, dec);
    store_free(s);
    if (rc == 0) {
        fprintf(stderr, "[Test] scenario 9: PASS\n");
    }
    return rc;
}

static void usage(const char * prog) {
    fprintf(stderr, "acestep.cpp %s\n\n", ACE_VERSION);
    fprintf(stderr,
            "Usage: %s --models <dir> [--scenarios all|store|encodes] | --scenarios splice|tasks|timbre\n"
            "\n"
            "Required:\n"
            "  --models <dir>          Directory of GGUF model files\n"
            "Optional:\n"
            "  --scenarios <which>     store: the store's policies (1-10); encodes: a\n"
            "                          failed run's hand-out (11); splice: the\n"
            "                          splice rule alone (12), no --models; tasks:\n"
            "                          the task table's query alone (13), no --models;\n"
            "                          timbre: the reference's crop alone (14), no\n"
            "                          --models;\n"
            "                          all (default)\n",
            prog);
}

// Scenario 10: the CPU thread count a load ran with (cadenza-audio #889). A
// load shared from a live pair runs with that pair's count, not the one
// configured since; a pair made once none is alive runs with the new one.
// The counts fit any host: a configured count is capped at its logical CPUs.
// On a one-CPU host both are 1, so a shared pair's count and the configured
// one can't be told apart there: the scenario says so, and checks the rest.
static int scenario_loaded_threads(const char * vae_path) {
    fprintf(stderr, "[Test] scenario 10: loaded CPU threads\n");
    ModelKey           k_enc  = { MODEL_VAE_ENC, vae_path, 0, 0, "", 1.0f, "" };
    ModelKey           k_dec  = { MODEL_VAE_DEC, vae_path, 0, 0, "", 1.0f, "" };
    const int a     = 1;
    const int b     = ace_logical_cpus() > 1 ? 2 : 1;
    int       rc    = 0;
    unsigned long long before = 0, after = 0;
    if (a == b) {
        fprintf(stderr, "[Test] scenario 10: one logical CPU: a shared pair's count and a new one's are both %d, "
                        "so sharing is not told from the configured count here\n", a);
    }

    store_last_load_cpu_threads(&before);
    ace_backend_set_threads(a);
    ModelStore * s   = store_create(EVICT_NEVER);
    auto *       enc = store_require_vae_enc(s, k_enc);
    int          got = store_last_load_cpu_threads(&after);
    if (!enc || got != a || after != before + 1) {
        // Loaded, and counted, but at another count: likely a pair an
        // earlier scenario left alive, shared at its own count.
        const bool shared = enc && after == before + 1;
        fprintf(stderr, "[Test] FAIL: a pair made at %d threads reads %d after %llu loads%s\n", a, got,
                after - before, shared ? " (a pair an earlier scenario left alive, shared?)" : "");
        rc = 1;
    }
    // This translation unit reads the same backend state model-store.cpp's
    // loads wrote -- the thread record and load count, the live pairs and
    // the one new loads share. Defined once, in backend.cpp (#973), the two
    // views are one by construction; a disagreement now would mean the
    // record was reset or left stale between the store's read and this one
    // (cadenza-audio #900, #1033).
    unsigned long long here    = 0;
    const int          threads = ace_backend_cpu_threads_loaded(&here);
    if (threads != got || here != after) {
        fprintf(stderr,
                "[Test] FAIL: the backend state reads %d threads after %llu loads, model-store's %d after "
                "%llu: reset or stale between the two reads?\n",
                threads, here, got, after);
        rc = 1;
    }
    // Only while the encoder holds a pair: a failed load leaves none, and
    // says so above.
    if (enc) {
        const AceBackendSharing sharing = ace_backend_sharing();
        if (sharing.live == 0 || sharing.current < 0) {
            fprintf(stderr,
                    "[Test] FAIL: %zu live pairs and current %d while the encoder holds one: "
                    "its pair released or taken out of sharing early?\n",
                    sharing.live, sharing.current);
            rc = 1;
        }
    }
    // The encoder holds the pair, so the decoder shares it.
    ace_backend_set_threads(b);
    auto * dec = store_require_vae_dec(s, k_dec);
    got        = store_last_load_cpu_threads(&after);
    if (!dec || got != a || after != before + 2) {
        fprintf(stderr, "[Test] FAIL: a load sharing the %d-thread pair reads %d after %llu loads\n", a, got,
                after - before);
        rc = 1;
    }
    store_release(s, enc);
    store_release(s, dec);
    store_free(s);
    // Freed, the pair's count stays, and no load has happened since.
    got = store_last_load_cpu_threads(&before);
    if (got != a || before != after) {
        fprintf(stderr, "[Test] FAIL: freeing moved the reading to %d threads, %llu loads\n", got, before);
        rc = 1;
    }

    s   = store_create(EVICT_NEVER);
    dec = store_require_vae_dec(s, k_dec);
    got = store_last_load_cpu_threads(&after);
    if (!dec || got != b || after != before + 1) {
        fprintf(stderr, "[Test] FAIL: a pair made at %d threads reads %d\n", b, got);
        rc = 1;
    }
    store_release(s, dec);
    store_free(s);
    ace_backend_set_threads(0);
    if (rc == 0) {
        fprintf(stderr, "[Test] scenario 10: PASS\n");
    }
    return rc;
}

// Scenario 11 (cadenza-audio #1042): what a failed run hands out through its
// sink, for a failure by NULL -- a run cancelled at the DiT's first poll --
// not only by a throw (GPUFailureTests' refusal). A cover keeps its source's
// clean encode, at the source's length, and no reference it was not given; a
// text2music with a reference keeps the reference's only; a repaint, which
// splices its source back in after the decode, keeps no source encode; and a
// cover-nofsq keeps the same clean encode as the cover, whose FSQ roundtrip
// moved the clean latents aside rather than copying them first. And
// (cadenza-audio #1056) a lego region, which splices its source as a repaint
// does, keeps none; a whole-song lego keeps its clean encode; and a cover
// whose FSQ roundtrip fails -- by a test hook, no input reaching it -- fails
// before its DiT and still keeps its clean encode. And (cadenza-audio #1057)
// an extract and a complete keep their clean encode, as a cover does, and
// every task that needs a source refuses a run given none.
// What each task's own function builds, for a request of no track and no
// audio codes -- the DiT instruction, and the cover's FSQ roundtrip -- by
// the task's name, apart from the table: what scenario 11 holds every row's
// run to, so a row pointed at another task's function fails (cadenza-audio
// #1091). An instruction left empty: a task this does not know.
static AceTestTaskRecord task_builds(const std::string & task) {
    if (task == TASK_TEXT2MUSIC) {
        return { DIT_INSTR_TEXT2MUSIC, false };
    }
    if (task == TASK_COVER) {
        return { DIT_INSTR_COVER, true };
    }
    if (task == TASK_COVER_NOFSQ) {
        return { DIT_INSTR_COVER, false };
    }
    if (task == TASK_REPAINT) {
        return { DIT_INSTR_REPAINT, false };
    }
    if (task == TASK_LEGO) {
        return { dit_instr_lego(""), false };
    }
    if (task == TASK_EXTRACT) {
        return { dit_instr_extract(""), false };
    }
    if (task == TASK_COMPLETE) {
        return { dit_instr_complete(""), false };
    }
    return { "", false };
}

// Cancels at the DiT's first poll, counting the polls it cancelled: a run
// that failed before its DiT (an encode, a require) reached none.
static bool cancel_at_dit(void * data, AceStage stage, int, int) {
    if (stage != ACE_STAGE_DIT) {
        return false;
    }
    ++*(int *) data;
    return true;
}

// Cancels the VAE decode at its first poll, and nothing before it.
static bool cancel_at_decode(void *, AceStage stage, int, int) {
    return stage == ACE_STAGE_VAE_DECODE;
}

// Scenario 14: the part of a timbre reference the encode reads (cadenza-audio
// #1147): upstream's three segments, one from each third, centred here, a
// shorter reference repeated first as upstream repeats it (#1172), and one
// exactly as long as the three read whole. Frame i holds i in each of
// its floats, so the frames kept are read off the output. No model needed:
// `--scenarios timbre` runs it alone, with no --models.
static int scenario_timbre_crop() {
    fprintf(stderr, "[Test] scenario 14: the timbre reference's crop\n");
    int  rc   = 0;
    auto want = [&](const char * what, int n, int width, int seg, std::vector<int> starts) {
        std::vector<float> in((size_t) n * width);
        for (int i = 0; i < n; i++) {
            std::fill(in.begin() + (size_t) i * width, in.begin() + (size_t) (i + 1) * width, (float) i);
        }
        std::vector<float> out     = { -1.0f };
        const bool         cropped = timbre_crop(in.data(), n, width, seg, out);
        if (cropped != !starts.empty()) {
            fprintf(stderr, "[Test] FAIL: %s %s cropped\n", what, cropped ? "was" : "was not");
            rc = 1;
            return;
        }
        if (!cropped) {
            if (out.size() != 1 || out[0] != -1.0f) {
                fprintf(stderr, "[Test] FAIL: %s, read whole, wrote its output\n", what);
                rc = 1;
            }
            return;
        }
        if (out.size() != (size_t) 3 * seg * width) {
            fprintf(stderr, "[Test] FAIL: %s cropped to %zu floats, want %d\n", what, out.size(), 3 * seg * width);
            rc = 1;
            return;
        }
        for (int k = 0; k < 3; k++) {
            for (int f = 0; f < seg; f++) {
                for (int c = 0; c < width; c++) {
                    const float got = out[((size_t) k * seg + f) * width + c];
                    // A repeated reference's frame i is the reference's i % n.
                    if (got != (float) ((starts[k] + f) % n)) {
                        fprintf(stderr, "[Test] FAIL: %s segment %d frame %d is frame %.0f, want %d\n", what, k, f, got,
                                (starts[k] + f) % n);
                        rc = 1;
                        return;
                    }
                }
            }
        }
    };
    want("a reference of three segments exactly", 12, 2, 4, {});
    // Shorter, repeated as upstream does (#1172): 5 frames three times over,
    // 15, thirds of 5, each segment at its third's start -- frames 0..3 of
    // the reference each time.
    want("a shorter reference", 5, 2, 4, { 0, 5, 10 });
    // 7 frames twice over, 14: thirds of 4, 4 and 6, the last centred in its
    // 6 -- frames 9..12 of the repeat, the reference's 2..5.
    want("a reference half as long", 7, 2, 4, { 0, 4, 9 });
    // One frame, repeated to 12: every frame is the reference's only one.
    want("a reference of one frame", 1, 2, 4, { 0, 4, 8 });
    want("an empty one", 0, 2, 4, {});
    // The length rule, not the null guard: a buffer given, of no frames.
    {
        std::vector<float> one(8, 1.0f), out = { -1.0f };
        if (timbre_crop(one.data(), 0, 2, 4, out) || out.size() != 1) {
            fprintf(stderr, "[Test] FAIL: a reference of no frames was cropped\n");
            rc = 1;
        }
    }
    // One frame over: thirds of 4, 4 and 5 frames, each segment at its start
    // but the last, half a frame in (rounded down).
    want("a reference one frame over", 13, 2, 4, { 0, 4, 8 });
    // Thirds of 12: each segment centred, 4 frames in.
    want("a reference of three times three segments", 36, 2, 4, { 4, 16, 28 });
    // Thirds of 12, 12 and 14: the last centred in its 14.
    want("a reference whose last third is longer", 38, 2, 4, { 4, 16, 29 });
    want("latents, 64 floats a frame", 30, 64, 2, { 4, 14, 24 });
    // Short latents through the repeat (cadenza-audio #1180): 3 frames twice
    // over, 6, thirds of 2, each segment at its third's start.
    want("short latents, 64 floats a frame", 3, 64, 2, { 0, 2, 4 });
    // The tools' cut of a reference's samples (cadenza-audio #1173): one
    // longer than the read cut to the encode's own crop, which the encode
    // then reads whole; one no longer held as it is, the encode's repeat its
    // own.
    for (const int n : { ACE_TIMBRE_READ_SAMPLES + 12345, ACE_TIMBRE_SEGMENT_SAMPLES / 2, ACE_TIMBRE_READ_SAMPLES }) {
        float * in = (float *) malloc((size_t) n * ACE_AUDIO_CHANNELS * sizeof(float));
        for (int i = 0; i < n * ACE_AUDIO_CHANNELS; i++) {
            in[i] = (float) (i % 9973);
        }
        const bool         cuts = n > ACE_TIMBRE_READ_SAMPLES;
        std::vector<float> want_crop;
        timbre_crop(in, n, ACE_AUDIO_CHANNELS, ACE_TIMBRE_SEGMENT_SAMPLES, want_crop);
        const float *      was = in;  // a cut may reuse its address
        int                len = n;
        float *            out = timbre_crop_samples(in, len);
        std::vector<float> again;
        if (!out || len != (cuts ? ACE_TIMBRE_READ_SAMPLES : n) || (!cuts && out != was) ||
            (cuts && (!std::equal(want_crop.begin(), want_crop.end(), out) ||
                      timbre_crop(out, len, ACE_AUDIO_CHANNELS, ACE_TIMBRE_SEGMENT_SAMPLES, again)))) {
            fprintf(stderr, "[Test] FAIL: a reference of %d samples held as %d, not as the encode reads it\n", n, len);
            rc = 1;
        }
        free(out);
    }
    // Upstream's 10 s: 480000 samples, 250 latent frames.
    if (ACE_TIMBRE_SEGMENT_SAMPLES != 480000 || ACE_TIMBRE_SEGMENT_FRAMES != 250) {
        fprintf(stderr, "[Test] FAIL: the segment is %d samples, %d frames, want 480000, 250\n",
                ACE_TIMBRE_SEGMENT_SAMPLES, ACE_TIMBRE_SEGMENT_FRAMES);
        rc = 1;
    }
    return rc;
}

// Scenario 12: what the one predicate the hand-out and the decode share,
// splices_source_after_decode, says of a task's flags (cadenza-audio #1056),
// and the region frames it gives those it holds for (#1130)
// -- the rule scenario 11's repaint can't tell from the padding it also
// leaves. The flags a task sets are scenario 11's lego runs'. No model
// needed: `--scenarios splice` runs it alone, with no --models.
static int scenario_splice_rule() {
    fprintf(stderr, "[Test] scenario 12: the tasks that splice their source after the decode\n");
    int  rc   = 0;
    auto want = [&](const char * what, bool repaint, bool lego_region, bool splices) {
        SynthState st{};
        st.is_repaint     = repaint;
        st.is_lego_region = lego_region;
        if (splices_source_after_decode(st) != splices) {
            fprintf(stderr, "[Test] FAIL: %s %s its source after the decode\n", what,
                    splices ? "does not splice" : "splices");
            rc = 1;
        }
    };
    want("a repaint", true, false, true);
    want("a lego region", false, true, true);
    want("a cover, or any other task", false, false, false);
    // The frames of the region those splice, by the same rule: a repaint's
    // and a lego region's, clamped to the run's T, and none for any other task
    // -- a lego region once got none, and gave back its source (#1130).
    auto frames = [&](const char * what, bool repaint, bool lego_region, float rs, float re, int T, int t0, int t1) {
        SynthState st{};
        st.is_repaint     = repaint;
        st.is_lego_region = lego_region;
        st.rs             = rs;
        st.re             = re;
        st.T              = T;
        st.repaint_t0     = -7;
        st.repaint_t1     = -7;
        resolve_region_frames(st);
        if (st.repaint_t0 != t0 || st.repaint_t1 != t1) {
            fprintf(stderr, "[Test] FAIL: %s %.2fs..%.2fs of %d frames is frames [%d, %d), want [%d, %d)\n", what, rs,
                    re, T, st.repaint_t0, st.repaint_t1, t0, t1);
            rc = 1;
        }
    };
    frames("a repaint", true, false, 10.0f, 20.0f, 750, 250, 500);
    frames("a lego region", false, true, 10.0f, 20.0f, 750, 250, 500);
    frames("a lego region past the end", false, true, 20.0f, 40.0f, 750, 500, 750);
    frames("a lego region before the start", false, true, -1.0f, 2.0f, 750, 0, 50);
    frames("a lego region wholly past the end", false, true, 40.0f, 50.0f, 750, 750, 750);
    frames("a repaint wholly before the start", true, false, -2.0f, -1.0f, 750, 0, 0);
    frames("an inverted repaint", true, false, 20.0f, 10.0f, 750, 500, 500);
    frames("a cover", false, false, 10.0f, 20.0f, 750, 0, 0);
    // A request of `task` with these bounds, asked whether its run splices
    // its source (ace_synth_request_splices_source, #1156).
    auto splices = [](const char * task, float rs, float re) {
        AceRequest r;
        request_init(&r);
        r.task_type        = task;
        r.repainting_start = rs;
        r.repainting_end   = re;
        return ace_synth_request_splices_source(&r);
    };
    // A lego reads its bounds as a repaint does: the -1 end (any negative)
    // is the source's end, so a start with it asks a region to there -- or,
    // before the source, an outpaint -- where it once ran the whole song.
    // The defaults, 0 and -1, ask the whole song: no region (#1134).
    {
        struct Case {
            float rs, re;
            bool  want;
        };

        // A start within the frame slack of 0 is 0: float noise about it asks
        // the whole song, not an outpaint of no frame before the source; a
        // start inside the first frame (0.02 s) is the whole song in frames.
        for (const Case & c : {
                 Case{ 10.0f,    20.0f, true  },
                 Case{ 10.0f,    -1.0f, true  },
                 Case{ -5.0f,    -1.0f, true  },
                 Case{ 0.0f,     -1.0f, false },
                 Case{ 20.0f,    10.0f, false },
                 Case{ 0.0f,     0.0f,  false },
                 Case{ -0.0001f, -1.0f, false },
                 Case{ 0.0001f,  -1.0f, false },
                 Case{ -0.001f,  -1.0f, true  },
                 Case{ 0.02f,    -1.0f, false },
                 Case{ 0.05f,    -1.0f, true  },
                 // a float's edge: 0.0396 s, as the float holds it, floors
                 // to frame 0 -- the webui's copy reads it so (#1334)
                 Case{ 0.0396f,  -1.0f, false }
        }) {
            if (lego_asks_region(c.rs, c.re) != c.want) {
                fprintf(stderr, "[Test] FAIL: a lego from %.4fs to %.1fs asks %s region, want %s\n", c.rs, c.re,
                        c.want ? "no" : "a", c.want ? "one" : "none");
                rc = 1;
            }
            // What a tool reads to tell a spliced take (cadenza-audio #1156):
            // a lego by its region, a repaint always, any other task never.
            for (const char * task :
                 { "lego", "repaint", "cover", "cover-nofsq", "text2music", "extract", "complete" }) {
                const bool lego   = !strcmp(task, "lego");
                const bool spliced = lego ? c.want : !strcmp(task, "repaint");
                const bool splice = splices(task, c.rs, c.re);
                if (splice != spliced) {
                    fprintf(stderr, "[Test] FAIL: a %s from %.4fs to %.1fs splices its source %d, want %d\n", task,
                            c.rs, c.re, splice, spliced);
                    rc = 1;
                }
            }
        }
        // Nor a task the engine does not know, nor a bound that is no finite
        // number -- the batch rule refuses either run.
        const float inf = std::numeric_limits<float>::infinity();
        for (const auto & [task, rs, re] : {
                 std::tuple{ "remix",   10.0f,         20.0f         },
                 std::tuple{ "",        10.0f,         20.0f         },
                 std::tuple{ "repaint", std::nanf(""), 20.0f         },
                 std::tuple{ "repaint", 10.0f,         inf           },
                 std::tuple{ "lego",    10.0f,         std::nanf("") },
                 std::tuple{ "lego",    -inf,          -1.0f         }
        }) {
            if (splices(task, rs, re)) {
                fprintf(stderr, "[Test] FAIL: a '%s' from %g s to %g s splices its source\n", task, rs, re);
                rc = 1;
            }
        }
        if (ace_synth_request_splices_source(nullptr)) {
            fprintf(stderr, "[Test] FAIL: a NULL request splices its source\n");
            rc = 1;
        }
        // The splice word /props gives each task (cadenza-audio #1334) is what
        // its runs do: never for any bounds, always for every one, or as the
        // bounds ask a region -- walked over the table, so a task added to it
        // is held too; and none for a task it does not hold.
        for (int i = 0; i < ace_synth_task_count(); i++) {
            const char * task = ace_synth_task_name(i);
            const char * word = ace_synth_task_splice(task);
            // one of the three words the webui reads: a fourth fails here,
            // so the client and this test change with it
            if (!word || (strcmp(word, "never") && strcmp(word, "always") && strcmp(word, "asked_region"))) {
                fprintf(stderr, "[Test] FAIL: '%s' says it splices '%s', a word the webui doesn't read\n", task,
                        word ? word : "(none)");
                rc = 1;
                continue;
            }
            for (const auto & [rs, re] : {
                     std::pair{ 10.0f, 20.0f },
                     std::pair{ 0.0f,  -1.0f },
                     std::pair{ 0.02f, -1.0f },
                     std::pair{ -5.0f, -1.0f }
            }) {
                const bool said = !word                         ? false :
                                  !strcmp(word, "always")       ? true :
                                  !strcmp(word, "asked_region") ? lego_asks_region(rs, re) :
                                                                  false;
                if (!word || splices(task, rs, re) != said) {
                    fprintf(stderr, "[Test] FAIL: '%s' says it splices '%s', but from %g s to %g s it splices %d\n",
                            task, word ? word : "(none)", rs, re, splices(task, rs, re));
                    rc = 1;
                }
            }
        }
        if (ace_synth_task_splice("remix") || ace_synth_task_splice(nullptr)) {
            fprintf(stderr, "[Test] FAIL: a task the table does not hold has a splice word\n");
            rc = 1;
        }
        // The empty name the app sends, parsed as a run parses it: the
        // parser keeps its text2music default, which never splices -- the
        // "" above is a request no parse produces (cadenza-audio #1190).
        {
            AceRequest r;
            if (!request_parse_json(&r, R"({"task_type":"","repainting_start":10,"repainting_end":20})")) {
                fprintf(stderr, "[Test] FAIL: an empty task's request does not parse\n");
                rc = 1;
            } else if (r.task_type != "text2music" || ace_synth_request_splices_source(&r)) {
                fprintf(stderr, "[Test] FAIL: an empty task parses as '%s' and splices %d\n", r.task_type.c_str(),
                        ace_synth_request_splices_source(&r));
                rc = 1;
            }
        }
    }
    // A region on frame starts gets those frames -- every start to 1440 s
    // its own frame, none a frame early, as 2991 once were (#1129).
    for (int k = 0; k <= 36000; k++) {
        const float sec = (float) k / ACE_LATENT_FPS;
        if (sec_latent_frame(sec) != k) {
            fprintf(stderr, "[Test] FAIL: %.4fs, frame %d's start, is frame %d\n", sec, k, sec_latent_frame(sec));
            rc = 1;
            break;
        }
    }
    frames("a repaint from 2.12s", true, false, 2.12f, 2.6f, 750, 53, 65);
    // A region's end rounds up to the frame it reaches into: a sub-frame
    // region is a frame, a region into a pad rounded up holds that pad's
    // frame, and an audio outpaint's sub-frame pad its one frame (#1129).
    frames("a sub-frame repaint", true, false, 5.01f, 5.03f, 750, 125, 126);
    frames("a region into a pad rounded up", true, false, 0.0f, 10.03f, 251, 0, 251);
    frames("an audio outpaint 0.03s before", true, false, 0.0f, 0.03f, 750, 0, 1);
    frames("a region ending far out", true, false, 10.0f, 1e10f, 750, 250, 750);
    // A latent outpaint of 0.03 s before the source, to the pad's end: one
    // frame padded, the region shifted by it as padded (0.04 s), so the
    // region is that frame -- not [0, 0), a region that repaints nothing.
    {
        const int   lpad_T = sec_latent_frames_nearest(0.03f);
        const float pad    = latent_frames_sec(lpad_T);
        frames("a latent outpaint 0.03s before", true, false, -0.03f + pad, pad, 750, 0, 1);
    }
    // A source's frames, as the bound before its encode counts them, at a
    // run's most: 15000 latent frames run, and 600 s of audio with a part
    // frame more is 15000 whole ones, which runs too -- one frame more of
    // either does not (cadenza-audio #1144). No sample is read.
    {
        const float sample = 0.0f;

        struct Case {
            const char * name;
            SynthInput   in;
            long long    want;
        };

        SynthInput most_latents, past_latents, most_audio, past_audio;
        most_latents.latents = past_latents.latents = &sample;
        most_latents.T_latent                       = ACE_MAX_LATENT_FRAMES;
        past_latents.T_latent                       = ACE_MAX_LATENT_FRAMES + 1;
        most_audio.audio = past_audio.audio = &sample;
        most_audio.len                      = ACE_MAX_LATENT_FRAMES * ACE_LATENT_HOP + ACE_LATENT_HOP - 1;
        past_audio.len                      = (ACE_MAX_LATENT_FRAMES + 1) * ACE_LATENT_HOP;
        for (const Case & c : {
                 Case{ "15000 latent frames",             most_latents, ACE_MAX_LATENT_FRAMES     },
                 Case{ "15001 latent frames",             past_latents, ACE_MAX_LATENT_FRAMES + 1 },
                 Case{ "600 s and a part frame of audio", most_audio,   ACE_MAX_LATENT_FRAMES     },
                 Case{ "15001 frames of audio",           past_audio,   ACE_MAX_LATENT_FRAMES + 1 }
        }) {
            const bool want_past = c.want > ACE_MAX_LATENT_FRAMES;
            if (c.in.frames() != c.want || frames_past_run_most(c.in.frames()) != want_past) {
                fprintf(stderr, "[Test] FAIL: %s is %lld frames (want %lld), %s\n", c.name, c.in.frames(), c.want,
                        frames_past_run_most(c.in.frames()) ? "past a run's most" : "within it");
                rc = 1;
            }
        }
    }
    if (rc == 0) {
        fprintf(stderr, "[Test] scenario 12 PASS\n");
    }
    return rc;
}

// Scenario 13: the task table, as a tool reads it (cadenza-audio #1094):
// what ace_synth_task_info says of each task -- a source needed by all but
// text2music, a caption by all but lego, extract and complete -- that it
// knows no other, and the caption rule the tools hold a request to by it.
// No model needed: `--scenarios tasks` runs it alone, with no --models.
static int scenario_task_table() {
    fprintf(stderr, "[Test] scenario 13: the task table, as a tool reads it\n");
    int rc = 0;

    struct Want {
        const char * task;
        bool         needs_source, needs_caption, cover_knobs, reads_region, reads_track, splices;
    };

    const Want wants[] = {
        Want{ "text2music",  false, true,  false, false, false, false },
        Want{ "cover",       true,  true,  true,  false, false, false },
        Want{ "cover-nofsq", true,  true,  true,  false, false, false },
        Want{ "repaint",     true,  true,  false, true,  false, true  },
        Want{ "lego",        true,  false, false, true,  true,  true  },
        Want{ "extract",     true,  false, false, false, true,  false },
        Want{ "complete",    true,  false, false, false, true,  false }
    };
    for (const Want & w : wants) {
        AceSynthTaskInfo info{ !w.needs_source, !w.needs_caption, !w.cover_knobs,
                               !w.reads_region, !w.reads_track,   !w.splices };
        if (!ace_synth_task_info(w.task, &info)) {
            fprintf(stderr, "[Test] FAIL: the task table does not know %s\n", w.task);
            rc = 1;
        } else if (info.needs_source != w.needs_source || info.needs_caption != w.needs_caption ||
                   info.cover_knobs != w.cover_knobs || info.reads_region != w.reads_region ||
                   info.reads_track != w.reads_track || info.splices != w.splices) {
            fprintf(stderr,
                    "[Test] FAIL: %s needs_source %d needs_caption %d cover_knobs %d reads_region %d reads_track %d "
                    "splices %d, want %d %d %d %d %d %d\n",
                    w.task, info.needs_source, info.needs_caption, info.cover_knobs, info.reads_region,
                    info.reads_track, info.splices, w.needs_source, w.needs_caption, w.cover_knobs, w.reads_region,
                    w.reads_track, w.splices);
            rc = 1;
        }
        // What a tool reads to skip decoding a source the task drops
        // (cadenza-audio #1157): the table's no-source tasks alone.
        if (ace_synth_task_ignores_source(w.task) != !w.needs_source) {
            fprintf(stderr, "[Test] FAIL: %s ignores a source %d, want %d\n", w.task,
                    ace_synth_task_ignores_source(w.task), !w.needs_source);
            rc = 1;
        }
        // And the words it is said by, the run's and the tools' alike
        // (cadenza-audio #1170): none for a task that works from a source.
        const std::string warning = ace_synth_source_ignored_warning(w.task);
        const std::string want_warning =
            w.needs_source ? "" : std::string("task '") + w.task + "' ignores the given source";
        if (warning != want_warning) {
            fprintf(stderr, "[Test] FAIL: %s's ignored source is said '%s', want '%s'\n", w.task, warning.c_str(),
                    want_warning.c_str());
            rc = 1;
        }
        // The batch rule by the column, both ways (#1150): a region bound
        // that is no number -- a NaN, an infinity, at either end and of
        // either sign -- is refused for a task that reads a region, and runs
        // for one that does not, which never reads its bounds.
        const float inf = std::numeric_limits<float>::infinity();
        for (const auto & [rs, re] : {
                 std::pair{ std::nanf(""), 1.0f          },
                 std::pair{ 0.5f,          std::nanf("") },
                 std::pair{ -inf,          1.0f          },
                 std::pair{ inf,           1.0f          },
                 std::pair{ 0.5f,          -inf          },
                 std::pair{ 0.5f,          inf           }
        }) {
            AceRequest r;
            request_init(&r);
            r.task_type        = w.task;
            r.caption          = "a short test";
            r.repainting_start = rs;
            r.repainting_end   = re;
            AceSynthBatchRefusal why{ -2, nullptr };
            const bool           refused = ace_synth_batch_refused(&r, 1, &why);
            const bool           said =
                refused && why.request == 0 && why.reason && std::string_view(why.reason) == kAceRefusalRegionNonfinite;
            if (refused != w.reads_region || (w.reads_region && !said)) {
                fprintf(stderr, "[Test] FAIL: a %s of region %g..%g: refused %d (%s), want %d\n", w.task, rs, re,
                        refused, refused && why.reason ? why.reason : "no reason", w.reads_region);
                rc = 1;
            }
        }
    }
    // Codes that hold no code are a request's own fault, said as that, not
    // as a mix of codes and none (#1165).
    {
        AceRequest a[2];
        for (AceRequest & r : a) {
            request_init(&r);
            r.task_type = "text2music";
            r.caption   = "lofi";
        }
        a[0].audio_codes = "  ";
        AceSynthBatchRefusal blank;
        if (!ace_synth_batch_refused(a, 2, &blank) || blank.request != 0 || blank.field || !blank.reason ||
            std::string_view(blank.reason) != kAceRefusalCodesEmpty) {
            fprintf(stderr, "[Test] FAIL: codes holding no code were not said as that (%s)\n",
                    blank.reason ? blank.reason : "no reason");
            rc = 1;
        }
    }
    // A request's own faults that need no source are refused before any job
    // (cadenza-audio #1193): a repaint's region of its own that ends at or
    // before its start -- not one whose -1 end reads against the source, nor
    // a lego's inverted bounds, which ask no region -- and a length its
    // duration or codes set past a run's most, the codes' named by their take
    // and the duration's as the batch's. A source task's length is its
    // source's, so its duration is not asked.
    {
        struct Region {
            const char * task;
            float        rs, re;
            bool         refused;
        };

        for (const Region & c : {
                 Region{ "repaint", 1.5f, 0.5f,  true  },
                 Region{ "repaint", 1.5f, 1.5f,  true  },
                 Region{ "repaint", 1.5f, -1.0f, false },
                 Region{ "repaint", 0.5f, 1.5f,  false },
                 Region{ "lego",    1.5f, 0.5f,  false }
        }) {
            AceRequest r;
            request_init(&r);
            r.task_type        = c.task;
            r.caption          = "a short test";
            r.repainting_start = c.rs;
            r.repainting_end   = c.re;
            AceSynthBatchRefusal why;
            const bool           refused = ace_synth_batch_refused(&r, 1, &why);
            if (refused != c.refused ||
                (refused && (why.request != 0 || !why.reason || strcmp(why.reason, kAceRefusalRegionEmpty)))) {
                fprintf(stderr, "[Test] FAIL: a %s of %.1f..%.1f s: refused %d (%s), want %d\n", c.task, c.rs, c.re,
                        refused, refused && why.reason ? why.reason : "no reason", c.refused);
                rc = 1;
            }
        }
        auto codes = [](int n) {
            std::string out;
            for (int i = 0; i < n; i++) {
                out += i ? ",1" : "1";
            }
            return out;
        };
        const int most_codes = ACE_MAX_LATENT_FRAMES / ACE_LATENT_FRAMES_PER_CODE;
        AceRequest a[2];
        for (AceRequest & r : a) {
            request_init(&r);
            r.task_type = "text2music";
            r.caption   = "lofi";
        }
        a[0].audio_codes = codes(4);
        a[1].audio_codes = codes(most_codes);
        AceSynthBatchRefusal held{ -7, "untouched" };
        if (ace_synth_batch_refused(a, 2, &held)) {
            fprintf(stderr, "[Test] FAIL: codes of a run's most were refused (%s)\n", held.reason);
            rc = 1;
        }
        a[1].audio_codes = codes(most_codes + 1);
        AceSynthBatchRefusal past;
        if (!ace_synth_batch_refused(a, 2, &past) || past.request != 1 || !past.reason ||
            strcmp(past.reason, kAceRefusalLengthTooLong)) {
            fprintf(stderr, "[Test] FAIL: codes past a run's most were not refused by their take (%d: %s)\n",
                    past.request, past.reason ? past.reason : "no reason");
            rc = 1;
        }
        AceRequest one;
        request_init(&one);
        one.task_type = "text2music";
        one.caption   = "lofi";
        for (const auto & [duration, refused] : {
                 std::pair{ 0.0f, false },
                 std::pair{ latent_frames_sec(ACE_MAX_LATENT_FRAMES), false },
                 std::pair{ latent_frames_sec(ACE_MAX_LATENT_FRAMES) + 60.0f, true }
        }) {
            one.duration = duration;
            AceSynthBatchRefusal why;
            const bool           said = ace_synth_batch_refused(&one, 1, &why);
            if (said != refused ||
                (said && (why.request != -1 || !why.reason || strcmp(why.reason, kAceRefusalLengthTooLong)))) {
                fprintf(stderr, "[Test] FAIL: a text2music of %.0f s: refused %d (%s), want %d\n", duration, said,
                        said && why.reason ? why.reason : "no reason", refused);
                rc = 1;
            }
        }
        // A duration short of one latent frame sets a run of none: refused by
        // its own request; one frame runs, and so do codes or a source that
        // set the length whatever the duration says (cadenza-audio #1351).
        const float frame_sec = latent_frames_sec(1);
        for (const auto & [task, duration, with_codes, refused] : {
                 std::tuple{ "text2music", 0.02f,     false, true  },
                 std::tuple{ "text2music", frame_sec, false, false },
                 std::tuple{ "text2music", 0.02f,     true,  false },
                 std::tuple{ "cover",      0.02f,     false, false },
        }) {
            AceRequest r[2];
            for (AceRequest & q : r) {
                request_init(&q);
                q.task_type   = task;
                q.caption     = "lofi";
                q.duration    = duration;
                q.audio_codes = with_codes ? codes(4) : "";
            }
            AceSynthBatchRefusal why;
            const bool           said = ace_synth_batch_refused(r, 2, &why);
            if (said != refused ||
                (said && (why.request != 0 || !why.reason || strcmp(why.reason, kAceRefusalDurationNoFrame)))) {
                fprintf(stderr, "[Test] FAIL: a %s of %.3f s%s: refused %d (%d: %s), want %d\n", task, duration,
                        with_codes ? " with codes" : "", said, why.request,
                        said && why.reason ? why.reason : "no reason", refused);
                rc = 1;
            }
        }
        one.task_type = "cover";
        one.duration  = latent_frames_sec(ACE_MAX_LATENT_FRAMES) + 60.0f;
        if (ace_synth_batch_refused(&one, 1, nullptr)) {
            fprintf(stderr, "[Test] FAIL: a cover's duration was asked, not its source's length\n");
            rc = 1;
        }
    }
    // The batch rule names the field a shared setting differs in, and none
    // for any other refusal; a planned batch asks its first's caption alone
    // (cadenza-audio #1165).
    {
        AceRequest a[2];
        for (AceRequest & r : a) {
            request_init(&r);
            r.task_type = "text2music";
            r.caption   = "lofi";
        }
        AceSynthBatchRefusal why;
        a[1].inference_steps = a[0].inference_steps + 1;
        if (!ace_synth_batch_refused(a, 2, &why) || why.request != 1 || !why.field ||
            std::string_view(why.field) != "inference_steps") {
            fprintf(stderr, "[Test] FAIL: the steps were not named as the field (%s)\n",
                    why.field ? why.field : "none");
            rc = 1;
        }
        a[1].inference_steps = a[0].inference_steps;
        a[1].audio_codes     = "1,2";
        AceSynthBatchRefusal mix;
        if (!ace_synth_batch_refused(a, 2, &mix) || !mix.field || std::string_view(mix.field) != "audio_codes" ||
            !mix.reason || !strstr(mix.reason, (std::string(kAceRefusalDiffersIn) + "audio_codes").c_str())) {
            fprintf(stderr, "[Test] FAIL: a mix of codes and none was not named by audio_codes\n");
            rc = 1;
        }
        a[1].audio_codes.clear();
        a[1].caption.clear();
        AceSynthBatchRefusal bare{ -7, "untouched", "untouched" };
        if (!ace_synth_batch_refused(a, 2, &bare) || bare.request != 1 || bare.field || !bare.reason ||
            std::string_view(bare.reason) != kAceRefusalCaptionRequired) {
            fprintf(stderr, "[Test] FAIL: a later take short of a caption was not refused, fieldless\n");
            rc = 1;
        }
        if (ace_synth_batch_refused(a, 2, nullptr, true)) {
            fprintf(stderr, "[Test] FAIL: a planned batch's later caption was asked\n");
            rc = 1;
        }
        a[0].caption.clear();
        a[1].caption = "lofi";
        AceSynthBatchRefusal first;
        if (!ace_synth_batch_refused(a, 2, &first, true) || first.request != -1) {
            fprintf(stderr, "[Test] FAIL: a planned batch's caption was not refused as the batch's\n");
            rc = 1;
        }
    }
    // The region reason's text, as ace-server's 400 and ARCHITECTURE say it:
    // the constant is compared against, so its words are pinned here (#1185).
    if (std::string_view(kAceRefusalRegionNonfinite) != "a region bound is not a finite number") {
        fprintf(stderr, "[Test] FAIL: the region reason reads '%s'\n", kAceRefusalRegionNonfinite);
        rc = 1;
    }
    // The engine's own tasks, walked: each is one of the rows above, and
    // there are as many -- a task added to the table and not here fails
    // (#1185).
    {
        int tasks = 0;
        for (const char * task; (task = ace_synth_task_name(tasks)) != nullptr; tasks++) {
            // A splice is of the region: a task that splices and reads no
            // region would splice bounds the batch rule never checked
            // (cadenza-audio #1190).
            AceSynthTaskInfo info;
            if (ace_synth_task_info(task, &info) && info.splices && !info.reads_region) {
                fprintf(stderr, "[Test] FAIL: the table's %s splices its source and reads no region\n", task);
                rc = 1;
            }
            bool row = false;
            for (const Want & w : wants) {
                row = row || !strcmp(w.task, task);
            }
            if (!row) {
                fprintf(stderr, "[Test] FAIL: the table's %s is not a row of this test\n", task);
                rc = 1;
            }
        }
        const int rows = (int) (sizeof(wants) / sizeof(wants[0]));
        if (tasks != rows || tasks != ace_synth_task_count() || ace_synth_task_name(-1) || ace_synth_task_name(tasks)) {
            fprintf(stderr, "[Test] FAIL: the table walks %d tasks, want the %d rows above\n", tasks, rows);
            rc = 1;
        }
    }
    // A task it does not know -- misspelt, empty, none -- is said as that,
    // the caller's info left as it was; nor does it ignore a source, said
    // in no words: the tools refuse it by the batch rule, by name, before
    // any source is read (cadenza-audio #1170).
    for (const char * task : { "covers", "", (const char *) nullptr }) {
        AceSynthTaskInfo info{ true, false, true, true, true, true };
        if (ace_synth_task_info(task, &info) || !info.needs_source || info.needs_caption || !info.cover_knobs ||
            !info.reads_region || !info.reads_track || !info.splices) {
            fprintf(stderr, "[Test] FAIL: the task table knows '%s', or wrote to the info of a task it does not\n",
                    task ? task : "(null)");
            rc = 1;
        }
        if (ace_synth_task_ignores_source(task) || !ace_synth_source_ignored_warning(task).empty()) {
            fprintf(stderr, "[Test] FAIL: an unknown task '%s' ignores a source\n", task ? task : "(null)");
            rc = 1;
        }
        // Nor is it refused for its inputs: the batch rule refuses it by name.
        AceSynthBatchRefusal why{ -7, "untouched" };
        if (ace_synth_inputs_refused(task, nullptr, 0, nullptr, 0, &why) || why.request != -7) {
            fprintf(stderr, "[Test] FAIL: an unknown task '%s' was refused for its inputs\n", task ? task : "(null)");
            rc = 1;
        }
    }
    // The input rule a tool asks before it loads a model, as run_task holds
    // a run to it (#1193), of every task the table holds (#1194): a task that
    // needs a source is refused given none, said as that, and runs given one;
    // a task that needs none runs either way. The source is read as the run
    // reads it: a buffer of no sample or no frame is none (#1194).
    const float sample[2]                  = {};
    const float frame[ACE_LATENT_CHANNELS] = {};

    struct Source {
        const char *  what;
        const float * audio;
        int           len;
        const float * latents;
        int           T_latent;
        bool          given;
    };

    const Source sources[] = {
        { "no source",           nullptr, 0, nullptr, 0, false },
        { "audio of no sample",  sample,  0, nullptr, 0, false },
        { "latents of no frame", nullptr, 0, frame,   0, false },
        { "a sample's audio",    sample,  1, nullptr, 0, true  },
        { "a frame's latents",   nullptr, 0, frame,   1, true  },
    };
    for (int t = 0; t < ace_synth_task_count(); t++) {
        const char *     task = ace_synth_task_name(t);
        AceSynthTaskInfo info;
        if (!ace_synth_task_info(task, &info)) {
            fprintf(stderr, "[Test] FAIL: the table's task %d (%s) has no info\n", t, task ? task : "(null)");
            rc = 1;
            continue;
        }
        for (const Source & src : sources) {
            AceSynthBatchRefusal why;
            const bool refused = ace_synth_inputs_refused(task, src.audio, src.len, src.latents, src.T_latent, &why);
            const bool want    = info.needs_source && !src.given;
            if (refused != want || (want && (why.request != -1 || !why.reason ||
                                             std::string_view(why.reason) != kAceRefusalSourceRequired))) {
                fprintf(stderr, "[Test] FAIL: a %s given %s refused %d (%s), want %d\n", task, src.what, refused,
                        why.reason ? why.reason : "no reason", want);
                rc = 1;
            }
        }
    }
    // The caption rule: a task told what to make by its caption needs one,
    // and so does a task the engine does not know, refused by name later.
    auto missing = [&](const char * task, const char * caption, bool want) {
        AceRequest r;
        request_init(&r);
        r.task_type = task;
        r.caption   = caption;
        if (ace_synth_request_missing_caption(&r) != want) {
            fprintf(stderr, "[Test] FAIL: a %s request with caption '%s' is %s\n", task, caption,
                    want ? "not short of one" : "short of one");
            rc = 1;
        }
    };
    missing("text2music", "", true);
    missing("cover", "", true);
    missing("covers", "", true);
    missing("lego", "", false);
    missing("extract", "", false);
    missing("complete", "", false);
    missing("text2music", "a song", false);
    missing("covers", "a song", false);
    // A caption of whitespace alone is none (the app's models trim it too).
    missing("text2music", " \t\n", true);
    missing("lego", " ", false);
    // The app's trim is Unicode's: no-break, ideographic and line-separator
    // spaces are white space too; a zero-width space is not (nor is it in
    // Swift's set), so a caption of it is given.
    missing("text2music", "\xC2\xA0", true);
    missing("text2music", "\xE3\x80\x80 \xE2\x80\xA8", true);
    missing("text2music", "\xE2\x80\x8B", false);
    missing("text2music", "\xC2\xA0song", false);
    // Bytes that start no well-formed code point are a character, not white
    // space: a lone 0x85 or 0xA0 (Latin-1), an overlong space (C0 A0), a
    // 4-byte lead cut short (F2 80 80), a stray continuation byte.
    missing("text2music", "\x85", false);
    missing("text2music", "\xA0", false);
    missing("text2music", "\xC0\xA0", false);
    missing("text2music", "\xF2\x80\x80", false);
    missing("text2music", " \x80 ", false);
    // A batch is refused up front, by request and reason, for a task the
    // engine does not know (said as that, before any caption), requests that
    // mix tasks, or a request short of its caption -- any of them, not only
    // the first (cadenza-audio #1123).
    {
        struct Req {
            const char * task;
            const char * caption;
        };

        struct Case {
            const char *     name;
            std::vector<Req> batch;
            int              want_request;  // -1: not refused
        };

        // The reason each refusal is said with: the case's name says which.
        auto want_reason = [](const char * name) {
            return strstr(name, "unknown") ? kAceRefusalUnknownTask :
                   strstr(name, " then ")  ? kAceRefusalMixedTasks :
                                             kAceRefusalCaptionRequired;
        };

        const std::vector<Case> cases = {
            { "one text2music",                   { { "text2music", "a song" } },                              -1 },
            { "two text2music",                   { { "text2music", "a song" }, { "text2music", "another" } }, -1 },
            { "lego with no captions",            { { "lego", "" }, { "lego", "" } },                          -1 },
            { "an unknown task, no caption",      { { "covers", "" } },                                        0  },
            { "a cover then a text2music",        { { "cover", "a song" }, { "text2music", "a song" } },       1  },
            { "a text2music then a cover",        { { "text2music", "a song" }, { "cover", "a song" } },       1  },
            { "a second request with no caption", { { "text2music", "a song" }, { "text2music", "" } },        1  },
            { "a second request of whitespace",   { { "cover", "a song" }, { "cover", "  " } },                1  },
            { "an unknown task second",           { { "text2music", "a song" }, { "covr", "a song" } },        1  },
        };
        for (const Case & c : cases) {
            std::vector<AceRequest> reqs(c.batch.size());
            for (size_t i = 0; i < c.batch.size(); i++) {
                request_init(&reqs[i]);
                reqs[i].task_type = c.batch[i].task;
                reqs[i].caption   = c.batch[i].caption;
            }
            AceSynthBatchRefusal why;
            const bool           refused = ace_synth_batch_refused(reqs.data(), (int) reqs.size(), &why);
            if (refused != (c.want_request >= 0) ||
                (refused && (why.request != c.want_request || !why.reason ||
                             std::string_view(why.reason) != want_reason(c.name)))) {
                fprintf(stderr, "[Test] FAIL: %s: refused %d for request %d (%s), want %s request %d\n", c.name,
                        refused, why.request, why.reason ? why.reason : "no reason",
                        c.want_request >= 0 ? "for" : "none,", c.want_request);
                rc = 1;
            }
        }
        // The unknown task is said as that, not as its missing caption.
        AceRequest unknown;
        request_init(&unknown);
        unknown.task_type = "covers";
        AceSynthBatchRefusal why;
        AceRequest second[2];
        request_init(&second[0]);
        request_init(&second[1]);
        second[0].caption   = "a song";
        second[1].caption   = "a song";
        second[1].task_type = "covr";
        AceSynthBatchRefusal second_why;
        if (!ace_synth_batch_refused(second, 2, &second_why) || !second_why.reason ||
            std::string_view(second_why.reason) != kAceRefusalUnknownTask) {
            fprintf(stderr, "[Test] FAIL: an unknown task second in a batch is refused as '%s', not as unknown\n",
                    second_why.reason ? second_why.reason : "nothing");
            rc = 1;
        }
        // The requests the tools run: each its synth_batch_size takes, the
        // batch clamped to 9 -- so a request past the 9th take refuses nothing.
        {
            std::vector<AceRequest> batch(10);
            for (AceRequest & r : batch) {
                request_init(&r);
            }
            const int ten_of_one      = ace_synth_requests_run(batch.data(), 10);
            batch[0].synth_batch_size = 9;
            const int after_nine      = ace_synth_requests_run(batch.data(), 10);
            // A request that fills the cap runs alone: the next isn't listed at 0.
            if (ace_synth_batch_takes(batch.data(), 10).takes != std::vector<int>{ 9 }) {
                fprintf(stderr, "[Test] FAIL: a batch whose first request fills the cap runs more than it\n");
                rc = 1;
            }
            batch[0].synth_batch_size = 4;
            batch[1].synth_batch_size = 4;
            const int after_eight     = ace_synth_requests_run(batch.data(), 10);
            if (ten_of_one != 9 || after_nine != 1 || after_eight != 3) {
                fprintf(stderr, "[Test] FAIL: the tools run %d, %d, %d requests, want 9, 1, 3\n", ten_of_one,
                        after_nine, after_eight);
                rc = 1;
            }
            // The takes the tools allocate and expand: 4 + 4 + the third's 1
            // of its 3, trimmed to the cap; 18 asked, the other seven one each (#1243).
            batch[2].synth_batch_size      = 3;
            const AceSynthBatchTakes eight = ace_synth_batch_takes(batch.data(), 10);
            if (eight.takes != std::vector<int>{ 4, 4, 1 } || eight.total != 9 || eight.asked != 4 + 4 + 3 + 7) {
                fprintf(stderr, "[Test] FAIL: the batch's takes are %zu request(s), %d in all of %lld asked\n",
                        eight.takes.size(), eight.total, eight.asked);
                rc = 1;
            }
            // Under the cap, every request runs all its takes, a size below 1 being one.
            batch[0].synth_batch_size      = 0;
            batch[1].synth_batch_size      = 2;
            const AceSynthBatchTakes under = ace_synth_batch_takes(batch.data(), 2);
            const AceSynthBatchTakes none  = ace_synth_batch_takes(batch.data(), 0);
            const AceSynthBatchTakes null  = ace_synth_batch_takes(nullptr, 3);
            if (under.takes != std::vector<int>{ 1, 2 } || under.total != 3 || under.asked != 3 ||
                !none.takes.empty() || none.total != 0 || none.asked != 0 || !null.takes.empty() || null.total != 0) {
                fprintf(stderr, "[Test] FAIL: an uncapped batch's takes are %d of %lld; an empty one's %d\n",
                        under.total, under.asked, none.total);
                rc = 1;
            }
            // A request's raw size is what it asks for, so a lone request
            // over the cap asks more than runs, and the tools log its clamp:
            // 50 asks 50 and runs 9; {50, 1} asks 51. Summed in 64 bits:
            // two of INT_MAX ask both, not a wrapped int (#1269).
            batch[0].synth_batch_size     = 50;
            batch[1].synth_batch_size     = 1;
            const AceSynthBatchTakes lone = ace_synth_batch_takes(batch.data(), 1);
            const AceSynthBatchTakes two  = ace_synth_batch_takes(batch.data(), 2);
            batch[0].synth_batch_size     = std::numeric_limits<int>::max();
            batch[1].synth_batch_size     = std::numeric_limits<int>::max();
            const AceSynthBatchTakes wide = ace_synth_batch_takes(batch.data(), 2);
            if (lone.takes != std::vector<int>{ 9 } || lone.asked != 50 || two.takes != std::vector<int>{ 9 } ||
                two.asked != 51 || wide.total != 9 || wide.asked != 2LL * std::numeric_limits<int>::max()) {
                fprintf(stderr, "[Test] FAIL: a lone 50 asks %lld, {50, 1} %lld, two of INT_MAX %lld\n", lone.asked,
                        two.asked, wide.asked);
                rc = 1;
            }
        }
        // An empty batch is refused, not read past.
        AceSynthBatchRefusal empty_why;
        if (!ace_synth_batch_refused(&unknown, 0, &empty_why) || empty_why.request != -1 || !empty_why.reason ||
            std::string_view(empty_why.reason) != kAceRefusalBatchEmpty) {
            fprintf(stderr, "[Test] FAIL: an empty batch was not refused as one\n");
            rc = 1;
        }
        if (!ace_synth_batch_refused(&unknown, 1, &why) || !why.reason ||
            std::string_view(why.reason) != kAceRefusalUnknownTask) {
            fprintf(stderr, "[Test] FAIL: an unknown task with no caption is refused as '%s', not as unknown\n",
                    why.reason ? why.reason : "nothing");
            rc = 1;
        }
    }
    // A batch whose requests differ in a field the batch shares -- one the
    // engine or the tools read from its first request alone -- is refused, by
    // the request and the field; one differing only in a take's own fields
    // runs (#1159). Every field request_to_json writes is held to the table,
    // so a field added unclassified fails here.
    {
        enum Kind { PER_TAKE, SHARED, TASK };

        struct Field {
            const char * key;
            Kind         kind;
            const char * reads;    // a task the field is read under
            const char * ignores;  // a task it is not, or NULL: every task reads it
        };

        const std::vector<Field> fields = {
            { "caption",              PER_TAKE, "text2music", nullptr      },
            { "lyrics",               PER_TAKE, "text2music", nullptr      },
            { "bpm",                  PER_TAKE, "text2music", nullptr      },
            { "duration",             SHARED,   "text2music", "cover"      }, // #1162
            { "keyscale",             PER_TAKE, "text2music", nullptr      },
            { "timesignature",        PER_TAKE, "text2music", nullptr      },
            { "vocal_language",       PER_TAKE, "text2music", nullptr      },
            { "lm_batch_size",        PER_TAKE, "text2music", nullptr      },
            { "synth_batch_size",     PER_TAKE, "text2music", nullptr      },
            { "seed",                 PER_TAKE, "text2music", nullptr      },
            { "lm_temperature",       PER_TAKE, "text2music", nullptr      },
            { "lm_cfg_scale",         PER_TAKE, "text2music", nullptr      },
            { "lm_top_p",             PER_TAKE, "text2music", nullptr      },
            { "lm_top_k",             PER_TAKE, "text2music", nullptr      },
            { "lm_negative_prompt",   PER_TAKE, "text2music", nullptr      },
            { "lm_seed",              PER_TAKE, "text2music", nullptr      },
            { "use_cot_caption",      PER_TAKE, "text2music", nullptr      },
            { "audio_codes",          PER_TAKE, "cover",      nullptr      }, // text2music: below
            { "inference_steps",      SHARED,   "text2music", nullptr      },
            { "guidance_scale",       SHARED,   "text2music", nullptr      },
            { "shift",                SHARED,   "text2music", nullptr      },
            { "dcw_scaler",           SHARED,   "text2music", nullptr      },
            { "dcw_high_scaler",      SHARED,   "text2music", nullptr      },
            { "dcw_mode",             SHARED,   "text2music", nullptr      },
            { "audio_cover_strength", SHARED,   "cover",      "repaint"    },
            { "cover_noise_strength", SHARED,   "cover",      "lego"       },
            { "repainting_start",     SHARED,   "repaint",    "cover"      },
            { "repainting_end",       SHARED,   "lego",       "extract"    },
            { "latent_shift",         SHARED,   "text2music", nullptr      },
            { "latent_rescale",       SHARED,   "text2music", nullptr      },
            { "custom_timesteps",     SHARED,   "text2music", nullptr      },
            { "task_type",            TASK,     "text2music", nullptr      },
            { "track",                SHARED,   "extract",    "text2music" },
            { "solver",               SHARED,   "text2music", nullptr      },
            { "stork_substeps",       SHARED,   "text2music", nullptr      },
            { "lm_mode",              PER_TAKE, "text2music", nullptr      },
            { "output_format",        SHARED,   "text2music", nullptr      },
            { "synth_model",          SHARED,   "text2music", nullptr      },
            { "lm_model",             PER_TAKE, "text2music", nullptr      },
            { "adapter",              SHARED,   "text2music", nullptr      },
            { "adapter_scale",        SHARED,   "text2music", nullptr      },
            { "vae",                  SHARED,   "text2music", nullptr      },
            { "peak_clip",            SHARED,   "text2music", nullptr      },
            { "mp3_bitrate",          PER_TAKE, "text2music", nullptr      },
        };

        // The top-level keys of a default request's full JSON, with each
        // one's value as written.
        AceRequest def;
        request_init(&def);
        const std::string                  json = request_to_json(&def, false);
        std::map<std::string, std::string> written;
        for (size_t at = json.find('"'); at != std::string::npos; at = json.find('"', at)) {
            const size_t close = json.find('"', at + 1);
            const size_t colon = json.find_first_not_of(" \n", close + 1);
            if (close == std::string::npos || colon == std::string::npos || json[colon] != ':') {
                at = close == std::string::npos ? close : close + 1;
                continue;
            }
            const size_t value = json.find_first_not_of(" \n", colon + 1);
            const size_t quote =
                value == std::string::npos || json[value] != '"' ? std::string::npos : json.find('"', value + 1);
            const size_t end = quote != std::string::npos ? quote + 1 :
                               value == std::string::npos ? std::string::npos :
                                                            json.find_first_of(",\n}", value);
            if (end == std::string::npos) {
                fprintf(stderr, "[Test] FAIL: request_to_json's output does not scan as flat key/value JSON\n");
                rc = 1;
                break;
            }
            written[json.substr(at + 1, close - at - 1)] = json.substr(value, end - value);
            at                                           = end;
        }
        std::map<std::string, const Field *> table;
        for (const Field & f : fields) {
            table[f.key] = &f;
            if (!written.count(f.key)) {
                fprintf(stderr, "[Test] FAIL: the field table names %s, which request_to_json does not write\n", f.key);
                rc = 1;
            }
        }
        // A request of `task` with `key` set to a value other than its default.
        auto differing = [&](const char * task, const std::string & key) {
            const std::string & was = written[key];
            const std::string   now = was[0] == '"'      ? "\"zz\"" :
                                      was == "true"      ? "false" :
                                      was == "false"     ? "true" :
                                      was.find("2") == 0 ? "3" :
                                                           "2";
            const std::string   body =
                "{\"task_type\":\"" + std::string(task) + "\",\"caption\":\"a song\",\"" + key + "\":" + now + "}";
            AceRequest r;
            if (!request_parse_json(&r, body.c_str())) {
                fprintf(stderr, "[Test] FAIL: %s does not parse\n", body.c_str());
                rc = 1;
            }
            return r;
        };
        auto batch_of = [](const char * task, const AceRequest & second) {
            std::vector<AceRequest> b(2);
            request_init(&b[0]);
            b[0].task_type = task;
            b[0].caption   = "a song";
            b[1]           = second;
            return b;
        };
        for (const auto & [key, value] : written) {
            const auto it = table.find(key);
            if (it == table.end()) {
                fprintf(stderr, "[Test] FAIL: request field %s is in no class: per take, or shared and refused\n",
                        key.c_str());
                rc = 1;
                continue;
            }
            const Field & f = *it->second;
            if (f.kind == TASK) {
                continue;  // a mix of tasks, refused above
            }
            AceSynthBatchRefusal    why;
            std::vector<AceRequest> b       = batch_of(f.reads, differing(f.reads, key));
            const bool              refused = ace_synth_batch_refused(b.data(), 2, &why);
            const std::string       said    = kAceRefusalDiffersIn + key + ":";
            const bool              runs    = f.kind == PER_TAKE;
            if (runs ? refused : (!refused || why.request != 1 || !why.reason || !strstr(why.reason, said.c_str()))) {
                fprintf(stderr, "[Test] FAIL: two %s requests differing in %s: refused %d (%s), want %s\n", f.reads,
                        key.c_str(), refused, why.reason ? why.reason : "no reason", runs ? "none" : said.c_str());
                rc = 1;
            }
            if (f.kind == SHARED && f.ignores) {
                AceSynthBatchRefusal    ignored_why;
                std::vector<AceRequest> ignored = batch_of(f.ignores, differing(f.ignores, key));
                if (ace_synth_batch_refused(ignored.data(), 2, &ignored_why)) {
                    fprintf(stderr, "[Test] FAIL: two %s requests differing in %s, which it ignores, refused (%s)\n",
                            f.ignores, key.c_str(), ignored_why.reason ? ignored_why.reason : "no reason");
                    rc = 1;
                }
            }
        }
        // Any request's region bound that is no number is said as that, up
        // front, for the first request that has one -- not as a difference.
        for (const auto & [first_nan, second_nan] : std::vector<std::pair<bool, bool>>{
                 { false, true  },
                 { true,  false },
                 { true,  true  }
        }) {
            std::vector<AceRequest> b(2);
            for (AceRequest & r : b) {
                request_init(&r);
                r.task_type = "repaint";
                r.caption   = "a song";
            }
            if (first_nan) {
                b[0].repainting_start = std::numeric_limits<float>::quiet_NaN();
            }
            if (second_nan) {
                b[1].repainting_end = std::numeric_limits<float>::infinity();
            }
            const int            want = first_nan ? 0 : 1;
            AceSynthBatchRefusal why;
            if (!ace_synth_batch_refused(b.data(), 2, &why) || why.request != want || !why.reason ||
                std::string_view(why.reason) != kAceRefusalRegionNonfinite) {
                fprintf(stderr,
                        "[Test] FAIL: repaints with a bound no number (%d, %d) refused for %d as '%s', want %d\n",
                        first_nan, second_nan, why.request, why.reason ? why.reason : "nothing", want);
                rc = 1;
            }
        }
        // A text2music's codes are its own, but having any is the batch's:
        // codes then none (either order) is refused; two sets of codes run.
        // Codes that are not empty yet hold no code are refused as that, for
        // the first request with them: the LM would read them as given.
        struct CodesCase {
            const char * first;
            const char * second;
            int          want_request;  // -1: runs
            const char * want_reason;
        };

        for (const CodesCase & c : std::vector<CodesCase>{
                 { "1,2,3", "",      1,  "some give codes and some none" },
                 { "",      "1,2,3", 1,  "some give codes and some none" },
                 { "1,2,3", " , ",   1,  kAceRefusalCodesEmpty           },
                 { " ",     "",      0,  kAceRefusalCodesEmpty           },
                 { "abc",   "abc",   0,  kAceRefusalCodesEmpty           },
                 { "1,2,3", "4,5",   -1, nullptr                         },
        }) {
            std::vector<AceRequest> b(2);
            for (AceRequest & r : b) {
                request_init(&r);
                r.caption = "a song";
            }
            b[0].audio_codes = c.first;
            b[1].audio_codes = c.second;
            AceSynthBatchRefusal why;
            const bool           refused = ace_synth_batch_refused(b.data(), 2, &why);
            if (refused != (c.want_request >= 0) ||
                (refused && (why.request != c.want_request || !why.reason || !strstr(why.reason, c.want_reason)))) {
                fprintf(stderr, "[Test] FAIL: text2music codes '%s' then '%s': refused %d for %d (%s), want %d\n",
                        c.first, c.second, refused, why.request, why.reason ? why.reason : "no reason", c.want_request);
                rc = 1;
            }
        }
        // A lego that asks no region asks the whole song, whichever unset
        // bounds it sends -- the webui's (0, 0), the default (0, -1), an end
        // at or before its start -- so those differ in nothing; against a
        // region asked, they differ.
        {
            struct Bounds {
                float start, end;
            };

            const std::vector<std::tuple<Bounds, Bounds, bool>> pairs = {
                { { 0.0f, 0.0f },  { 0.0f, -1.0f }, false },
                { { 0.0f, -1.0f }, { 5.0f, 3.0f },  false },
                { { 0.0f, 0.0f },  { 2.0f, 5.0f },  true  },
                { { 2.0f, 5.0f },  { 0.0f, -1.0f }, true  },
                { { 2.0f, 5.0f },  { 2.0f, 6.0f },  true  },
            };
            for (const auto & [first, second, differ] : pairs) {
                std::vector<AceRequest> b(2);
                for (AceRequest & r : b) {
                    request_init(&r);
                    r.task_type = "lego";
                }
                b[0].repainting_start = first.start;
                b[0].repainting_end   = first.end;
                b[1].repainting_start = second.start;
                b[1].repainting_end   = second.end;
                AceSynthBatchRefusal why;
                const bool           refused = ace_synth_batch_refused(b.data(), 2, &why);
                if (refused != differ ||
                    (refused && (!why.reason ||
                                 !strstr(why.reason, (std::string(kAceRefusalDiffersIn) + "repainting_").c_str())))) {
                    fprintf(stderr, "[Test] FAIL: legos of %g..%g then %g..%g: refused %d (%s), want %d\n", first.start,
                            first.end, second.start, second.end, refused, why.reason ? why.reason : "no reason",
                            differ);
                    rc = 1;
                }
            }
        }
        // Only the first difference is said, at the first request with one.
        {
            std::vector<AceRequest> b(3);
            for (AceRequest & r : b) {
                request_init(&r);
                r.task_type = "lego";
                r.track     = "guitar";
            }
            b[2].track = "drums";
            AceSynthBatchRefusal why;
            if (!ace_synth_batch_refused(b.data(), 3, &why) || why.request != 2 || !why.reason ||
                !strstr(why.reason, (std::string(kAceRefusalDiffersIn) + "track:").c_str())) {
                fprintf(stderr, "[Test] FAIL: legos of guitar, guitar, drums refused for request %d (%s), want 2\n",
                        why.request, why.reason ? why.reason : "no reason");
                rc = 1;
            }
        }
    }
    // The ops that read the cover knobs ask the state's row, st.task -- the
    // table's, which run_task sets -- not use_source_context, which a
    // lego, an extract, a complete and a text2music from codes set too
    // (#1154). A state reached without run_task's rewrite of s.rr, its knobs
    // as asked (strength 0.5, noise 0.5), switches its context to silence and
    // blends its noise into the source for a cover alone; any other task runs
    // its every step on the source, from noise alone.
    {
        const int T = 4, Oc = 64, ctx_ch = 128, steps = 8;
        DiTMeta   meta{};
        meta.silence_full.assign((size_t) T * Oc, 0.25f);
        AceSynth fake{};
        fake.meta   = &meta;
        fake.Oc     = Oc;
        fake.ctx_ch = ctx_ch;

        // Every row of the table, repaint among them (#1187): the gates read
        // the row the state holds, and no row that reads the cover knobs
        // splices its source back, which the switch rule leans on.
        for (int row = 0; row < ace_synth_task_count(); row++) {
            const char *     task = ace_synth_task_name(row);
            AceSynthTaskInfo info;
            if (!ace_synth_task_info(task, &info)) {
                fprintf(stderr, "[Test] FAIL: the table's %s has no row\n", task);
                rc = 1;
                continue;
            }
            if (info.cover_knobs && info.splices) {
                fprintf(stderr, "[Test] FAIL: the table's %s reads the cover knobs and splices its source\n", task);
                rc = 1;
            }

            SynthState st{};
            st.Oc                 = Oc;
            st.ctx_ch             = ctx_ch;
            st.T                  = T;
            st.T_cover            = T;
            st.use_source_context = true;
            st.have_cover         = true;
            st.task               = info;
            request_init(&st.rr);
            st.rr.task_type            = task;
            st.rr.audio_cover_strength = 0.5f;
            st.rr.cover_noise_strength = 0.5f;
            st.cover_latents.assign((size_t) T * Oc, 1.0f);
            st.num_steps = steps;
            for (int i = 0; i < steps; i++) {
                st.schedule.push_back(1.0f - (float) i / steps);
            }
            AceRequest req = st.rr;
            req.seed       = 1;
            // The text encode's decision, as ops_encode_text makes it -- the
            // silence switch runs only with it (#1187); scenario 11 holds
            // ops_encode_text itself to the rule.
            st.need_enc_switch = cover_switches_context(st);
            if (ops_build_context_silence(&fake, 1, st) != 0) {
                fprintf(stderr, "[Test] FAIL: a %s's context switch failed\n", task);
                rc = 1;
            }
            ops_init_noise(&fake, &req, 1, st);
            const bool switched = cover_switches_context(st) && st.cover_steps >= 0 && !st.context_silence.empty();
            const bool blended  = cover_blends_noise(st) && st.num_steps < steps;
            if (switched != info.cover_knobs || blended != info.cover_knobs ||
                (!info.cover_knobs && (st.cover_steps != -1 || st.num_steps != steps))) {
                fprintf(stderr,
                        "[Test] FAIL: a %s asked strength 0.5, noise 0.5 switches %d (step %d) and blends %d (%d of %d "
                        "steps), want %d\n",
                        task, switched, st.cover_steps, blended, st.num_steps, steps, info.cover_knobs);
                rc = 1;
            }
        }
        // A cover whose text encode made no second encoding -- the two
        // decisions disagreeing -- does not switch to silence: the steps
        // after a switch would run on the cover's encoding (#1187).
        SynthState st{};
        st.Oc     = Oc;
        st.ctx_ch = ctx_ch;
        st.T      = T;
        ace_synth_task_info("cover", &st.task);
        request_init(&st.rr);
        st.rr.audio_cover_strength = 0.5f;
        st.num_steps               = steps;
        st.need_enc_switch         = false;
        if (ops_build_context_silence(&fake, 1, st) != -1 || !cover_switches_context(st) || st.cover_steps != -1 ||
            !st.context_silence.empty() || st.failure != AceSynthFailure::other || !st.failed) {
            fprintf(stderr, "[Test] FAIL: a cover with no second encode switched at step %d, or did not fail\n",
                    st.cover_steps);
            rc = 1;
        }
        // Nor does a cover-knob run that would splice its source (#1187):
        // the switch rule leans on none doing so, failed before its encode,
        // so the fake context's store is never asked.
        SynthState sp{};
        ace_synth_task_info("cover", &sp.task);
        request_init(&sp.rr);
        sp.instruction_str = "a test's instruction";
        sp.is_lego_region  = true;
        AceRequest sp_req  = sp.rr;
        if (ops_encode_text(&fake, &sp_req, 1, sp) != -1 || sp.failure != AceSynthFailure::other || !sp.failed) {
            fprintf(stderr, "[Test] FAIL: a cover-knob run that splices its source was encoded\n");
            rc = 1;
        }
        // And a cover-knob run without its source's context is failed as
        // that where the context is built (#1187).
        SynthState nc{};
        nc.Oc     = Oc;
        nc.ctx_ch = ctx_ch;
        nc.T      = T;
        ace_synth_task_info("cover", &nc.task);
        request_init(&nc.rr);
        nc.use_source_context = false;
        AceRequest nc_req     = nc.rr;
        if (ops_build_context(&fake, &nc_req, 1, nc) != -1 || nc.failure != AceSynthFailure::other || !nc.failed ||
            !strstr(nc.failed, "source's context")) {
            fprintf(stderr, "[Test] FAIL: a cover-knob run without its source's context built one\n");
            rc = 1;
        }
    }
    if (rc == 0) {
        fprintf(stderr, "[Test] scenario 13 PASS\n");
    }
    return rc;
}

static int scenario_failed_encodes(const char * text_enc_path, const char * dit_path, const char * vae_path) {
    fprintf(stderr, "[Test] scenario 11: a failed run's encodes, by NULL\n");
    // NEVER: the runs load each module once.
    ModelStore *   s = store_create(EVICT_NEVER);
    AceSynthParams p;
    ace_synth_default_params(&p);
    p.text_encoder_path = text_enc_path;
    p.dit_path          = dit_path;
    p.vae_path          = vae_path;
    AceSynth * synth    = ace_synth_load(s, &p);
    if (!synth) {
        fprintf(stderr, "[Test] FAIL: ace_synth_load\n");
        store_free(s);
        return 1;
    }
    // Two seconds of two different tones, interleaved stereo at 48 kHz.
    const int          seconds = 2, n = seconds * ACE_SAMPLE_RATE;
    std::vector<float> source((size_t) n * 2), reference((size_t) n * 2);
    for (int i = 0; i < n; i++) {
        source[(size_t) i * 2] = source[(size_t) i * 2 + 1] =
            0.3f * sinf(2.0f * 3.14159265f * 220.0f * (float) i / (float) ACE_SAMPLE_RATE);
        reference[(size_t) i * 2] = reference[(size_t) i * 2 + 1] =
            0.3f * sinf(2.0f * 3.14159265f * 523.0f * (float) i / (float) ACE_SAMPLE_RATE);
    }
    AceProgress cancel;
    int         dit_polls = 0;
    cancel.fn             = cancel_at_dit;
    cancel.data           = &dit_polls;
    // run TASK [SOURCE] [REFERENCE] KEPT [REGION] [POLLS] [SOURCE LATENTS]:
    // the run, failed, and what it kept -- by the cancel at its DiT's first
    // poll (POLLS 1), or before its DiT (POLLS 0). REGION gives a repaint, or
    // a lego, a region; SOURCE LATENTS gives the source as latents. What the
    // call said of a refusal before its job is last_refusal (#1160).
    AceSynthBatchRefusal  last_refusal{ -7, "unset" };
    // The tasks whose runs reached their DiT, each held to what its own
    // function builds, and whether one was not (#1091).
    std::set<std::string> ran_tasks;
    int                   rc_task = 0;
    auto run = [&](const char * task, const float * src, const float * ref, AceSynthEncodes & kept, bool region = false,
                   int want_polls = 1, const std::vector<float> * src_latents = nullptr, float region_start = 0.5f,
                   float region_end = 1.5f, int src_len = 0, float cover_strength = 1.0f, float cover_noise = 0.0f) {
        AceRequest r;
        request_init(&r);
        r.caption   = "a short test";
        r.duration  = (float) seconds;
        r.seed      = 1;
        r.task_type = task;
        r.audio_cover_strength = cover_strength;
        r.cover_noise_strength = cover_noise;
        if (region) {
            r.repainting_start = region_start;
            r.repainting_end   = region_end;
        }
        const int     polls = dit_polls;
        AceSynthJob * job = ace_synth_job_run_dit(synth, &r, src, src ? (src_len ? src_len : n) : 0,
                                                  src_latents ? src_latents->data() : NULL,
                                                  src_latents ? (int) (src_latents->size() / 64) : 0, ref, ref ? n : 0,
                                                  NULL, 0, 1, cancel, &kept, &last_refusal);
        if (job) {
            ace_synth_job_free(job);
            return false;
        }
        // A run that reached its DiT ran its task's own function: what it
        // built is the task's, not another row's (#1091).
        if (want_polls > 0 && dit_polls == polls + want_polls) {
            const AceTestTaskRecord built = ace_test_last_task();
            const AceTestTaskRecord want  = task_builds(task);
            if (want.instruction.empty() || built.instruction != want.instruction ||
                built.fsq_roundtrip != want.fsq_roundtrip) {
                fprintf(stderr, "[Test] FAIL: a %s ran '%s' (FSQ roundtrip %d), want '%s' (%d)\n", task,
                        built.instruction.c_str(), built.fsq_roundtrip, want.instruction.c_str(), want.fsq_roundtrip);
                rc_task = 1;
            }
            ran_tasks.insert(task);
        }
        return dit_polls == polls + want_polls;
    };
    int             rc      = 0;
    const size_t    frames  = (size_t) seconds * 25;
    const int       ignores = ace_test_source_ignores();
    AceSynthEncodes cover, text, repaint, nofsq;
    // Each run cancelled at its DiT says so: a cancel, not another failure
    // and not a refusal -- the one kind a caller answers as the user's own
    // stop (cadenza-audio #1092).
    auto            said_cancel = [&] {
        return last_refusal.request == -1 && !last_refusal.reason &&
               last_refusal.failure == AceSynthFailure::cancelled && last_refusal.failed;
    };
    if (!run("cover", source.data(), NULL, cover) || !said_cancel() ||
        !run("text2music", NULL, reference.data(), text) || !said_cancel() ||
        !run("repaint", source.data(), NULL, repaint, true) || !said_cancel() ||
        !run("cover-nofsq", source.data(), NULL, nofsq) || !said_cancel()) {
        fprintf(stderr,
                "[Test] FAIL: a run returned a job, failed before its DiT's first poll, or did not say it was "
                "cancelled (failure %d: %s)\n",
                (int) last_refusal.failure, last_refusal.failed ? last_refusal.failed : "none said");
        rc = 1;
    }
    // A run cancelled at its DiT was not refused: the call says none (#1160).
    if (last_refusal.request != -1 || last_refusal.reason) {
        fprintf(stderr, "[Test] FAIL: a cancelled run said it was refused: request %d (%s)\n", last_refusal.request,
                last_refusal.reason ? last_refusal.reason : "no reason");
        rc = 1;
    }
    // A text2music asked a duration past a run's most frames is refused
    // before its job -- by the batch rule run_task asks, as ops_resolve_T
    // would after -- with the run's length reason, not as the pipeline
    // failing (#1193).
    {
        AceRequest r;
        request_init(&r);
        r.caption   = "a short test";
        r.duration  = latent_frames_sec(ACE_MAX_LATENT_FRAMES) + 60.0f;
        r.seed      = 1;
        r.task_type = "text2music";
        AceSynthBatchRefusal why;
        const int            before = ace_test_batch_refusals();
        AceSynthJob * job = ace_synth_job_run_dit(synth, &r, NULL, 0, NULL, 0, NULL, 0, NULL, 0, 1, {}, nullptr, &why);
        if (job || ace_test_batch_refusals() != before + 1 || why.request != -1 || !why.reason ||
            strcmp(why.reason, kAceRefusalLengthTooLong)) {
            fprintf(stderr, "[Test] FAIL: a text2music of %.0f s was not refused for its length (%s)\n", r.duration,
                    why.reason ? why.reason : "no reason");
            rc = 1;
        }
        if (job) {
            ace_synth_job_free(job);
        }
    }
    // The run's own length refusal, which the batch rule keeps every request
    // from today, names the take whose codes set the length: held to a test
    // most below a run's real one, two takes of 4 and 8 codes (20 and 40
    // frames) against 30 are refused by the second, the longest (#1193).
    {
        AceRequest two[2];
        for (AceRequest & r : two) {
            request_init(&r);
            r.caption   = "a short test";
            r.seed      = 1;
            r.task_type = "text2music";
        }
        two[0].audio_codes = "1,1,1,1";
        two[1].audio_codes = "1,1,1,1,1,1,1,1";
        ace_test_set_run_length_most(30);
        AceSynthBatchRefusal why;
        AceSynthJob * job = ace_synth_job_run_dit(synth, two, NULL, 0, NULL, 0, NULL, 0, NULL, 0, 2, {}, nullptr, &why);
        ace_test_set_run_length_most(0);
        if (job || why.request != 1 || !why.reason || strcmp(why.reason, kAceRefusalLengthTooLong)) {
            fprintf(stderr, "[Test] FAIL: a length its codes set was not named by their take (%d: %s)\n",
                    why.request, why.reason ? why.reason : "no reason");
            rc = 1;
        }
        if (job) {
            ace_synth_job_free(job);
        }
    }
    // A run given its reference as latents reads three segments of them
    // (cadenza-audio #1173): a long one cropped to them, a short one repeated
    // to them (#1180), none the silence latent's first 750 frames, as
    // upstream's (#1180) -- seen through the test hook,
    // since a run given latents hands none back. Cancelled at its DiT's first
    // poll, after the timbre encode.
    {
        const int read = ACE_TIMBRE_SEGMENTS * ACE_TIMBRE_SEGMENT_FRAMES;
        struct Case {
            int frames, want;
            int heads[3];
        };

        // Frame i holds i, so each segment's first frame is read off its
        // first float: 3000 frames, thirds of 1000, each 250 centred, 375
        // in; 100 frames repeated to 800, thirds of 266, 266 and 268, the
        // segments at 8, 274 and 541 of the repeat, the reference's 8, 74, 41.
        float silence_heads[3] = { NAN, NAN, NAN };
        for (const Case & c : { Case{ 4 * read, read, { 375, 1375, 2375 } }, Case{ 100, read, { 8, 74, 41 } },
                                Case{ 0, ACE_TIMBRE_SILENCE_FRAMES, { -1, -1, -1 } } }) {
            const int  ref_frames = c.frames, want = c.want;
            AceRequest r;
            request_init(&r);
            r.caption   = "a short test";
            r.duration  = (float) seconds;
            r.seed      = 1;
            r.task_type = "text2music";
            std::vector<float> lat((size_t) ref_frames * 64);
            for (int i = 0; i < ref_frames; i++) {
                std::fill(lat.begin() + (size_t) i * 64, lat.begin() + (size_t) (i + 1) * 64, (float) i);
            }
            AceSynthBatchRefusal why;
            const int            polls = dit_polls;
            AceSynthJob *        job =
                ace_synth_job_run_dit(synth, &r, NULL, 0, NULL, 0, NULL, 0, ref_frames ? lat.data() : NULL, ref_frames,
                                      1, cancel, nullptr, &why);
            if (job) {
                ace_synth_job_free(job);
            }
            if (dit_polls != polls + 1 || ace_test_last_timbre_frames() != want) {
                fprintf(stderr,
                        "[Test] FAIL: ref_latents of %d ref_frames read %d timbre ref_frames, want %d (%d polls)\n",
                        ref_frames, ace_test_last_timbre_frames(), want, dit_polls - polls);
                rc = 1;
            }
            // None: the silence latent's 750 frames, every segment's first
            // float a number -- kept, for the silent reference below.
            for (int k = 0; !ref_frames && k < 3; k++) {
                silence_heads[k] = ace_test_last_timbre_segment_head(k);
                if (!std::isfinite(silence_heads[k])) {
                    fprintf(stderr, "[Test] FAIL: no reference read no silence frame for segment %d\n", k);
                    rc = 1;
                }
            }
            for (int k = 0; ref_frames && k < 3; k++) {
                if (ace_test_last_timbre_segment_head(k) != (float) c.heads[k]) {
                    fprintf(stderr,
                            "[Test] FAIL: ref_latents of %d ref_frames: segment %d starts at frame %.0f, want %d\n",
                            ref_frames, k, ace_test_last_timbre_segment_head(k), c.heads[k]);
                    rc = 1;
                }
            }
        }
        // A reference of silence is none (#1180, upstream's is_silence): its
        // encode is skipped, and it reads the same 750 silence frames.
        {
            AceRequest r;
            request_init(&r);
            r.caption   = "a short test";
            r.duration  = (float) seconds;
            r.seed      = 1;
            r.task_type = "text2music";
            const int            len = 5 * ACE_SAMPLE_RATE;
            std::vector<float>   quiet((size_t) len * ACE_AUDIO_CHANNELS, 0.0f);
            AceSynthBatchRefusal why;
            const int            polls = dit_polls;
            AceSynthJob * job = ace_synth_job_run_dit(synth, &r, NULL, 0, NULL, 0, quiet.data(), len, NULL, 0, 1,
                                                      cancel, nullptr, &why);
            if (job) {
                ace_synth_job_free(job);
            }
            bool same = ace_test_last_timbre_frames() == ACE_TIMBRE_SILENCE_FRAMES;
            for (int k = 0; k < 3; k++) {
                same = same && ace_test_last_timbre_segment_head(k) == silence_heads[k];
            }
            if (dit_polls != polls + 1 || !same) {
                fprintf(stderr, "[Test] FAIL: a silent ref_audio read %d timbre frames, not no reference's %d\n",
                        ace_test_last_timbre_frames(), ACE_TIMBRE_SILENCE_FRAMES);
                rc = 1;
            }
        }
    }
    // Nor a call of no request: refused for its arguments, said as that.
    {
        AceRequest           r;
        AceSynthBatchRefusal why;
        request_init(&r);
        if (ace_synth_job_run_dit(synth, &r, NULL, 0, NULL, 0, NULL, 0, NULL, 0, 0, {}, nullptr, &why) ||
            why.request != -1 || !why.reason || !strstr(why.reason, "1..9 requests")) {
            fprintf(stderr, "[Test] FAIL: a run of 0 requests was not refused for its arguments (%s)\n",
                    why.reason ? why.reason : "no reason");
            rc = 1;
        }
    }
    // A decode that fails says why, as a run does (cadenza-audio #1286): a
    // cancel as cancelled, a take that is not the job's as other, a decoder
    // the store could not give as model_unavailable, a lone take's decode
    // that made no audio as other -- never a success with none -- and never
    // as a refusal; a decode that runs after them leaves its failure unset.
    // A batch's take that made none fails the batch's decode, as a lone
    // take's does.
    {
        AceRequest r;
        request_init(&r);
        r.caption         = "a short test";
        r.duration        = (float) seconds;
        r.seed            = 1;
        r.inference_steps = 2;
        r.task_type       = "text2music";
        AceSynthJob * job = ace_synth_job_run_dit(synth, &r, NULL, 0, NULL, 0, NULL, 0, NULL, 0, 1);
        if (!job) {
            fprintf(stderr, "[Test] FAIL: the decode's text2music did not run\n");
            rc = 1;
        } else {
            AceProgress at_decode;
            at_decode.fn   = cancel_at_decode;
            at_decode.data = nullptr;
            auto said      = [&](const char * what, int got, int want_rc, AceSynthFailure want,
                                 const AceSynthBatchRefusal & failed) {
                if ((got == 0) != (want_rc == 0) || failed.failure != want || failed.reason ||
                    (want != AceSynthFailure::none) != (failed.failed != nullptr)) {
                    fprintf(stderr, "[Test] FAIL: %s returned %d, said %d (%s)\n", what, got, (int) failed.failure,
                            failed.failed ? failed.failed : "nothing");
                    rc = 1;
                }
            };
            AceAudio             out{};
            AceSynthBatchRefusal failed{ -7, "unset" };
            said("a cancelled decode", ace_synth_job_run_vae_take(synth, job, 0, &out, at_decode, &failed), -1,
                 AceSynthFailure::cancelled, failed);
            ace_audio_free(&out);
            said("a decode of a take not the job's", ace_synth_job_run_vae_take(synth, job, 1, &out, {}, &failed), -1,
                 AceSynthFailure::other, failed);
            // The store's hook fails the decoder's require, and only it: the
            // count says it fired there (cadenza-audio #1089).
            const int dec_failed = store_test_requires_failed(MODEL_VAE_DEC);
            store_test_fail_next_require(MODEL_VAE_DEC, true);
            said("a decode with no decoder", ace_synth_job_run_vae_take(synth, job, 0, &out, {}, &failed), -1,
                 AceSynthFailure::model_unavailable, failed);
            store_test_fail_next_require(MODEL_VAE_DEC, false);
            if (failed.failed && strcmp(failed.failed, kAceVaeDecoderUnavailable)) {
                fprintf(stderr, "[Test] FAIL: a decode with no decoder said '%s'\n", failed.failed);
                rc = 1;
            }
            if (store_test_requires_failed(MODEL_VAE_DEC) != dec_failed + 1) {
                fprintf(stderr, "[Test] FAIL: the decoder's require hook fired %d times, want once\n",
                        store_test_requires_failed(MODEL_VAE_DEC) - dec_failed);
                rc = 1;
            }
            ace_test_fail_next_vae_decode(true);
            said("a lone take's decode that made nothing", ace_synth_job_run_vae_take(synth, job, 0, &out, {}, &failed),
                 -1, AceSynthFailure::other, failed);
            if (out.samples || (failed.failed && strcmp(failed.failed, kAceVaeDecodeFailed))) {
                fprintf(stderr, "[Test] FAIL: a lone take's failed decode gave audio, or said '%s'\n",
                        failed.failed ? failed.failed : "nothing");
                rc = 1;
            }
            ace_audio_free(&out);
            ace_test_fail_next_vae_decode(true);
            said("a batch whose take made nothing", ace_synth_job_run_vae(synth, job, &out, {}, &failed), -1,
                 AceSynthFailure::other, failed);
            ace_test_fail_next_vae_decode(false);
            if (out.samples || (failed.failed && strcmp(failed.failed, kAceVaeDecodeFailed))) {
                fprintf(stderr, "[Test] FAIL: a batch's take that made nothing gave audio, or said '%s'\n",
                        failed.failed ? failed.failed : "nothing");
                rc = 1;
            }
            ace_audio_free(&out);
            said("a decode after them", ace_synth_job_run_vae_take(synth, job, 0, &out, {}, &failed), 0,
                 AceSynthFailure::none, failed);
            ace_audio_free(&out);
            ace_synth_job_free(job);
        }
    }
    auto near = [&](const std::vector<float> & v) {
        const size_t got = v.size() / 64;
        return v.size() % 64 == 0 && got + 2 >= frames && got <= frames + 2;
    };
    if (!near(cover.src_latents) || !cover.ref_latents.empty()) {
        fprintf(stderr,
                "[Test] FAIL: a cancelled cover kept %zu source and %zu reference values, want ~%zu frames "
                "of source and none of a reference it was not given\n",
                cover.src_latents.size(), cover.ref_latents.size(), frames);
        rc = 1;
    }
    // The 2 s reference is repeated to 30 s before its encode, as upstream
    // repeats a short one (#1172): 750 frames of it, not the 50 of its own.
    const size_t reference_frames = 3 * ACE_TIMBRE_SEGMENT_FRAMES;
    if (!text.src_latents.empty() || text.ref_latents.size() != reference_frames * 64) {
        fprintf(stderr,
                "[Test] FAIL: a cancelled text2music with a reference kept %zu source and %zu reference "
                "values, want the reference's only (%zu frames)\n",
                text.src_latents.size(), text.ref_latents.size(), reference_frames);
        rc = 1;
    }
    // A reference past 30 s is cropped before its encode (#1147): 32 s of it
    // given as audio, the run encodes -- and hands back -- upstream's three
    // 10 s segments, 750 frames, not the 800 of the whole.
    {
        const int          long_n = 32 * ACE_SAMPLE_RATE;
        std::vector<float> long_ref((size_t) long_n * 2);
        for (int i = 0; i < long_n; i++) {
            long_ref[(size_t) i * 2] = long_ref[(size_t) i * 2 + 1] =
                0.3f * sinf(2.0f * 3.14159265f * 330.0f * (float) i / (float) ACE_SAMPLE_RATE);
        }
        AceRequest r;
        request_init(&r);
        r.caption   = "a short test";
        r.duration  = (float) seconds;
        r.seed      = 1;
        r.task_type = "text2music";
        AceSynthEncodes kept;
        const int       polls = dit_polls;
        AceSynthJob *   job =
            ace_synth_job_run_dit(synth, &r, NULL, 0, NULL, 0, long_ref.data(), long_n, NULL, 0, 1, cancel, &kept);
        if (job) {
            ace_synth_job_free(job);
        }
        const size_t got = kept.ref_latents.size() / 64, want = 3 * ACE_TIMBRE_SEGMENT_FRAMES;
        // Exactly: 3 x 480000 samples are 750 whole frames.
        if (job || dit_polls != polls + 1 || kept.ref_latents.size() % 64 || got != want) {
            fprintf(stderr, "[Test] FAIL: a text2music given 32 s of reference encoded %zu frames of it, want %zu\n",
                    got, want);
            rc = 1;
        }
    }
    if (!repaint.src_latents.empty()) {
        fprintf(stderr, "[Test] FAIL: a cancelled repaint kept %zu source values; it reads its source again\n",
                repaint.src_latents.size());
        rc = 1;
    }
    if (nofsq.src_latents != cover.src_latents) {
        fprintf(stderr,
                "[Test] FAIL: a cancelled cover kept another encode than a cover-nofsq: the FSQ roundtrip's "
                "latents, not the clean ones?\n");
        rc = 1;
    }
    // A lego region splices its source after the decode, as a repaint does:
    // it hands out none (cadenza-audio #1056).
    AceSynthEncodes lego;
    if (!run("lego", source.data(), NULL, lego, true)) {
        fprintf(stderr, "[Test] FAIL: a lego region returned a job, or failed before its DiT's first poll\n");
        rc = 1;
    } else if (!lego.src_latents.empty()) {
        fprintf(stderr, "[Test] FAIL: a cancelled lego region kept %zu source values; it reads its source again\n",
                lego.src_latents.size());
        rc = 1;
    }
    // A whole-song lego (no region) does not splice: it hands out its clean
    // source encode, as a cover does.
    AceSynthEncodes whole;
    if (!run("lego", source.data(), NULL, whole)) {
        fprintf(stderr, "[Test] FAIL: a whole-song lego returned a job, or failed before its DiT's first poll\n");
        rc = 1;
    } else if (whole.src_latents != cover.src_latents) {
        fprintf(stderr,
                "[Test] FAIL: a cancelled whole-song lego kept %zu source values, not its clean encode (the "
                "cover's, %zu)\n",
                whole.src_latents.size(), cover.src_latents.size());
        rc = 1;
    }
    // A region that ends at or before its start once its -1 end is read is
    // refused before its pad and its source's encode, by a repaint and a lego
    // alike: a start past the source's end with -1 (which reads as the
    // source's end) (cadenza-audio #1134). An inverted repaint of its own
    // needs no source to be refused: the batch rule refuses it before its
    // job, so the run's check never counts it (#1193).
    {
        struct Case {
            const char * task;
            float        rs, re;
        };

        for (const Case & c : {
                 Case{ "repaint", (float) seconds + 1.0f, -1.0f },
                 Case{ "lego",    (float) seconds + 1.0f, -1.0f }
        }) {
            AceSynthEncodes empty;
            const int       before = ace_test_region_empty();
            if (!run(c.task, source.data(), NULL, empty, true, 0, nullptr, c.rs, c.re) ||
                ace_test_region_empty() != before + 1 || !empty.src_latents.empty() || !last_refusal.reason ||
                strcmp(last_refusal.reason, kAceRefusalRegionEmpty) || last_refusal.request != -1) {
                fprintf(stderr, "[Test] FAIL: the %s from %.1f s to %.1f s was not refused before its encode\n", c.task,
                        c.rs, c.re);
                rc = 1;
            }
        }
        AceSynthEncodes empty;
        const int       before = ace_test_region_empty();
        if (!run("repaint", source.data(), NULL, empty, true, 0, nullptr, 1.5f, 0.5f) ||
            ace_test_region_empty() != before || last_refusal.request != 0 || !last_refusal.reason ||
            strcmp(last_refusal.reason, kAceRefusalRegionEmpty)) {
            fprintf(stderr, "[Test] FAIL: an inverted repaint was not refused by the batch rule, before its job\n");
            rc = 1;
        }
    }
    // run_task refuses a batch the engine's batch rule refuses, before its
    // job or any encode: a cover and a text2music in one batch, which ran as
    // a cover, and a text2music of whitespace for its caption (#1123).
    {
        for (const bool mixed : { true, false }) {
            AceRequest reqs[2];
            for (AceRequest & r : reqs) {
                request_init(&r);
                r.caption  = "a short test";
                r.duration = (float) seconds;
                r.seed     = 1;
            }
            reqs[0].task_type = mixed ? "cover" : "text2music";
            reqs[1].task_type = "text2music";
            if (!mixed) {
                reqs[1].caption = "   ";
            }
            const int       before = ace_test_batch_refusals();
            const int       polls  = dit_polls;
            AceSynthEncodes kept;
            AceSynthJob *   job =
                ace_synth_job_run_dit(synth, reqs, source.data(), n, NULL, 0, NULL, 0, NULL, 0, 2, cancel, &kept);
            if (job) {
                ace_synth_job_free(job);
            }
            if (job || ace_test_batch_refusals() != before + 1 || dit_polls != polls || !kept.src_latents.empty()) {
                fprintf(stderr, "[Test] FAIL: %s was not refused before its run\n",
                        mixed ? "a cover and a text2music in one batch" : "a text2music of whitespace");
                rc = 1;
            }
        }
    }
    // A lego whose own end is at or before its start asks no region a lego
    // can run: it runs the whole song, warned of -- not refused as a
    // repaint's would be -- handing out its clean encode (#1134).
    {
        AceSynthEncodes inverted;
        const int       before = ace_test_region_empty();
        if (!run("lego", source.data(), NULL, inverted, true, 1, nullptr, 1.5f, 0.5f) ||
            ace_test_region_empty() != before || inverted.src_latents != cover.src_latents) {
            fprintf(stderr, "[Test] FAIL: an inverted lego did not run the whole song, handing out its encode\n");
            rc = 1;
        }
    }
    // A lego from 0.5 s with the -1 end is a region to the source's end, as a
    // repaint's: it splices, so it hands out none (#1134). (The whole-song
    // lego above is the defaults, 0 and -1: no region.)
    {
        AceSynthEncodes to_end;
        if (!run("lego", source.data(), NULL, to_end, true, 1, nullptr, 0.5f, -1.0f)) {
            fprintf(stderr, "[Test] FAIL: a lego from 0.5 s to the end returned a job, or failed before its DiT\n");
            rc = 1;
        } else if (!to_end.src_latents.empty()) {
            fprintf(stderr,
                    "[Test] FAIL: a lego from 0.5 s to the end kept %zu source values: it ran the whole song, not "
                    "the region\n",
                    to_end.src_latents.size());
            rc = 1;
        }
    }
    // An extract and a complete, which work from their source but do not
    // splice it, hand out their clean encode too -- the two tasks only this
    // scenario sends through the dispatch table (#1057).
    for (const char * task : { "extract", "complete" }) {
        AceSynthEncodes stem;
        if (!run(task, source.data(), NULL, stem)) {
            fprintf(stderr, "[Test] FAIL: a %s returned a job, or failed before its DiT's first poll\n", task);
            rc = 1;
        } else if (stem.src_latents != cover.src_latents) {
            fprintf(stderr,
                    "[Test] FAIL: a cancelled %s kept %zu source values, not its clean encode (the cover's, %zu)\n",
                    task, stem.src_latents.size(), cover.src_latents.size());
            rc = 1;
        }
    }
    // Every task the table says needs a source refuses a run given none,
    // by the table's refusal -- not by a failure further in, which a
    // sourceless task also reaches: its reason, said by the table alone, and
    // no failure (#1092) -- with nothing handed out: the table's
    // needs_source column, row by row (#1057).
    for (const char * task : { "cover", "cover-nofsq", "repaint", "lego", "extract", "complete" }) {
        AceSynthEncodes none;
        if (!run(task, NULL, NULL, none, false, 0) || !none.src_latents.empty() || !none.ref_latents.empty() ||
            last_refusal.request != -1 || !last_refusal.reason ||
            std::string_view(last_refusal.reason) != kAceRefusalSourceRequired ||
            last_refusal.failure != AceSynthFailure::none || last_refusal.failed) {
            fprintf(stderr, "[Test] FAIL: a %s given no source was not refused by the task table\n", task);
            rc = 1;
        }
    }
    // A region reaching past the source's end by less than a frame has that
    // frame, the pad rounded up to it -- latents and audio both -- and runs
    // to its DiT, not refused as covering none (#1138). The source is 2 s,
    // 50 whole frames.
    {
        AceSynthEncodes past_latents, past_audio;
        if (cover.src_latents.empty() ||
            !run("repaint", NULL, NULL, past_latents, true, 1, &cover.src_latents, 2.0f, 2.01f)) {
            fprintf(stderr, "[Test] FAIL: a latent repaint 2.00..2.01s, past a 2 s source, did not reach its DiT\n");
            rc = 1;
        }
        if (!run("repaint", source.data(), NULL, past_audio, true, 1, nullptr, 2.0f, 2.03f)) {
            fprintf(stderr, "[Test] FAIL: an audio repaint 2.00..2.03s, past a 2 s source, did not reach its DiT\n");
            rc = 1;
        }
        // And before it: a 0.01 s outpaint of latents, a pad the nearest frame
        // would make none, is padded a frame, not refused as covering none.
        AceSynthEncodes before;
        if (!run("repaint", NULL, NULL, before, true, 1, &cover.src_latents, -0.01f, -1.0f)) {
            fprintf(stderr, "[Test] FAIL: a latent repaint -0.01s before a 2 s source did not reach its DiT\n");
            rc = 1;
        }
        // A source whose end falls inside a frame -- 1.53 s, 38.25 frames, the
        // tone cut short; 38 whole frames, already patch-aligned -- repainted
        // from 1.52 s to its end has its last frame, the pad run on to it,
        // not a region of none refused.
        AceSynthEncodes to_end;
        if (!run("repaint", source.data(), NULL, to_end, true, 1, nullptr, 1.52f, -1.0f, 73440)) {
            fprintf(stderr,
                    "[Test] FAIL: an audio repaint 1.52s to the end of a 1.53 s source did not reach its DiT\n");
            rc = 1;
        }
    }
    // A repaint whose region covers no latent frame -- an outpaint of latents
    // within the frame slack of none, so nothing padded -- is refused before
    // its DiT, not run to give back its source unsaid (cadenza-audio #1129).
    // Refused before its encodes, by the check where its source is padded --
    // not ops_build_context's after the text encode -- a repaint's and a lego
    // region's alike: also a region within the slack of none at the source's
    // end, which pads nothing; and as audio. No encode pass is reached: not
    // the source's, nor the text's after it (#1137); nor is the source copied
    // for its pad, a latent one or the audio's (#1282).
    {
        struct Case {
            const char * task;
            float        rs, re;
            bool         latents;
        };

        for (const Case & c : {
                 Case{ "repaint", -0.0001f,        -1.0f,                     true  },
                 Case{ "repaint", (float) seconds, (float) seconds + 0.0001f, true  },
                 Case{ "lego",    (float) seconds, (float) seconds + 0.0001f, true  },
                 Case{ "repaint", (float) seconds, (float) seconds + 0.0001f, false },
                 // Past the source, so padded: twelve frames of pad, the
                 // region at the twelfth's end (#1282).
                 Case{ "repaint", seconds + 0.48f, seconds + 0.4801f, true  }
        }) {
            AceSynthEncodes none;
            const int       before = ace_test_region_no_frame(), passes = ace_test_encode_passes(),
                      pads = ace_test_region_pads();
            if (cover.src_latents.empty() ||
                !run(c.task, c.latents ? NULL : source.data(), NULL, none, true, 0,
                     c.latents ? &cover.src_latents : nullptr, c.rs, c.re) ||
                !none.src_latents.empty() || !none.ref_latents.empty() || !last_refusal.reason ||
                strcmp(last_refusal.reason, kAceRefusalRegionNoFrame) || ace_test_region_no_frame() != before + 1 ||
                ace_test_encode_passes() != passes || ace_test_region_pads() != pads) {
                fprintf(stderr,
                        "[Test] FAIL: the %s from %.4f s to %.4f s (%s), of no frame, was not refused before its "
                        "pad and its encodes\n",
                        c.task, c.rs, c.re, c.latents ? "latents" : "audio");
                rc = 1;
            }
        }
    }
    // take TASK SOURCE LEN LATENTS START END OUT: a region run to its end and
    // decoded, two steps, into OUT (planar; ace_audio_free). False for a run
    // or a decode that failed.
    auto take = [&](const char * task, const float * src, int src_len, const std::vector<float> * lat, float rs,
                    float re, AceAudio & out) {
        AceRequest r;
        request_init(&r);
        r.caption          = "a short test";
        r.duration         = (float) seconds;
        r.seed             = 1;
        r.inference_steps  = 2;
        r.task_type        = task;
        r.repainting_start = rs;
        r.repainting_end   = re;
        out                = AceAudio{ nullptr, 0, 0 };
        AceSynthJob * job  = ace_synth_job_run_dit(synth, &r, src, src ? src_len : 0, lat ? lat->data() : NULL,
                                                   lat ? (int) (lat->size() / 64) : 0, NULL, 0, NULL, 0, 1);
        if (!job) {
            return false;
        }
        const int vae = ace_synth_job_run_vae(synth, job, &out);
        ace_synth_job_free(job);
        return vae == 0 && out.samples && out.n_samples > 0;
    };
    // Whether a take's samples in [from, to) are its source's, exactly: a
    // region spliced back from its source as audio keeps it bit for bit.
    auto keeps_source = [&](const AceAudio & a, int from, int to, const std::vector<float> & src = {}) {
        const std::vector<float> & from_src = src.empty() ? source : src;
        for (int ch = 0; ch < 2; ch++) {
            for (int si = from; si < to && si < a.n_samples && (size_t) si * 2 + ch < from_src.size(); si++) {
                if (a.samples[(size_t) ch * a.n_samples + si] != from_src[(size_t) si * 2 + ch]) {
                    return false;
                }
            }
        }
        return true;
    };
    // An audio repaint's take is its source's length in samples, not its
    // whole frames': a 2.03 s source (50.75 frames) gives 2.03 s takes, a
    // region inside it and one to its end alike -- not 2.00 s, the part frame
    // dropped, nor 2.04 s, the pad's run-on kept (cadenza-audio #1142). The
    // region to its end is generated to it: its last 30 ms not the source's.
    {
        // Its own 2.03 s of the source's tone.
        const int          len = ACE_SAMPLE_RATE * 203 / 100;
        std::vector<float> longer((size_t) len * 2);
        for (int i = 0; i < len; i++) {
            longer[(size_t) i * 2] = longer[(size_t) i * 2 + 1] =
                0.3f * sinf(2.0f * 3.14159265f * 220.0f * (float) i / (float) ACE_SAMPLE_RATE);
        }
        for (const float re : { 1.5f, -1.0f }) {
            AceAudio a;
            if (!take("repaint", longer.data(), len, nullptr, 1.0f, re, a) || a.n_samples != len ||
                !keeps_source(a, 0, ACE_SAMPLE_RATE, longer) ||
                (re > 0.0f && !keeps_source(a, (int) (re * ACE_SAMPLE_RATE), len, longer)) ||
                (re < 0.0f && keeps_source(a, ACE_SAMPLE_RATE * 2, len, longer))) {
                fprintf(stderr, "[Test] FAIL: a repaint of a 2.03 s source from 1.0 s to %.1f s gave %d samples, "
                                "want %d, its source kept outside the region and the region generated to its end\n",
                        re, a.n_samples, len);
                rc = 1;
            }
            ace_audio_free(&a);
        }
    }
    // A lego region run to its end: the source kept outside the region, bit
    // for bit, and generated inside it -- so a lego that masked no frame, its
    // source given back, fails here, as no golden runs one (cadenza-audio
    // #1130, #1133).
    {
        AceAudio  a;
        const int s0 = ACE_SAMPLE_RATE / 2, s1 = ACE_SAMPLE_RATE * 3 / 2;
        float     moved = 0.0f;
        const bool ran  = take("lego", source.data(), n, nullptr, 0.5f, 1.5f, a);
        for (int si = s0; ran && si < s1 && si < a.n_samples; si++) {
            moved = std::max(moved, fabsf(a.samples[si] - source[(size_t) si * 2]));
        }
        if (!ran || a.n_samples != n || !keeps_source(a, 0, s0) || !keeps_source(a, s1, n) || moved < 1e-3f) {
            fprintf(stderr, "[Test] FAIL: a lego region 0.5..1.5 s ran %d, %d samples, its source kept outside "
                            "%d/%d, inside it moved %.5f\n",
                    ran, a.n_samples, ran && keeps_source(a, 0, s0), ran && keeps_source(a, s1, n), moved);
            rc = 1;
        }
        ace_audio_free(&a);
    }
    // A latent region ends at its own sample, not its last frame's end
    // (cadenza-audio #1140). 1.00..1.01 s and 1.00..1.04 s both generate frame
    // 25, the same frame with the same seed: so the takes differ only past
    // 1.01 s, where the first crossfades back to its source's decode. There
    // it is near a take of the source's frame 25 (a region elsewhere,
    // 0.00..0.04 s), and far from the generated; and before the region, and
    // a fade past its frame, the two are the same, sample for sample.
    if (!cover.src_latents.empty()) {
        AceAudio  a, b, c;
        const int end_s = 48480, frame_e = 49920, fade = 240;
        const bool ran = take("repaint", NULL, 0, &cover.src_latents, 1.00f, 1.01f, a) &&
                         take("repaint", NULL, 0, &cover.src_latents, 1.00f, 1.04f, b) &&
                         take("repaint", NULL, 0, &cover.src_latents, 0.00f, 0.04f, c) &&
                         a.n_samples == b.n_samples && a.n_samples == c.n_samples && a.n_samples > frame_e + 1000;
        float      to_src = 0.0f, gen_src = 0.0f, apart = 0.0f;
        for (int ch = 0; ran && ch < 2; ch++) {
            const size_t o = (size_t) ch * a.n_samples;
            for (int si = end_s; si < frame_e; si++) {
                to_src  = std::max(to_src, fabsf(a.samples[o + si] - c.samples[o + si]));
                gen_src = std::max(gen_src, fabsf(b.samples[o + si] - c.samples[o + si]));
            }
            for (int si = 0; si < a.n_samples; si++) {
                if (si < end_s - fade || si >= frame_e + fade) {
                    apart = std::max(apart, fabsf(a.samples[o + si] - b.samples[o + si]));
                }
            }
        }
        if (!ran || apart != 0.0f || gen_src < 1e-3f || to_src > 0.25f * gen_src) {
            fprintf(stderr,
                    "[Test] FAIL: a latent region 1.00..1.01 s ran %d: past its end %.5f from the source's "
                    "decode (generated: %.5f), %.5f from 1.00..1.04 s's take elsewhere\n",
                    ran, to_src, gen_src, apart);
            rc = 1;
        }
        ace_audio_free(&a);
        ace_audio_free(&b);
        ace_audio_free(&c);
    }
    {
        // Nor a region whose end is far past what a run holds: refused before
        // its pad is allocated -- gigabytes of one, for 1e10 s (#1139) -- by
        // the bound, not by a failure further in (#1144).
        for (const bool as_latents : { true, false }) {
            AceSynthEncodes far;
            const int       before = ace_test_source_too_long();
            if ((as_latents && cover.src_latents.empty()) ||
                !run("repaint", as_latents ? NULL : source.data(), NULL, far, true, 0,
                     as_latents ? &cover.src_latents : nullptr, 0.5f, 1e10f) ||
                ace_test_source_too_long() != before + 1) {
                fprintf(stderr, "[Test] FAIL: a %s repaint to 1e10 s returned a job, or reached its DiT\n",
                        as_latents ? "latent" : "audio");
                rc = 1;
            }
        }
        // And at the most: a latent outpaint to 600.04 s on the 2 s source pads
        // to 15001 frames, one past a run's most, and is refused (#1139).
        AceSynthEncodes past_most;
        const int       before_most = ace_test_source_too_long();
        if (cover.src_latents.empty() ||
            !run("repaint", NULL, NULL, past_most, true, 0, &cover.src_latents, 1.0f, 600.04f) ||
            ace_test_source_too_long() != before_most + 1) {
            fprintf(stderr, "[Test] FAIL: a latent outpaint to 15001 frames returned a job, or reached its DiT\n");
            rc = 1;
        }
        // A source past a run's most frames is refused before its encode, by
        // every task that works from one -- not by ops_resolve_T after the
        // encode, minutes of one for an hour's audio (cadenza-audio #1144).
        // Latents of 15001 frames, one past the most, for each task; and the
        // audio of as many whole frames for a cover, whose encode it skips.
        {
            const std::vector<float> long_latents((size_t) (ACE_MAX_LATENT_FRAMES + 1) * 64, 0.0f);

            // A lego both whole and over a region: the region one is padded
            // (by none, here) before the bound sees it.
            struct Case {
                const char * task;
                bool         region;
            };

            for (const Case & c : {
                     Case{ "cover",       false },
                     Case{ "cover-nofsq", false },
                     Case{ "repaint",     true  },
                     Case{ "lego",        false },
                     Case{ "lego",        true  },
                     Case{ "extract",     false },
                     Case{ "complete",    false }
            }) {
                AceSynthEncodes too_long;
                const int       before = ace_test_source_too_long();
                if (!run(c.task, NULL, NULL, too_long, c.region, 0, &long_latents) ||
                    ace_test_source_too_long() != before + 1 || !too_long.src_latents.empty() || !last_refusal.reason ||
                    strcmp(last_refusal.reason, kAceRefusalSourceTooLong)) {
                    fprintf(stderr,
                            "[Test] FAIL: the %s%s from latents of %d frames was not refused before its encode\n",
                            c.task, c.region ? " region" : "", ACE_MAX_LATENT_FRAMES + 1);
                    rc = 1;
                }
            }
            const int                long_len = (ACE_MAX_LATENT_FRAMES + 1) * ACE_LATENT_HOP;
            // Zeros, by calloc: never touched when the bound holds (its 230 MB
            // are not faulted in), and silence, not indeterminate floats, for
            // an encode that runs when it does not.
            const std::unique_ptr<float, decltype(&free)> long_audio(
                static_cast<float *>(calloc((size_t) long_len * 2, sizeof(float))), &free);
            AceSynthEncodes          too_long;
            const int                before = ace_test_source_too_long();
            if (!long_audio) {
                fprintf(stderr, "[Test] FAIL: could not allocate %d frames of audio for the over-long cover\n",
                        ACE_MAX_LATENT_FRAMES + 1);
                rc = 1;
            } else if (!run("cover", long_audio.get(), NULL, too_long, false, 0, nullptr, 0.5f, 1.5f, long_len) ||
                       ace_test_source_too_long() != before + 1 || !too_long.src_latents.empty()) {
                fprintf(stderr, "[Test] FAIL: a cover from audio of %d frames was not refused before its encode\n",
                        ACE_MAX_LATENT_FRAMES + 1);
                rc = 1;
            }
        }

        // Nor a region whose bound is no number -- a NaN, an infinity:
        // refused, not read as 0 s or padded without end -- before its pad
        // and its source's encode, by a repaint and a lego alike; a lego's
        // would else read as no region and run whole (#1144). The batch
        // rule, which run_task asks first, is the one check (#1159, #1150).
        struct Bounds {
            float        rs, re;
            const char * said;
        };

        const float inf = std::numeric_limits<float>::infinity();
        for (const char * task : { "repaint", "lego" }) {
            for (const Bounds & b : {
                     Bounds{ std::nanf(""), 1.0f,          "a NaN start"  },
                     Bounds{ 0.5f,          std::nanf(""), "a NaN end"    },
                     Bounds{ 0.5f,          inf,           "a +inf end"   },
                     Bounds{ 0.5f,          -inf,          "a -inf end"   },
                     Bounds{ -inf,          1.0f,          "a -inf start" },
                     Bounds{ inf,           1.0f,          "a +inf start" }
            }) {
                AceSynthEncodes bad_bound;
                const int       before = ace_test_batch_refusals();
                if (!run(task, source.data(), NULL, bad_bound, true, 0, nullptr, b.rs, b.re) ||
                    ace_test_batch_refusals() != before + 1 || !bad_bound.src_latents.empty() ||
                    last_refusal.request != 0 || !last_refusal.reason ||
                    strcmp(last_refusal.reason, kAceRefusalRegionNonfinite)) {
                    fprintf(stderr, "[Test] FAIL: the %s with %s was not refused before its encode\n", task, b.said);
                    rc = 1;
                }
            }
        }
    }
    // The cover knobs are a cover's alone (docs/ARCHITECTURE.md): a lego,
    // an extract, a complete and a repaint asked strength 0.5 and noise 0.5
    // run at 1.0 and 0.0 -- no switch to a non-cover encode, no step their
    // context turns to silence at -- where a whole-song lego asked 0.5 heard
    // silence for its last half (cadenza-audio #1135). A cover keeps both,
    // and switches: the record can tell a partial strength.
    {
        struct Case {
            const char * task;
            bool         region;
            float        noise;
            bool         cover;
        };

        // The cover with no noise first: its steps are the full schedule a
        // noise blend truncates, which no other task's may be.
        int full_steps = -1;
        for (const Case & c : {
                 Case{ "cover",    false, 0.0f, true  },
                 Case{ "cover",    false, 0.5f, true  },
                 Case{ "lego",     false, 0.5f, false },
                 Case{ "lego",     true,  0.5f, false },
                 Case{ "extract",  false, 0.5f, false },
                 Case{ "complete", false, 0.5f, false },
                 Case{ "repaint",  true,  0.5f, false }
        }) {
            AceSynthEncodes kept;
            const char *    what = c.region ? " region" : "";
            if (!run(c.task, source.data(), NULL, kept, c.region, 1, nullptr, 0.5f, 1.5f, 0, 0.5f, c.noise)) {
                fprintf(stderr, "[Test] FAIL: the %s%s asked strength 0.5 returned a job, or failed before its DiT\n",
                        c.task, what);
                rc = 1;
                continue;
            }
            const AceTestCoverRecord got = ace_test_last_cover();
            // The baseline is the plain cover's alone: if it failed, every
            // later case says so, not that its knobs were wrong.
            if (c.cover && c.noise == 0.0f) {
                full_steps = got.num_steps;
            }
            // A noise blend's effect is its truncated schedule: a cover's
            // with noise is shorter, every other task's the full one.
            const bool steps_ok = full_steps >= 0 && ((c.cover && c.noise > 0.0f) ? got.num_steps < full_steps :
                                                                                    got.num_steps == full_steps);
            const bool knobs_ok =
                c.cover ? got.strength == 0.5f && got.noise == c.noise && got.enc_switch && got.cover_steps >= 0 :
                          got.strength == 1.0f && got.noise == 0.0f && !got.enc_switch && got.cover_steps == -1;
            const bool ok = steps_ok && knobs_ok;
            if (!ok) {
                fprintf(stderr,
                        "[Test] FAIL: the %s%s asked strength 0.5, noise %.2f ran at %.2f, %.2f, %s its switch, "
                        "silence from step %d, %d of %d steps\n",
                        c.task, what, c.noise, got.strength, got.noise, got.enc_switch ? "with" : "without",
                        got.cover_steps, got.num_steps, full_steps);
                rc = 1;
            }
        }
    }
    // A cover's knobs out of [0, 1] -- an infinity too -- are clamped to it,
    // said; a NaN runs at its default (cadenza-audio #1152, owner decision).
    // Each run is the run of its clamped knobs: the same steps, the same
    // switch and silence step as a cover asked those knobs outright, run once
    // per pair. Each knob fixed is warned of, counted. cover-nofsq, the other
    // task that reads the knobs, is held to the same rule.
    {
        const float nan = std::nanf("");
        const float inf = std::numeric_limits<float>::infinity();
        struct Case {
            const char * task;
            float        strength, noise, want_strength, want_noise;
            int          fixes;
        };

        auto cover_run = [&](const char * task, float strength, float noise, AceTestCoverRecord & got) {
            AceSynthEncodes kept;
            const bool ran = run(task, source.data(), NULL, kept, false, 1, nullptr, 0.5f, 1.5f, 0, strength, noise);
            got            = ace_test_last_cover();
            return ran;
        };
        std::map<std::tuple<std::string, float, float>, AceTestCoverRecord> wants;
        for (const Case & c : {
                 Case{ "cover",       1.5f,  0.0f,  1.0f, 0.0f, 1 },
                 Case{ "cover",       -0.5f, 0.0f,  0.0f, 0.0f, 1 },
                 Case{ "cover",       nan,   0.0f,  1.0f, 0.0f, 1 },
                 Case{ "cover",       inf,   0.0f,  1.0f, 0.0f, 1 },
                 Case{ "cover",       -inf,  0.0f,  0.0f, 0.0f, 1 },
                 Case{ "cover",       0.5f,  1.5f,  0.5f, 1.0f, 1 },
                 Case{ "cover",       0.5f,  -0.5f, 0.5f, 0.0f, 1 },
                 Case{ "cover",       0.5f,  nan,   0.5f, 0.0f, 1 },
                 Case{ "cover",       0.5f,  inf,   0.5f, 1.0f, 1 },
                 Case{ "cover",       1.5f,  1.5f,  1.0f, 1.0f, 2 },
                 Case{ "cover-nofsq", -0.5f, 1.5f,  0.0f, 1.0f, 2 },
        }) {
            const auto key = std::make_tuple(std::string(c.task), c.want_strength, c.want_noise);
            if (!wants.count(key)) {
                AceTestCoverRecord want;
                if (!cover_run(c.task, c.want_strength, c.want_noise, want)) {
                    fprintf(stderr, "[Test] FAIL: a %s asked %g, %g outright did not reach its DiT\n", c.task,
                            c.want_strength, c.want_noise);
                    rc = 1;
                    continue;
                }
                wants[key] = want;
            }
            const AceTestCoverRecord & want   = wants[key];
            const int                  before = ace_test_cover_knob_fixes();
            AceTestCoverRecord         got;
            if (!cover_run(c.task, c.strength, c.noise, got)) {
                fprintf(stderr, "[Test] FAIL: a %s asked %g, %g returned a job, or failed before its DiT\n", c.task,
                        c.strength, c.noise);
                rc = 1;
                continue;
            }
            const int fixes = ace_test_cover_knob_fixes() - before;
            if (got.strength != c.want_strength || got.noise != c.want_noise || got.num_steps != want.num_steps ||
                got.enc_switch != want.enc_switch || got.cover_steps != want.cover_steps || fixes != c.fixes) {
                fprintf(stderr,
                        "[Test] FAIL: a %s asked %g, %g ran at %g, %g (%d steps, switch %d, silence at %d, %d "
                        "warned), want %g, %g's run (%d, %d, %d, %d warned)\n",
                        c.task, c.strength, c.noise, got.strength, got.noise, got.num_steps, got.enc_switch,
                        got.cover_steps, fixes, c.want_strength, c.want_noise, want.num_steps, want.enc_switch,
                        want.cover_steps, c.fixes);
                rc = 1;
            }
        }
    }
    // A cover whose FSQ roundtrip cannot run fails before its DiT, and still
    // hands out its clean encode -- the one a cover-nofsq hands out (#1056).
    // It says why: the FSQ tokenizer the store could not give, a model
    // unavailable, not a refusal -- which is also how the test sees the
    // hook fired (#1092).
    AceSynthEncodes failed;
    const int       tok_failed = store_test_requires_failed(MODEL_FSQ_TOK);
    store_test_fail_next_require(MODEL_FSQ_TOK, true);
    const bool failed_early = run("cover", source.data(), NULL, failed, false, 0);
    store_test_fail_next_require(MODEL_FSQ_TOK, false);
    // The store's hook fired once, at the tokenizer's require (#1089).
    if (store_test_requires_failed(MODEL_FSQ_TOK) != tok_failed + 1) {
        fprintf(stderr, "[Test] FAIL: the FSQ tokenizer's require hook fired %d times, want once\n",
                store_test_requires_failed(MODEL_FSQ_TOK) - tok_failed);
        rc = 1;
    }
    if (last_refusal.failure != AceSynthFailure::model_unavailable || !last_refusal.failed ||
        !strstr(last_refusal.failed, "FSQ tokenizer") || last_refusal.reason) {
        fprintf(stderr,
                "[Test] FAIL: the cover did not fail at the FSQ require the hook fails: failure %d (%s), refusal %s\n",
                (int) last_refusal.failure, last_refusal.failed ? last_refusal.failed : "none said",
                last_refusal.reason ? last_refusal.reason : "none");
        rc = 1;
    } else if (!failed_early) {
        fprintf(stderr, "[Test] FAIL: a cover whose FSQ roundtrip failed returned a job, or reached its DiT\n");
        rc = 1;
    } else if (failed.src_latents != cover.src_latents) {
        fprintf(stderr,
                "[Test] FAIL: a cover whose FSQ roundtrip failed kept %zu source values, want its clean encode "
                "(%zu)\n",
                failed.src_latents.size(), cover.src_latents.size());
        rc = 1;
    }
    // A reference is no source: no run so far -- a text2music given only a
    // reference, every task given the source it works from, every one given
    // none, a cover whose FSQ roundtrip failed -- was warned of a source it
    // ignores (cadenza-audio #1095).
    if (ace_test_source_ignores() != ignores) {
        fprintf(stderr, "[Test] FAIL: %d runs given no source their task ignores were warned of one\n",
                ace_test_source_ignores() - ignores);
        rc = 1;
    }
    // A text2music given a source -- as audio, or as latents (the cover's
    // clean encode) -- runs as asked, without it: warned of the source it
    // ignores, not refused, and handing out no encode of it, only its
    // reference's (cadenza-audio #1095).
    for (const bool as_latents : { false, true }) {
        const char * form = as_latents ? "source latents" : "source audio";
        if (as_latents && cover.src_latents.empty()) {
            fprintf(stderr, "[Test] FAIL: no cover encode to give a text2music as source latents\n");
            rc = 1;
            continue;
        }
        AceSynthEncodes given;
        const int       ignored = ace_test_source_ignores();
        const bool ran = as_latents ? run("text2music", NULL, reference.data(), given, false, 1, &cover.src_latents) :
                                      run("text2music", source.data(), reference.data(), given);
        // A refusal first: it stops the run before its DiT, which is said as
        // that, not as a failure further in -- by the call's reason (#1092).
        if (last_refusal.reason) {
            fprintf(stderr, "[Test] FAIL: a text2music given %s was refused\n", form);
            rc = 1;
        } else if (ace_test_source_ignores() != ignored + 1) {
            fprintf(stderr, "[Test] FAIL: a text2music given %s was not warned of it\n", form);
            rc = 1;
        } else if (!ran) {
            fprintf(stderr, "[Test] FAIL: a text2music given %s returned a job, or failed before its DiT\n", form);
            rc = 1;
        } else if (!given.src_latents.empty() || given.ref_latents != text.ref_latents) {
            fprintf(stderr,
                    "[Test] FAIL: a text2music given %s kept %zu source and %zu reference values, want none of the "
                    "source and the reference's (%zu)\n",
                    form, given.src_latents.size(), given.ref_latents.size(), text.ref_latents.size());
            rc = 1;
        }
    }
    // The text encode's own decision of a second encoding, ops_encode_text
    // itself (#1187), for every row: on a state run_task never rewrote -- its
    // knobs as asked, strength 0.5, source context on as a lego's and a
    // stem's are -- a cover's decides one and no other task's does. The
    // encoder's require is failed by the store's hook, so nothing loads: the
    // decision is made before it.
    for (int row = 0; row < ace_synth_task_count(); row++) {
        const char *     task = ace_synth_task_name(row);
        AceSynthTaskInfo info;
        if (!ace_synth_task_info(task, &info)) {
            fprintf(stderr, "[Test] FAIL: the table's %s has no row\n", task);
            rc = 1;
            continue;
        }
        SynthState st{};
        st.task               = info;
        st.use_source_context = true;
        st.instruction_str    = "a test's instruction";
        request_init(&st.rr);
        st.rr.task_type            = task;
        st.rr.audio_cover_strength = 0.5f;
        AceRequest req             = st.rr;
        req.caption                = "a short test";
        const int failed_before    = store_test_requires_failed(MODEL_TEXT_ENC);
        store_test_fail_next_require(MODEL_TEXT_ENC, true);
        const int encoded = ops_encode_text(synth, &req, 1, st);
        store_test_fail_next_require(MODEL_TEXT_ENC, false);
        if (encoded == 0 || store_test_requires_failed(MODEL_TEXT_ENC) != failed_before + 1 ||
            st.need_enc_switch != info.cover_knobs) {
            fprintf(stderr,
                    "[Test] FAIL: a %s's text encode returned %d (hook fired %d) and decided a second "
                    "encoding %d, want %d\n",
                    task, encoded, store_test_requires_failed(MODEL_TEXT_ENC) - failed_before, st.need_enc_switch,
                    info.cover_knobs);
            rc = 1;
        }
    }
    // Every row of the table ran its task's own function (#1091).
    rc |= rc_task;
    for (int t = 0; t < ace_synth_task_count(); t++) {
        if (!ran_tasks.count(ace_synth_task_name(t))) {
            fprintf(stderr, "[Test] FAIL: no run of the table's %s reached its DiT\n", ace_synth_task_name(t));
            rc = 1;
        }
    }
    ace_synth_free(synth);
    store_free(s);
    if (rc == 0) {
        fprintf(stderr,
                "[Test] scenario 11 PASS: cover %zu frames, reference %zu, repaint and lego region none, a "
                "whole-song lego, an extract, a complete and a failed FSQ roundtrip their clean encode, every "
                "run given no source refused, a text2music's ignored source warned of, and every row its own "
                "task's run\n",
                cover.src_latents.size() / 64, text.ref_latents.size() / 64);
    }
    return rc;
}

int main(int argc, char ** argv) {
    const char * models_dir = nullptr;
    const char * which      = "all";

    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--models") && i + 1 < argc) {
            models_dir = argv[++i];
        } else if (!strcmp(argv[i], "--scenarios") && i + 1 < argc) {
            which = argv[++i];
            if (strcmp(which, "all") && strcmp(which, "store") && strcmp(which, "encodes") && strcmp(which, "splice") &&
                strcmp(which, "tasks") && strcmp(which, "timbre")) {
                fprintf(stderr, "[CLI] ERROR: --scenarios takes all, store, encodes, splice, tasks or timbre, not %s\n",
                        which);
                return 1;
            }
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    // Scenarios 12, 13 and 14 read no model: run alone, they need no --models.
    if (!strcmp(which, "splice") || !strcmp(which, "tasks") || !strcmp(which, "timbre")) {
        const int rc = !strcmp(which, "splice") ? scenario_splice_rule() :
                       !strcmp(which, "tasks")  ? scenario_task_table() :
                                                  scenario_timbre_crop();
        fprintf(stderr, rc == 0 ? "[Test] ALL PASS\n" : "[Test] FAIL\n");
        return rc;
    }

    if (!models_dir) {
        fprintf(stderr, "[CLI] ERROR: --models required\n");
        usage(argv[0]);
        return 1;
    }

    // Registry scan: one place to resolve all three GGUF paths, exactly like
    // the CLI binaries. The test is itself a user of the registry API, so any
    // drift there breaks scenario 7 just as it would break ace-server.
    ModelRegistry registry;
    if (!registry_scan(&registry, models_dir)) {
        fprintf(stderr, "[Test] FATAL: cannot scan --models %s\n", models_dir);
        return 1;
    }
    const bool store   = strcmp(which, "encodes") != 0;
    const bool encodes = strcmp(which, "store") != 0;
    // The planner LM only the store's scenarios load; the hand-out's runs
    // need the DiT, the VAE and (below) a text encoder.
    if ((store && registry.lm.empty()) || registry.dit.empty() || registry.vae.empty()) {
        fprintf(stderr, "[Test] FATAL: registry needs %sDiT and VAE models under %s\n", store ? "LM, " : "",
                models_dir);
        return 1;
    }

    const char * lm_path  = store ? registry.lm[0].path.c_str() : "";
    const char * dit_path = registry.dit[0].path.c_str();
    const char * vae_path = registry.vae[0].path.c_str();

    fprintf(stderr, "[Test] LM=%s DiT=%s VAE=%s\n", lm_path, dit_path, vae_path);

    int rc = 0;
    if (store) {
        rc |= scenario_strict(lm_path, dit_path, vae_path);
        rc |= scenario_never(lm_path, dit_path, vae_path);
        rc |= scenario_cpu(lm_path, dit_path);
        rc |= scenario_lm_sharing(lm_path);
        rc |= scenario_kind_split(vae_path);
        rc |= scenario_refcount(vae_path);
        rc |= scenario_integration(lm_path, dit_path, vae_path);
        rc |= scenario_release_unheld(vae_path);
        rc |= scenario_vram_except(vae_path);
        rc |= scenario_loaded_threads(vae_path);
    }
    // Scenarios 12 and 13 run with these only in a full run: ctest runs each
    // alone (--scenarios splice, tasks), so a failure of one is said once.
    if (strcmp(which, "all") == 0) {
        rc |= scenario_splice_rule();
        rc |= scenario_task_table();
        rc |= scenario_timbre_crop();
    }
    if (encodes) {
        // Scenario 11 runs the synth, which needs a text encoder too: without one
        // it fails, after the others have run.
        if (registry.text_enc.empty()) {
            fprintf(stderr, "[Test] FAIL: scenario 11 needs a text-encoder model under %s\n", models_dir);
            rc |= 1;
        } else {
            rc |= scenario_failed_encodes(registry.text_enc[0].path.c_str(), dit_path, vae_path);
        }
    }

    if (rc == 0) {
        fprintf(stderr, "[Test] ALL PASS\n");
    } else {
        fprintf(stderr, "[Test] FAIL\n");
    }
    return rc;
}
