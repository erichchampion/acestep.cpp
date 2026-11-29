// test-synth-batch: the tools' batch expansion and its log (cadenza-audio
// #1269). ace-synth and ace-server expand a batch by synth_batch_expand,
// from the ace_synth_batch_takes each computes once per job, and say its
// clamp by synth_batch_notes: these hold what a tool runs and says -- ten
// one-take requests run the first nine, the tenth named as dropped; a lone
// request asking 50 runs 9 and logs its clamp. ace-server refuses a batch
// asking past the cap instead (ace_synth_batch_takes_refused, cadenza-audio
// #1182), which these hold too. lint-batch-expansion.cmake holds the tools
// to these helpers. No model is loaded.

#include "pipeline-synth.h"
#include "request.h"
#include "synth-batch-runner.h"
#include "task-types.h"
#include "test-util.h"

#include <climits>
#include <limits>
#include <set>
#include <string>
#include <vector>

static std::vector<AceRequest> batch_of(const std::vector<int> & sizes) {
    std::vector<AceRequest> reqs(sizes.size());
    for (size_t i = 0; i < sizes.size(); i++) {
        request_init(&reqs[i]);
        reqs[i].synth_batch_size = sizes[i];
        reqs[i].seed             = 1000 * (long long) (i + 1);
    }
    return reqs;
}

static std::vector<std::string> notes_of(const std::vector<AceRequest> & reqs, const AceSynthBatchTakes & batch) {
    return synth_batch_notes(batch, (int) reqs.size(), [](int i) { return "r" + std::to_string(i); });
}

static bool said(const std::vector<std::string> & notes, const std::string & words) {
    for (const std::string & n : notes) {
        if (n.find(words) != std::string::npos) {
            return true;
        }
    }
    return false;
}

int main() {
    // Ten one-take requests: the first nine run, one take each, their own
    // seeds; the tenth is dropped, and named.
    {
        std::vector<AceRequest>  reqs  = batch_of(std::vector<int>(10, 1));
        const AceSynthBatchTakes batch = ace_synth_batch_takes(reqs.data(), (int) reqs.size());
        std::vector<AceRequest>  group;
        std::vector<int>         take_request, take_index;
        synth_batch_expand(reqs, batch, group, take_request, &take_index);
        CHECK(group.size() == (size_t) kAceSynthMaxTakes);
        CHECK(take_request == (std::vector<int>{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }));
        CHECK(take_index == std::vector<int>(kAceSynthMaxTakes, 0));
        CHECK(group.size() == 9 && group[8].seed == 9000);
        const std::vector<std::string> notes = notes_of(reqs, batch);
        CHECK(said(notes, "Batch 10 exceeds DiT max 9, clamping"));
        CHECK(said(notes, "9 track(s) from 9 of 10 request(s)"));
        CHECK(said(notes, "Runs up to r8; drops r9"));
        CHECK(!said(notes, "after it"));
    }
    // A lone request asking 50: 9 takes of it, seeds base + 0..8, and its
    // clamp logged -- it was silent when each request was capped first.
    {
        std::vector<AceRequest>  reqs  = batch_of({ 50 });
        const AceSynthBatchTakes batch = ace_synth_batch_takes(reqs.data(), 1);
        std::vector<AceRequest>  group;
        std::vector<int>         take_request, take_index;
        synth_batch_expand(reqs, batch, group, take_request, &take_index);
        CHECK(group.size() == 9 && group[0].seed == 1000 && group[8].seed == 1008);
        CHECK(take_request == std::vector<int>(9, 0));
        CHECK(take_index == (std::vector<int>{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }));
        const std::vector<std::string> notes = notes_of(reqs, batch);
        CHECK(said(notes, "Batch 50 exceeds DiT max 9, clamping"));
        CHECK(!said(notes, "drops"));
    }
    // {50, 1, 1} asks 52: the first runs 9, the next two are dropped, named.
    {
        std::vector<AceRequest>        reqs  = batch_of({ 50, 1, 1 });
        const AceSynthBatchTakes       batch = ace_synth_batch_takes(reqs.data(), 3);
        const std::vector<std::string> notes = notes_of(reqs, batch);
        CHECK(said(notes, "Batch 52 exceeds DiT max 9, clamping"));
        CHECK(said(notes, "Runs up to r0; drops r1 and the 1 after it"));
    }
    // Under the cap: everything runs, nothing clamped; one take says nothing.
    {
        std::vector<AceRequest>  reqs  = batch_of({ 0, 2 });
        const AceSynthBatchTakes batch = ace_synth_batch_takes(reqs.data(), 2);
        std::vector<AceRequest>  group;
        std::vector<int>         take_request;
        synth_batch_expand(reqs, batch, group, take_request);
        CHECK(take_request == (std::vector<int>{ 0, 1, 1 }));
        CHECK(group.size() == 3 && group[2].seed == 2001);
        const std::vector<std::string> notes = notes_of(reqs, batch);
        CHECK(notes.size() == 1 && said(notes, "3 track(s) from 2 of 2 request(s)"));
        std::vector<AceRequest> one = batch_of({ 1 });
        CHECK(notes_of(one, ace_synth_batch_takes(one.data(), 1)).empty());
    }
    // The server's refusal: a batch asking past the cap, by its requests'
    // sizes summed -- ten of one, a lone 50, {5, 5} -- and none for a batch
    // at it, {4, 5}, or a size below 1, which asks one take.
    for (const std::vector<int> & past : {
             std::vector<int>(10, 1), std::vector<int>{ 50 },
               std::vector<int>{ 5, 5 }
    }) {
        std::vector<AceRequest> reqs = batch_of(past);
        CHECK(ace_synth_batch_takes_refused(ace_synth_batch_takes(reqs.data(), (int) reqs.size())) ==
              kAceRefusalTooManyTakes);
    }
    for (const std::vector<int> & fits : {
             std::vector<int>{ 4, 5 },
             std::vector<int>(9, 0), std::vector<int>{ 9 }
    }) {
        std::vector<AceRequest> reqs = batch_of(fits);
        CHECK(ace_synth_batch_takes_refused(ace_synth_batch_takes(reqs.data(), (int) reqs.size())) == nullptr);
    }
    // The parser holds each int field to its type's range before its cast,
    // truncating toward zero (cadenza-audio #1182): a size past an int asks
    // the most, never a single take, on any machine.
    {
        struct Case {
            const char * json;
            int          batch;
            long long    seed;
            int          substeps;
        };

        const long long big = std::numeric_limits<long long>::max();
        for (const Case & c : std::vector<Case>{
                 { R"({"synth_batch_size":1e10,"seed":1e19})",                      INT_MAX, big,      STORK_SUBSTEPS_DEFAULT },
                 { R"({"synth_batch_size":-1e10,"seed":-1e19})",                    INT_MIN, -big - 1, STORK_SUBSTEPS_DEFAULT },
                 { R"({"synth_batch_size":2147483647.5,"seed":12.7})",              INT_MAX, 12,       STORK_SUBSTEPS_DEFAULT },
                 { R"({"synth_batch_size":7.9,"seed":-0.5,"stork_substeps":12.0})", 7,       0,        12                     },
                 { R"({"synth_batch_size":3,"stork_substeps":4294967306})",         3,       -1,       INT_MAX                },
        }) {
            AceRequest r;
            request_init(&r);
            CHECK(request_parse_json(&r, c.json));
            CHECK(r.synth_batch_size == c.batch);
            CHECK(r.seed == c.seed);
            CHECK(r.stork_substeps == c.substeps);
        }
    }
    // A seed the JSON writes as an integer is read exactly, past 2^53 too,
    // where a double rounds it -- 2^53 + 1 read as 2^53, another seed -- and
    // one past an int64 is its most (cadenza-audio #1182).
    {
        AceRequest r;
        request_init(&r);
        CHECK(request_parse_json(&r, R"({"seed":9007199254740993,"lm_seed":9007199254740995})"));
        CHECK(r.seed == 9007199254740993LL);
        CHECK(r.lm_seed == 9007199254740995LL);
        request_init(&r);
        CHECK(request_parse_json(&r, R"({"seed":18446744073709551615,"lm_seed":-9223372036854775807})"));
        CHECK(r.seed == std::numeric_limits<long long>::max());
        CHECK(r.lm_seed == -9223372036854775807LL);
    }
    // A take's seed follows its request's, and a seed at the most wraps to 0
    // rather than overflowing to a negative one, which means random; an
    // unresolved -1 is kept as it was.
    {
        const long long most = std::numeric_limits<long long>::max();
        CHECK(request_take_seed(5, 3) == 8);
        CHECK(request_take_seed(most, 0) == most);
        CHECK(request_take_seed(most, 1) == 0);
        CHECK(request_take_seed(most - 1, 2) == 0);
        CHECK(request_take_seed(-1, 0) == -1);
        CHECK(request_take_seed(-1, 1) == 0);
    }
    // An empty array is a batch of nothing, parsed for its caller to refuse,
    // not malformed JSON; an array holding a non-object, or a root that is
    // neither, still is, and then nothing is appended.
    {
        std::vector<AceRequest> reqs;
        CHECK(request_parse_json_array("[]", &reqs));
        CHECK(reqs.empty());
        CHECK(!request_parse_json_array("[1]", &reqs));
        CHECK(!request_parse_json_array("[", &reqs));
        CHECK(!request_parse_json_array("null", &reqs));
        CHECK(!request_parse_json_array("[{}, 1]", &reqs));
        CHECK(reqs.empty());
        CHECK(request_parse_json_array("{}", &reqs));
        CHECK(reqs.size() == 1);
    }
    // The reasons' one list (cadenza-audio #1198): each said, none twice, and
    // the two that name the take cap built from it, word for word as before.
    {
        std::set<std::string> seen;
        for (int i = 0; i < kAceRefusalCount; i++) {
            CHECK(kAceRefusals[i] != nullptr && kAceRefusals[i][0] != '\0');
            CHECK(seen.insert(kAceRefusals[i]).second);
        }
        CHECK(kAceRefusalCount == 14);
        CHECK(std::string(kAceRefusalRunBatch) == "a run takes a synth and 1..9 requests");
        CHECK(std::string(kAceRefusalTooManyTakes) ==
              "a batch makes 9 takes at most, its requests' synth_batch_size summed");
    }
    return test_summary("test-synth-batch");
}
