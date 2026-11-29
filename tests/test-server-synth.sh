#!/usr/bin/env bash
# test-server-synth.sh: ace-server's /synth refusals, against a running server
# (cadenza-audio #1194, #1286). Starts ace-server on a free port of 127.0.0.1
# with the test models, POSTs each request /synth must refuse before any job
# -- a plain-JSON cover with no source, a multipart cover with only its
# request part, and a cover with a ref_audio part and no source -- and
# requires a 400 that says why, and that the server still answers after
# each. The server is stopped however the test ends.
#
# And: a multipart of a task the engine does not know, with an audio part
# that is no audio, is refused by the batch rule, by name, before any part is
# read -- not "Failed to decode audio" (cadenza-audio #1157, its check now the
# JSON body's one, #1170); and a text2music sent such a part gets its job,
# the part unread, and the log's warning names that job by its id, in the
# engine's words (#1170). That job asks a DiT the server does not have, so
# its worker fails it before any model loads. And (#1179) /understand
# refuses a request JSON's window_only it cannot read, and a field and a
# request that ask it differently; and makes a windowed job of the request's
# window_only alone, and of it with a field that agrees. And (#1182) /props
# says the takes cap, and /synth refuses a batch asking past it, saying what
# it asks, where a batch at it gets its job. And (#1328) a multipart's
# request part may be an array: two covers sharing a source get their job,
# two asking past the takes cap are refused by it, and a cover and a
# text2music are refused by the batch rule, by the request at fault, before
# the source is decoded.
#
# The first draft of #1193 refused that last cover after decoding its
# reference, and freed the reference twice. The refusal now comes before any
# part is read, so this holds that it does -- the reference never decoded --
# not the free itself: no request reaches the later refusal with a decoded
# reference (a source part that decodes to nothing is a 400 of its own,
# "Failed to decode audio"), which stays as a guard.
#
#   test-server-synth.sh <ace-server> <models-dir> <ref.wav>
set -euo pipefail

if [ $# -ne 3 ]; then
    echo "usage: $0 <ace-server> <models-dir> <ref.wav>" >&2
    exit 2
fi
SERVER="$1"
MODELS="$2"
REF="$3"
# How long the server may take to scan the models and bind, a request to be
# answered, and the jobs to fail: none loads a model, so all are short.
START_TIMEOUT_S=60
REQUEST_TIMEOUT_S=30
# The engine's reason for a task that works from a source given none, and the
# hint each path adds to it (tools/ace-server.cpp's kSourceHint*), as the 400's
# JSON escapes them.
REASON='the task requires source audio or latents, and none was given'
HINT_JSON='(send it as a multipart request, with an \"audio\" or \"src_latents\" part)'
HINT_MULTIPART='(part \"audio\" or \"src_latents\")'
COVER='{"task_type":"cover","caption":"warm analog synth","duration":4}'
# A DiT no registry holds: a job asking it fails before any model loads.
NO_DIT='no-such-dit'
# An LM no registry holds: an understand job asking it fails before any load.
NO_LM='no-such-lm'

work="$(mktemp -d)"
pid=""
stop_server() {
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 1 50); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.1
        done
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    rm -rf "$work"
}
trap stop_server EXIT
trap 'exit 1' INT TERM

fail() {
    echo "FAIL: $*" >&2
    echo "--- server log ---" >&2
    cat "$work/server.log" >&2 || true
    exit 1
}

"$SERVER" --models "$MODELS" --host 127.0.0.1 --port 0 2>"$work/server.log" &
pid=$!

port=""
for _ in $(seq 1 $((START_TIMEOUT_S * 10))); do
    kill -0 "$pid" 2>/dev/null || fail "ace-server exited before it listened"
    port="$(sed -n 's/^\[Server\] Listening on 127\.0\.0\.1:\([0-9][0-9]*\)$/\1/p' "$work/server.log" | head -n 1)"
    [ -z "$port" ] || break
    sleep 0.1
done
[ -n "$port" ] || fail "ace-server did not listen within ${START_TIMEOUT_S} s"
URL="http://127.0.0.1:$port"

# The server answers, and is the one this test started.
answers() {
    local body
    body="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" "$URL/health")" || fail "no answer from /health $1"
    [ "$body" = '{"status":"ok"}' ] || fail "/health $1 said: $body"
    kill -0 "$pid" 2>/dev/null || fail "ace-server is gone $1"
}

# POST /synth with curl's remaining arguments: a 400 saying the reason and
# `hint`, and the server still answering.
refused() {
    local name="$1" hint="$2" code
    shift 2
    code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' "$@" "$URL/synth")" ||
        fail "$name: no answer"
    [ "$code" = 400 ] || fail "$name: HTTP $code, want 400: $(cat "$work/body")"
    grep -qF "$REASON" "$work/body" || fail "$name: not the engine's reason: $(cat "$work/body")"
    grep -qF "$hint" "$work/body" || fail "$name: not the hint $hint: $(cat "$work/body")"
    answers "after $name"
    echo "ok: $name -- $(cat "$work/body")"
}

answers "at the start"

# /props lists the engine's task table, row by row, for a client to read in
# place of naming tasks itself (cadenza-audio #1124): every task, each with
# its columns -- a lego's, and a text2music's, checked whole. No count: a
# task the engine adds is listed without this test's say.
props="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" "$URL/props" | tr -d ' \n')" || fail "no answer from /props"
for want in \
    '{"name":"text2music","needs_source":false,"needs_caption":true,"cover_knobs":false,"reads_region":false,"reads_track":false,"splices":false,"splice":"never"}' \
    '{"name":"lego","needs_source":true,"needs_caption":false,"cover_knobs":false,"reads_region":true,"reads_track":true,"splices":true,"splice":"asked_region"}' \
    '{"name":"repaint","needs_source":true,"needs_caption":true,"cover_knobs":false,"reads_region":true,"reads_track":false,"splices":true,"splice":"always"}'; do
    case "$props" in *"$want"*) ;; *) fail "/props has no task row $want: $props" ;; esac
done
echo "ok: /props lists the task table's rows"
# /props says the takes cap, for a client to read (cadenza-audio #1182).
case "$props" in *'"max_takes":9'*) ;; *) fail "/props has no cli.max_takes of 9: $props" ;; esac
echo "ok: /props says the takes cap"
# ...and when each task splices, with the frame rule's rate and slack, for a
# client that draws a region as a run splices it (cadenza-audio #1334): the
# rows above, a repaint's always and a lego's when its bounds ask a region.
case "$props" in *'"latent_fps":25.0'*) ;; *) fail "/props has no cli.latent_fps of 25: $props" ;; esac
case "$props" in *'"frame_slack":0.01'*) ;; *) fail "/props has no cli.frame_slack of 0.01: $props" ;; esac
echo "ok: /props says when a task splices, and the frame rule's numbers"

# A batch asking past the takes a run makes is refused with a 400 that says
# so and what it asks -- not cut to the cap, the rest dropped unsaid
# (cadenza-audio #1182): two requests of 5 takes ask 10, and one of 9 runs
# past this check to a job.
TAKES_REASON="a batch makes 9 takes at most, its requests' synth_batch_size summed"
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    -H 'Content-Type: application/json' \
    --data-binary "[{\"caption\":\"warm\",\"duration\":4,\"synth_batch_size\":5,\"synth_model\":\"$NO_DIT\"},{\"caption\":\"cold\",\"duration\":4,\"synth_batch_size\":5,\"synth_model\":\"$NO_DIT\"}]" \
    "$URL/synth")" || fail "a batch of 10 takes: no answer"
[ "$code" = 400 ] || fail "a batch of 10 takes: HTTP $code, want 400: $(cat "$work/body")"
grep -qF "$TAKES_REASON" "$work/body" || fail "a batch of 10 takes: not the cap's reason: $(cat "$work/body")"
grep -qF 'this asks 10' "$work/body" || fail "a batch of 10 takes: not what it asks: $(cat "$work/body")"
answers "after a batch of 10 takes"
echo "ok: a batch of 10 takes -- $(cat "$work/body")"
# A synth_batch_size past an int is held to the most an int holds, and so
# refused, never read as a single take by an undefined cast (cadenza-audio
# #1182).
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    -H 'Content-Type: application/json' \
    --data-binary "{\"caption\":\"warm\",\"duration\":4,\"synth_batch_size\":1e10,\"synth_model\":\"$NO_DIT\"}" \
    "$URL/synth")" || fail "a batch size of 1e10: no answer"
[ "$code" = 400 ] || fail "a batch size of 1e10: HTTP $code, want 400: $(cat "$work/body")"
grep -qF "$TAKES_REASON" "$work/body" || fail "a batch size of 1e10: not the cap's reason: $(cat "$work/body")"
grep -qF 'this asks 2147483647' "$work/body" || fail "a batch size of 1e10: not held to an int's most: $(cat "$work/body")"
answers "after a batch size of 1e10"
echo "ok: a batch size of 1e10 -- $(cat "$work/body")"
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    -H 'Content-Type: application/json' \
    --data-binary "{\"caption\":\"warm\",\"duration\":4,\"synth_batch_size\":9,\"synth_model\":\"$NO_DIT\"}" \
    "$URL/synth")" || fail "a batch of 9 takes: no answer"
[ "$code" = 200 ] || [ "$code" = 202 ] || fail "a batch of 9 takes: HTTP $code, want its job: $(cat "$work/body")"
echo "ok: a batch of 9 takes gets its job"
refused "a plain-JSON cover with no source" "$HINT_JSON" \
    -H 'Content-Type: application/json' --data-binary "$COVER"
refused "a multipart cover with only its request part" "$HINT_MULTIPART" \
    --form-string "request=$COVER"
refused "a multipart cover with a ref_audio part and no source" "$HINT_MULTIPART" \
    --form-string "request=$COVER" -F "ref_audio=@$REF;type=audio/wav"

# A multipart's request part is an array as the JSON body is: a batch of two
# covers sharing its source gets its job (cadenza-audio #1328), and a batch
# of two asking past the takes cap is refused by it (#1182).
COVER_NO_DIT="{\"task_type\":\"cover\",\"caption\":\"warm\",\"duration\":4,\"synth_model\":\"$NO_DIT\"}"
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    --form-string "request=[$COVER_NO_DIT,$COVER_NO_DIT]" -F "audio=@$REF;type=audio/wav" "$URL/synth")" ||
    fail "a multipart batch of two covers: no answer"
[ "$code" = 200 ] || fail "a multipart batch of two covers: HTTP $code, want its job: $(cat "$work/body")"
answers "after a multipart batch of two covers"
echo "ok: a multipart batch of two covers gets its job -- $(cat "$work/body")"
FIVE="{\"task_type\":\"cover\",\"caption\":\"warm\",\"duration\":4,\"synth_batch_size\":5,\"synth_model\":\"$NO_DIT\"}"
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    --form-string "request=[$FIVE,$FIVE]" -F "audio=@$REF;type=audio/wav" "$URL/synth")" ||
    fail "a multipart batch of 10 takes: no answer"
[ "$code" = 400 ] || fail "a multipart batch of 10 takes: HTTP $code, want 400: $(cat "$work/body")"
grep -qF "$TAKES_REASON" "$work/body" || fail "a multipart batch of 10 takes: not the cap's reason: $(cat "$work/body")"
grep -qF 'this asks 10' "$work/body" || fail "a multipart batch of 10 takes: not what it asks: $(cat "$work/body")"
answers "after a multipart batch of 10 takes"
echo "ok: a multipart batch of 10 takes -- $(cat "$work/body")"
# A multipart batch the rule refuses is refused by the request at fault and
# before its source is read: the server's first-request reads -- its task's
# source rule, the source's warning -- hold only because of it.
decodes_before="$(grep -c 'Source audio' "$work/server.log" || true)"
MIXED="[$COVER_NO_DIT,{\"task_type\":\"text2music\",\"caption\":\"warm\",\"duration\":4,\"synth_model\":\"$NO_DIT\"}]"
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    --form-string "request=$MIXED" -F "audio=@$REF;type=audio/wav" "$URL/synth")" ||
    fail "a multipart batch of two tasks: no answer"
[ "$code" = 400 ] || fail "a multipart batch of two tasks: HTTP $code, want 400: $(cat "$work/body")"
grep -qF 'Request 1: requests mix tasks' "$work/body" ||
    fail "a multipart batch of two tasks: not refused by request 1's task: $(cat "$work/body")"
[ "$(grep -c 'Source audio' "$work/server.log" || true)" = "$decodes_before" ] ||
    fail "a multipart batch of two tasks: its source was decoded before it was refused"
answers "after a multipart batch of two tasks"
echo "ok: a multipart batch of two tasks -- $(cat "$work/body")"

# No audio at all: a part that would be refused were it decoded.
printf 'not audio' >"$work/junk.wav"
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    --form-string 'request={"task_type":"covers","caption":"warm analog synth","duration":4}' \
    -F "audio=@$work/junk.wav;type=audio/wav" "$URL/synth")" || fail "an unknown task: no answer"
[ "$code" = 400 ] || fail "an unknown task: HTTP $code, want 400: $(cat "$work/body")"
grep -qF 'unknown task_type' "$work/body" || fail "an unknown task: not the batch rule's reason: $(cat "$work/body")"
answers "after an unknown task"
echo "ok: a multipart of an unknown task with a junk audio part -- $(cat "$work/body")"

# An empty batch, [], is valid JSON asking for nothing: a 400 saying it is
# empty, not that its JSON is invalid, in a body or a request part
# (cadenza-audio #1182).
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    -H 'Content-Type: application/json' -d '[]' "$URL/synth")" || fail "an empty batch: no answer"
[ "$code" = 400 ] || fail "an empty batch: HTTP $code, want 400: $(cat "$work/body")"
grep -qF 'Empty request' "$work/body" || fail "an empty batch: not said empty: $(cat "$work/body")"
answers "after an empty batch"
echo "ok: an empty batch -- $(cat "$work/body")"
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    --form-string 'request=[]' "$URL/synth")" || fail "a multipart empty batch: no answer"
[ "$code" = 400 ] || fail "a multipart empty batch: HTTP $code, want 400: $(cat "$work/body")"
grep -qF 'Empty request' "$work/body" || fail "a multipart empty batch: not said empty: $(cat "$work/body")"
answers "after a multipart empty batch"
echo "ok: a multipart empty batch -- $(cat "$work/body")"

code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    --form-string "request={\"task_type\":\"text2music\",\"caption\":\"warm analog synth\",\"duration\":4,\"synth_model\":\"$NO_DIT\"}" \
    -F "audio=@$work/junk.wav;type=audio/wav" "$URL/synth")" || fail "a text2music with a source: no answer"
[ "$code" = 200 ] || fail "a text2music with a source: HTTP $code, want 200: $(cat "$work/body")"
id="$(sed -n 's/^{"id":"\([^"]*\)"}$/\1/p' "$work/body")"
[ -n "$id" ] || fail "a text2music with a source: no job id in $(cat "$work/body")"
# Polled to a deadline, each poll short: the job fails at once, and the
# server's log thread copies the warning to the file a moment after.
WARNING="[Server] WARNING: job $id: task 'text2music' ignores the given source: not read"
deadline=$((SECONDS + REQUEST_TIMEOUT_S))
status=""
while [ "$SECONDS" -lt "$deadline" ]; do
    status="$(curl -sS --max-time 2 "$URL/job?id=$id")" || status=""
    case "$status" in *'"status":"failed"'*) grep -qF "$WARNING" "$work/server.log" && break ;; esac
    sleep 0.1
done
case "$status" in
    *'"status":"failed"'*"DiT not found: $NO_DIT"*) ;;
    *) fail "a text2music with a source: job $id did not fail for its DiT, before any load: $status" ;;
esac
grep -qF "$WARNING" "$work/server.log" || fail "a text2music with a source: no warning naming job $id"
answers "after a text2music with a source"
echo "ok: a text2music with a junk audio part -- job $id, its source unread and said so"

# /understand's request JSON may ask window_only, as the form field does
# (cadenza-audio #1179): a value it cannot read is a 400 that says so,
# before any part is read or job made.
for bad in '"maybe"' '2' '[true]'; do
    code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
        --form-string "request={\"window_only\":$bad}" -F "audio=@$work/junk.wav;type=audio/wav" \
        "$URL/understand")" || fail "/understand with window_only $bad: no answer"
    [ "$code" = 400 ] || fail "/understand with window_only $bad: HTTP $code, want 400: $(cat "$work/body")"
    grep -qF "the request's window_only takes true or false" "$work/body" ||
        fail "/understand with window_only $bad: not the request's reason: $(cat "$work/body")"
    echo "ok: /understand with the request's window_only $bad -- $(cat "$work/body")"
done
# Asked twice, differently -- by its field and by the request -- is a 400 too.
code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
    --form-string 'request={"window_only":true}' --form-string 'window_only=0' \
    -F "audio=@$work/junk.wav;type=audio/wav" "$URL/understand")" || fail "/understand asked twice: no answer"
[ "$code" = 400 ] || fail "/understand asked twice: HTTP $code, want 400: $(cat "$work/body")"
grep -qF "window_only is asked twice, differently" "$work/body" ||
    fail "/understand asked twice: not its reason: $(cat "$work/body")"
echo "ok: /understand with window_only asked twice, differently -- $(cat "$work/body")"
# An option sent as a field and as a file part that disagree is a 400, by one
# rule for every option: window_only and request alike, on /understand and
# /synth (cadenza-audio #1318).
printf '0' >"$work/window-off.txt"
printf '{"caption":"cold","duration":4}' >"$work/request-cold.json"
for twice in "/understand window_only" "/understand request" "/synth request" "/vae request" \
    "/understand window_only fields"; do
    case "$twice" in
        "/understand window_only") args=(--form-string 'window_only=1' -F "window_only=@$work/window-off.txt") ;;
        "/understand request") args=(--form-string 'request={"caption":"warm"}' -F "request=@$work/request-cold.json") ;;
        "/synth request") args=(--form-string 'request={"caption":"warm","duration":4}' -F "request=@$work/request-cold.json") ;;
        "/vae request") args=(--form-string 'request={"caption":"warm"}' -F "request=@$work/request-cold.json") ;;
        "/understand window_only fields") args=(--form-string 'window_only=1' --form-string 'window_only=0') ;;
    esac
    code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' "${args[@]}" \
        -F "audio=@$work/junk.wav;type=audio/wav" "$URL${twice%% *}")" || fail "$twice sent twice: no answer"
    [ "$code" = 400 ] || fail "$twice sent twice: HTTP $code, want 400: $(cat "$work/body")"
    name="${twice#* }"
    name="${name%% *}"
    grep -qF "$name is sent twice, differently" "$work/body" ||
        fail "$twice sent twice: not its reason: $(cat "$work/body")"
    echo "ok: $twice sent twice, disagreeing -- $(cat "$work/body")"
done
# Copies that agree are one: a word and its file part with a newline, "1"
# and "true", and an empty copy beside a word -- each a job as the word asks.
printf '1\n' >"$work/window-on.txt"
for agree in file-newline true-and-1 empty-field; do
    case "$agree" in
        file-newline) args=(--form-string 'window_only=1' -F "window_only=@$work/window-on.txt") ;;
        true-and-1) args=(--form-string 'window_only=true' --form-string 'window_only=1') ;;
        empty-field) args=(--form-string 'window_only=' --form-string 'window_only=yes') ;;
    esac
    code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' "${args[@]}" \
        --form-string "request={\"lm_model\":\"$NO_LM\"}" -F "audio=@$REF;type=audio/wav" "$URL/understand")" ||
        fail "/understand window_only $agree: no answer"
    [ "$code" = 200 ] || fail "/understand window_only $agree: HTTP $code, want 200: $(cat "$work/body")"
    id="$(sed -n 's/^{"id":"\([^"]*\)"}$/\1/p' "$work/body")"
    [ -n "$id" ] || fail "/understand window_only $agree: no job id in $(cat "$work/body")"
    deadline=$((SECONDS + REQUEST_TIMEOUT_S))
    until grep -qF "[Server] Job $id created (understand, window only)" "$work/server.log"; do
        [ "$SECONDS" -lt "$deadline" ] || fail "/understand window_only $agree: job $id not said windowed"
        sleep 0.1
    done
    echo "ok: /understand window_only $agree is one ask, the window's"
done
answers "after an option sent twice"
answers "after /understand's refusals"
# And it asks the window: alone, and with a field that agrees -- each a job,
# its log line saying so. Each asks an LM the server lacks, so its worker
# fails it before any model loads.
for asked in json both; do
    extra=()
    [ "$asked" = both ] && extra=(--form-string 'window_only=yes')
    code="$(curl -sS --max-time "$REQUEST_TIMEOUT_S" -o "$work/body" -w '%{http_code}' \
        --form-string "request={\"window_only\":true,\"lm_model\":\"$NO_LM\"}" ${extra[@]+"${extra[@]}"} \
        -F "audio=@$REF;type=audio/wav" "$URL/understand")" || fail "/understand asking the window ($asked): no answer"
    [ "$code" = 200 ] || fail "/understand asking the window ($asked): HTTP $code, want 200: $(cat "$work/body")"
    id="$(sed -n 's/^{"id":"\([^"]*\)"}$/\1/p' "$work/body")"
    [ -n "$id" ] || fail "/understand asking the window ($asked): no job id in $(cat "$work/body")"
    deadline=$((SECONDS + REQUEST_TIMEOUT_S))
    until grep -qF "[Server] Job $id created (understand, window only)" "$work/server.log"; do
        [ "$SECONDS" -lt "$deadline" ] || fail "/understand asking the window ($asked): job $id not said windowed"
        sleep 0.1
    done
    echo "ok: /understand asking the window ($asked) -- job $id, window only"
done
answers "after /understand's windowed jobs"
echo "PASS"
