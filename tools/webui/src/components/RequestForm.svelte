<script lang="ts">
	import { onMount } from 'svelte';
	import { parse as yamlParse, stringify as yamlStringify } from 'yaml';
	import { RotateCcw, Download, FolderOpen, X } from '@lucide/svelte';
	import { app, formBusy, toast, setRequest } from '../lib/state.svelte.js';
	import { rollDice } from '../lib/dice.js';
	import {
		lmSubmit,
		lmSubmitInspire,
		lmSubmitFormat,
		synthSubmit,
		synthSubmitWithAudio,
		pollJob,
		jobResultJson,
		jobResultBlobs,
		vaeDecode,
		cancelJob,
		stopJob
	} from '../lib/api.js';
	import {
		putSong,
		getAllSongs,
		startLmRun,
		startSynthRun,
		claimLmRuns,
		claimSynthRuns,
		markLmJobFinished,
		clearFinishedLmJobs,
		scansCutOff,
		type KeptLmJob,
		type LmJob,
		type PendingJob
	} from '../lib/db.js';
	import type { Run } from '../lib/runs.js';
	import {
		TASK_LABELS,
		SINGLE_TRACK_TASKS,
		SOLVER_EULER,
		SOLVER_SDE,
		SOLVER_DPM3M,
		SOLVER_STORK4,
		DCW_MODE_LOW,
		DCW_MODE_HIGH,
		DCW_MODE_DOUBLE,
		DCW_MODE_PIX,
		TRACK_NAMES
	} from '../lib/config.js';
	import {
		asSent,
		buildSparse,
		clearSection,
		withCurrentSettings,
		composedOf,
		contentOf,
		keptAdapter,
		savedPending,
		buildSynthBatch,
		durationGroups,
		batchTask,
		frameRuleOf,
		type SynthBatch,
		codesOf,
		NO_TAKES_CAP,
		batchMax,
		noTakesCapWords,
		takesCapOf,
		holdsCode,
		taskRow
	} from '../lib/fields.js';
	import type { AceRequest, AceTaskInfo, Song } from '../lib/types.js';
	import Dialog from './Dialog.svelte';
	import DialogButton from './DialogButton.svelte';

	let busy = $derived(app.lmBusy || app.synthBusy);
	// what writes the form or the pending requests as it ends -- an LM call,
	// Dice, a synth, which clears the pending requests -- waits for a card's
	// understand too, which writes them as it ends (#1344)
	let pipelineLocked = $derived(busy || app.scans > 0);
	// the form's content as it is now -- what a resumed result would write
	// over; its settings it keeps (withCurrentSettings) -- which a finished
	// LM job's kept key is held to (#1344)
	const formNow = () => JSON.stringify(contentOf($state.snapshot(app.request)));
	let fileInput: HTMLInputElement;
	let saveFormatOpen = $state(false);

	let d = $derived(app.props?.default);
	let ditModels = $derived(app.props?.models.dit ?? []);
	let lmModels = $derived(app.props?.models.lm ?? []);
	// the adapters the last /props said, kept through a poll that fails;
	// undefined until one loads, and then none is dropped as unknown (#1182)
	let knownAdapters = $state<string[] | undefined>(undefined);
	$effect(() => {
		if (app.props) knownAdapters = app.props.adapters ?? [];
	});
	let adapterList = $derived(knownAdapters ?? []);
	// an adapter the request asks that the list doesn't hold: offered so the
	// select shows it -- before /props loads, one the request still sends --
	// and said stale once /props has said the server lacks it (#1182)
	let adapterUnlisted = $derived(
		!!app.request.adapter && !adapterList.includes(String(app.request.adapter))
	);
	let adapterStale = $derived(
		adapterUnlisted && !keptAdapter(String(app.request.adapter), knownAdapters)
	);
	let vaeList = $derived(app.props?.models.vae ?? []);
	let taskType = $derived(app.request.task_type || d?.task_type || '');
	let dp = $derived(
		app.props?.presets
			? String(app.request.synth_model || '').includes('turbo')
				? app.props.presets.turbo
				: app.props.presets.sft
			: null
	);
	// the tasks the engine lists, with what each reads (cadenza-audio #1124);
	// before /props has loaded, the form's own names, and no track cleared
	// the last rows /props gave, kept through a poll that fails (which
	// clears app.props), so the track and codes rules hold mid-session
	let knownTasks = $state<AceTaskInfo[]>([]);
	$effect(() => {
		if (app.props?.tasks?.length) knownTasks = app.props.tasks;
	});
	// the takes cap /props says (cli.max_takes), the last it gave kept through
	// a poll that fails, as knownTasks are; undefined until it first loads,
	// and then no batch is built -- nor from a /props that says none, an
	// older server's, said as that (cadenza-audio #1182)
	let maxTakes = $state<number | undefined>(undefined);
	let propsSeen = $state(false);
	$effect(() => {
		if (!app.props) return;
		propsSeen = true;
		// a /props that says no cap clears it: only a failed poll keeps it
		maxTakes = takesCapOf(app.props);
	});
	// a task the request asks that is not among them -- a loaded song's, say
	// -- is offered too, so the select shows the task that will run
	let taskNames = $derived.by(() => {
		const names = knownTasks.length ? knownTasks.map((t) => t.name) : Object.keys(TASK_LABELS);
		return taskType && !names.includes(taskType) ? [...names, taskType] : names;
	});
	let taskInfo = $derived(taskRow(knownTasks, taskType));
	// a task reads a track by its row: until rows have loaded the pills are
	// off, and nothing is cleared, since no row says the task reads none
	let needsTrack = $derived(taskInfo?.reads_track ?? false);
	let singleTrack = $derived(SINGLE_TRACK_TASKS.includes(taskType));

	// DiT input indicators
	// codes as a synth would send them, and holding a code, so the light and
	// the batch agree
	let hasCodes = $derived(holdsCode(codesOf(app.request)) && app.srcSongId == null);
	let hasSrc = $derived(app.srcSongId != null);
	let hasRange = $derived(app.srcRangeStart != null || app.srcRangeEnd != null);
	let hasRef = $derived(app.refSongId != null);

	// instrumental mode: checked when lyrics and language match the convention.
	// any manual edit to either field naturally unchecks via $derived.
	let instrumental = $derived(
		String(app.request.lyrics || '').trim() === '[Instrumental]' &&
			String(app.request.vocal_language || '').trim() === 'unknown'
	);

	function toggleInstrumental() {
		if (formBusy()) return;
		if (instrumental) {
			app.request.lyrics = '';
			app.request.vocal_language = '';
		} else {
			app.request.lyrics = '[Instrumental]';
			app.request.vocal_language = 'unknown';
		}
	}

	// track selection: radio for lego/extract, multi for complete
	let selectedTracks: Set<string> = $state(new Set());

	function toggleTrack(name: string) {
		let next = new Set(selectedTracks);
		if (next.has(name)) {
			next.delete(name);
		} else {
			if (singleTrack) next.clear();
			next.add(name);
		}
		selectedTracks = next;
	}

	// sync set to request string (preserve TRACK_NAMES order)
	$effect(() => {
		app.request.track = TRACK_NAMES.filter((n: string) => selectedTracks.has(n)).join(' | ');
	});

	// clear tracks when task has no use for them, trim to 1 for radio modes
	$effect(() => {
		if (taskInfo && !needsTrack) {
			if (selectedTracks.size > 0) selectedTracks = new Set();
		} else if (singleTrack && selectedTracks.size > 1) {
			selectedTracks = new Set([...selectedTracks].slice(0, 1));
		}
	});

	// the jobs this tab runs, by id: Cancel stops these, not whatever the
	// stored keys -- one for every tab -- hold now (#1344)
	let lmJobId: string | null = null;
	let synthJobId: string | null = null;
	// a Synthesize of this page's runs: its end filters the pending requests
	// by their places, which a resumed LM result written meanwhile would move
	// (#1344). A resumed run's synth writes none.
	let synthesizing = false;

	// each row's Cancel stops its own job: the LM row this tab's LM call and
	// the cards' understands, which hold the LM buttons too; the synth row
	// this tab's synth -- so a reload that resumed both stops the one asked
	// (#1344)
	async function cancelLm() {
		app.lmCancels++;
		const ids = [lmJobId, ...app.understandJobs].filter((id): id is string => id != null);
		const said = (e: unknown) => toast(e instanceof Error ? e.message : String(e));
		await Promise.all(ids.map((id) => cancelJob(id).catch(said)));
	}

	async function cancelSynth() {
		app.synthCancels++;
		if (synthJobId)
			await cancelJob(synthJobId).catch((e: unknown) =>
				toast(e instanceof Error ? e.message : String(e))
			);
	}

	// on mount: resume polling for any pending jobs in localStorage.
	onMount(() => {
		// an understand a reload or a navigation cut off: its card never
		// hears its result, so it is stopped, not left holding the LM unseen
		// (#1344). One cut off while its audio still uploaded was never
		// recorded. Said only for those still running.
		void scansCutOff().then(async (cutOff) => {
			const outcomes = await Promise.all(
				cutOff.map((id) => stopJob(id).catch(() => 'failed' as const))
			);
			const stopped = outcomes.filter((o) => o === 'stopped').length;
			const failed = outcomes.filter((o) => o === 'failed').length;
			const analyses = (n: number) => (n === 1 ? 'A song analysis' : `${n} song analyses`);
			if (stopped > 0)
				toast(
					`${analyses(stopped)} the last page load cut off ${stopped === 1 ? 'was' : 'were'} stopped: analyse again.`
				);
			if (failed > 0)
				toast(`${analyses(failed)} the last page load cut off couldn't be stopped and may run on.`);
		});
		// the LM jobs and synth runs no live page runs -- a reload's, a closed
		// tab's -- each claimed by this page before it is resumed, so a tab
		// never resumes another live tab's (#1344). The claims wait a little
		// for a reload's old page to let go, so a job this page started
		// meanwhile may be running: what would write over it is left, its key
		// kept for a later load.
		//
		// LM: its results recorded with the model it was sent with. One is
		// resumed into the form, unless something else writes it now; any
		// more a load finds -- each a closed tab's, the form already resumed
		// over -- are stopped, unheard, as a cut-off understand is.
		//
		// What writes the form or the pending requests as it ends, or reads
		// them by their places: an LM call, an understand, this page's own
		// Synthesize. A resume that would write over them is left
		const formWriting = () => app.lmBusy || app.scans > 0 || synthesizing;
		let lmResumed = false;
		const lmClaims = claimLmRuns(formNow, async (run, lmJob, finished) => {
			// a running job is left for a later load; a finished one's kept
			// result is dropped, as a Synthesize or a new composition drops
			// this tab's own: the form has moved on past it (#1344 item 14)
			if (formWriting()) {
				if (finished) run.clear();
				return;
			}
			if (lmResumed) {
				run.clear();
				if (!finished) await stopJob(lmJob.id).catch(() => {});
				return;
			}
			app.lmBusy = true;
			lmJobId = lmJob.id;
			try {
				const asked = { caption: '', lm_model: lmJob.lm_model } as AceRequest;
				await finishLm(run, lmJob, asked);
				// its results in the form: any more found are stopped
				lmResumed = true;
			} catch {
				// failed or cancelled, its key cleared; or its result fetch
				// failed, its key kept
			} finally {
				app.lmBusy = false;
				lmJobId = null;
			}
		});

		// synth: each run's takes kept, and its compositions still to send
		// put back as pending (cadenza-audio #1162) -- once every LM run this
		// load found has been resumed or left, so none writes its results
		// over them after, and unless something writes the form now: then
		// they stay saved, for a later load
		const restoreRest = async (run: Run<PendingJob>, synthJob: PendingJob) => {
			if (synthJob.rest?.length) await lmClaims.catch(() => {});
			if (synthJob.rest?.length && formWriting()) {
				run.save({ ...synthJob, id: '', tracks: [] });
				return;
			}
			run.clear();
			restorePending(synthJob.rest);
		};
		void claimSynthRuns(async (run, synthJob) => {
			if (!synthJob.id) {
				// a run between two of its jobs: none to poll
				await restoreRest(run, synthJob);
				return;
			}
			if (app.synthBusy) return;
			app.synthBusy = true;
			synthJobId = synthJob.id;
			try {
				await pollJob(synthJob.id);
				synthJobId = null;
				const { audios, latents } = await jobResultBlobs(synthJob.id);
				await keepTakes(audios, latents, synthJob.tracks, synthJob);
				app.songs = (await getAllSongs()).reverse();
			} catch {
				// failed, cancelled or unfetched: its key goes, as before
			} finally {
				app.synthBusy = false;
				synthJobId = null;
				await restoreRest(run, synthJob);
			}
		});
	});

	function reset() {
		if (formBusy()) return;
		app.name = '';
		setRequest({ caption: '' });
		app.pendingRequests = [];
		app.pendingIndex = 0;
		selectedTracks = new Set();
	}

	function saveAs(format: 'json' | 'yaml') {
		const req = asSent(buildRequest());
		const text = format === 'json' ? JSON.stringify(req, null, 2) : yamlStringify(req);
		const mime = format === 'json' ? 'application/json' : 'application/x-yaml';
		const blob = new Blob([text], { type: mime });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		const safe = app.name.replace(/[\\/:*?"<>|\x00-\x1f]/g, '') || 'request';
		a.download = `${safe}.${format}`;
		a.click();
		URL.revokeObjectURL(url);
	}

	// Open is never held: an audio or .vae file only adds a card (its name
	// guarded at its end), and a prompt file checks the form is free once it
	// is read (#1344)
	function importJson() {
		fileInput.click();
	}

	function onFileSelected(e: Event) {
		const input = e.target as HTMLInputElement;
		const file = input.files?.[0];
		if (!file) return;
		// reset so the same file can be re-opened
		input.value = '';

		const ext = file.name.split('.').pop()?.toLowerCase() || '';

		// JSON and YAML share the same load path: parse, push the request into
		// the form, and use the file basename as app.name. Adding a new text
		// format later is one entry in the table.
		const parsers: Record<string, (s: string) => AceRequest> = {
			json: JSON.parse,
			yml: yamlParse,
			yaml: yamlParse
		};
		const parse = parsers[ext];
		if (parse) {
			file
				.text()
				.then((text) => {
					// an LM call or an understand took the form while the file was
					// read: not written over (#1344)
					if (formBusy()) {
						toast('Busy: open the prompt again once the run ends');
						return;
					}
					const parsed = parse(text) as any;

					// optional title field: lets a LLM authored YAML/JSON pre-fill
					// the song name on import. Stripped before setRequest.
					const importedName =
						typeof parsed?.title === 'string' && parsed.title.trim() ? parsed.title.trim() : '';
					delete parsed.title;
					setRequest(parsed as AceRequest);
					app.name = importedName || file.name.replace(/\.(json|ya?ml)$/i, '') || 'Imported';
					app.pendingRequests = [];
					app.pendingIndex = 0;
				})
				.catch(() => {
					toast(`Invalid ${ext.toUpperCase()} file`);
				});
			return;
		}

		// MP3 or WAV: create song card (audio only, use Scan for metadata)
		if (ext === 'mp3' || ext === 'wav') {
			openAudio(file, ext);
			return;
		}

		// VAE latents: decode through /vae to obtain the audio, create a
		// card already populated with both blobs (latents badge lit on day one).
		if (ext === 'vae') {
			openLatents(file);
			return;
		}

		toast('Unsupported file type: ' + ext);
	}

	// open audio file: create song card with audio only (no server call).
	// use Scan on the card to analyze metadata.
	async function openAudio(file: File, ext: string) {
		// the form's name as Open found it: renamed at the end only if nothing
		// -- an understand, the user's typing -- named it meanwhile (#1344)
		const named = app.name;
		const blob = new Blob([await file.arrayBuffer()], {
			type: ext === 'wav' ? 'audio/wav' : 'audio/mpeg'
		});
		const name = file.name.replace(/\.(mp3|wav)$/i, '') || 'Imported';
		const song: Song = {
			name,
			format: ext,
			created: Date.now(),
			caption: '',
			seed: 0,
			duration: 0,
			request: { caption: '' },
			audio: blob
		};
		song.id = await putSong(song);
		app.songs.unshift(song);
		// the form's name, unless an LM call or an understand holds the form,
		// or something named it meanwhile (#1344)
		if (!formBusy() && app.name === named) app.name = name;
		toast('Opened: ' + name, 4000, true);
	}

	// open VAE latents file: validate framing client-side, post to /vae
	// to render the audio, then create a card with both blobs ready to use.
	// Same final shape as openAudio plus the latents attached, so cover-nofsq
	// against this card skips the VAE encode from the very first run.
	async function openLatents(file: File) {
		const named = app.name; // as openAudio's
		const buf = await file.arrayBuffer();
		if (buf.byteLength === 0 || buf.byteLength % 256 !== 0) {
			toast('Invalid .vae file: size must be a multiple of 256 bytes (64 channels x f32)');
			return;
		}
		const T = buf.byteLength / 256;
		if (T > 15000) {
			toast('Invalid .vae file: too long (max 15000 frames = 10 min)');
			return;
		}
		const latentsBlob = new Blob([buf], { type: 'application/octet-stream' });
		const name = file.name.replace(/\.vae$/i, '') || 'Imported';
		try {
			const jobId = await vaeDecode(latentsBlob, app.request);
			await pollJob(jobId);
			const { audios } = await jobResultBlobs(jobId);
			if (!audios.length) throw new Error('Decode returned no audio');
			const song: Song = {
				name,
				format: app.format,
				created: Date.now(),
				caption: '',
				seed: 0,
				duration: 0,
				request: { caption: '' },
				audio: audios[0],
				latents: latentsBlob
			};
			song.id = await putSong(song);
			app.songs.unshift(song);
			// the form's name, unless an LM call or an understand holds the form,
			// or something named it during the decode (#1344)
			if (!formBusy() && app.name === named) app.name = name;
			toast('Opened: ' + name, 4000, true);
		} catch (e: unknown) {
			toast(e instanceof Error ? e.message : String(e));
		}
	}

	// snapshot app.request into a clean AceRequest with proper types.
	// bind:value guarantees app.request always matches the DOM.
	function buildRequest(): AceRequest {
		const out = buildSparse(app.request);
		if (out.adapter && !keptAdapter(String(out.adapter), knownAdapters)) delete out.adapter;
		return out;
	}

	// save current form edits back into pendingRequests[pendingIndex]
	function savePending() {
		if (app.pendingRequests.length > 0 && app.pendingIndex < app.pendingRequests.length) {
			app.pendingRequests[app.pendingIndex] = savedPending(
				app.pendingRequests[app.pendingIndex],
				buildRequest()
			);
		}
	}

	// load pendingRequests[index] into the form.
	// synth params are form-global, not per-pending: preserve them across switches.
	function loadPending(index: number) {
		const r = app.pendingRequests[index];
		setRequest(withCurrentSettings(r, app.request));
		app.pendingIndex = index;
	}

	// switch to a different pending composition (saves current edits first)
	function switchPending(delta: number) {
		if (formBusy() || app.synthBusy) return;
		const next = app.pendingIndex + delta;
		if (next < 0 || next >= app.pendingRequests.length) return;
		savePending();
		loadPending(next);
	}

	// An LM job run to its end, a call's or a resumed one's: polled, and its
	// results put in the form, `asked` -- what it was sent, whose LM model
	// they record -- composing them. Its run's key goes with it: a job that
	// failed or was cancelled is none to resume, cleared, and throws; one
	// that finished keeps its key until its result is read, held to the form
	// as it is then and aged from then, so a fetch the network dropped can
	// still be resumed by a later load (#1344).
	async function finishLm(run: Run<KeptLmJob>, job: LmJob, asked: AceRequest) {
		try {
			await pollJob(job.id);
		} catch (e) {
			run.clear();
			throw e;
		}
		markLmJobFinished(run, job, formNow());
		const results = await jobResultJson(job.id);
		run.clear();
		// no result leaves the pending requests as they are
		if (results.length > 0) {
			app.pendingRequests = results.map((r) => composedOf(r, asked));
			app.pendingIndex = 0;
			setRequest(withCurrentSettings(results[0], app.request));
		}
	}

	// shared: call an LM endpoint via the job system and load results into the form.
	async function lmCall(fn: (req: AceRequest) => Promise<string>) {
		if (pipelineLocked) return;
		app.lmBusy = true;
		const cancels = app.lmCancels;
		let run: Run<KeptLmJob> | null = null;
		try {
			const req = buildRequest();
			req.audio_codes = '';
			const jobId = await fn(req);
			lmJobId = jobId;
			// a Cancel pressed while it was sent: stopped now, its id known, and
			// no key saved for a reload to resume, as a synth's
			if (app.lmCancels !== cancels) {
				await cancelJob(jobId);
				toast('Cancelled');
				return;
			}
			// its own key, held by this page while it runs (#1344)
			run = await startLmRun();
			const job = { id: jobId, lm_model: req.lm_model };
			run.save(job);
			await finishLm(run, job, req);
		} catch (e: unknown) {
			toast(e instanceof Error ? e.message : String(e));
		} finally {
			run?.end();
			app.lmBusy = false;
			lmJobId = null;
		}
	}

	// Dice: pick a random example prompt and fill the caption
	function dice() {
		setRequest(rollDice());
	}

	// Inspire: short caption -> fresh metadata + lyrics (no audio codes)
	async function inspire() {
		await lmCall(lmSubmitInspire);
	}

	// Format: caption + lyrics -> metadata + lyrics (no audio codes)
	async function format() {
		await lmCall(lmSubmitFormat);
	}

	// Compose: send form to LM, store all enriched results for batch synth.
	// The LM preserves user-provided fields and fills the rest independently
	// per batch item. Each result is a complete standalone request.
	async function compose() {
		await lmCall(lmSubmit);
	}

	// POST /synth: send pending requests (or current form) to the server.
	// synth params (batch, seed, steps, CFG, shift) come from the form, not from pending.
	// server groups by request and expands synth_batch_size for GPU batching.
	// webui resolves seeds and predicts the expanded list for SongCard mapping.
	// A text2music batch has one duration, so the requests go as one /synth
	// per duration, one after another (durationGroups, cadenza-audio #1162).
	async function synthesize() {
		if (pipelineLocked) return;
		app.synthBusy = true;
		synthesizing = true;
		const cancels = app.synthCancels;
		const usingPending = app.pendingRequests.length > 0;
		// the requests whose takes came back, by index, so a run stopped
		// partway keeps pending only those still to make
		const made = new Set<number>();
		let saved: Run<PendingJob> | null = null;
		try {
			savePending();
			const reqs: AceRequest[] = usingPending
				? $state.snapshot(app.pendingRequests)
				: [buildRequest()];
			const rule = frameRuleOf(app.props);

			// the form's synth sections are the batch's: every request sends
			// exactly them, a field cleared after Compose included, not the
			// copy the LM echoed into a pending request -- a server refuses a
			// batch whose requests differ in a setting it shares (#1164). The
			// server expands each by synth_batch_size; `expanded` predicts
			// the takes, for the song cards (#1175). Every group is built
			// first, so a refusal sends none of them.
			const groups = durationGroups(reqs, batchTask(app.request), knownTasks);
			const batches: SynthGroup[] = [];
			for (const indices of groups) {
				const batch = buildSynthBatch(
					indices.map((i) => reqs[i]),
					app.request,
					knownAdapters,
					() => Math.floor(Math.random() * 0x100000000),
					knownTasks,
					maxTakes,
					rule
				);
				if (typeof batch === 'string') {
					toast(batch === NO_TAKES_CAP ? noTakesCapWords(propsSeen) : batch);
					return;
				}
				batches.push({ batch, pending: indices.map((i) => reqs[i]) });
			}
			// the run's own key, held by this page while it runs (#1344)
			saved = await startSynthRun();
			await runSynthGroups(batches, runOfForm(), saved, cancels, (g) => {
				for (const i of groups[g]) made.add(i);
			});
		} catch (e: unknown) {
			toast(e instanceof Error ? e.message : String(e));
		} finally {
			if (usingPending && made.size > 0) {
				// the compositions made leave pending; any a stopped run did
				// not reach stay, to synthesize again. The form keeps the one
				// it shows, edits and all, unless that one was made: then it
				// shows the first left
				const shown = app.pendingIndex;
				app.pendingRequests = app.pendingRequests.filter((_, i) => !made.has(i));
				if (app.pendingRequests.length === 0) app.pendingIndex = 0;
				else if (made.has(shown)) loadPending(0);
				else app.pendingIndex = [...Array(shown).keys()].filter((i) => !made.has(i)).length;
			}
			saved?.end();
			synthesizing = false;
			app.synthBusy = false;
			synthJobId = null;
		}
	}

	// what a synth run sends besides its requests, taken once, as Synthesize
	// is pressed, so a later job is sent as the first was whatever the form
	// does meanwhile (cadenza-audio #1162)
	// one job of a run: its batch, and the pending compositions it makes
	interface SynthGroup {
		batch: SynthBatch;
		pending: AceRequest[];
	}

	interface SynthRun {
		name: string;
		format: string;
		variant: string;
		srcSongId: number | null;
		refSongId: number | null;
		// whether the task reads its source card: one it doesn't, deleted
		// meanwhile, stops nothing
		readsSource: boolean;
	}

	function runOfForm(): SynthRun {
		// extract DiT variant from model filename
		// "acestep-v15-xl-turbo-Q8_0.gguf" -> "xl-turbo"
		const model = String(app.request.synth_model || '');
		const vm = model.match(/^acestep-v15-(.+?)-(Q\d.*|BF16)\.gguf$/);
		return {
			name: app.name || 'Untitled',
			format: app.format,
			variant: vm ? vm[1] : '',
			srcSongId: app.srcSongId ?? null,
			refSongId: app.refSongId ?? null,
			readsSource: taskRow(knownTasks, batchTask(app.request))?.needs_source ?? true
		};
	}

	// a run's compositions still to send, from a key a reload found, put back
	// as pending and said: a Synthesize sends them, and nothing is sent no
	// one asked of this page -- another tab's run, a run left days ago
	// (cadenza-audio #1162)
	function restorePending(rest: AceRequest[] | undefined) {
		if (!rest?.length) return;
		const had = app.pendingRequests.length;
		app.pendingRequests = [...app.pendingRequests, ...rest];
		if (had === 0) loadPending(0);
		toast(
			`${rest.length} composition${rest.length === 1 ? '' : 's'} of another length ${rest.length === 1 ? 'was' : 'were'} not sent: Synthesize to make ${rest.length === 1 ? 'it' : 'them'}.`
		);
	}

	// a job's takes, kept as songs; each new song's id set
	async function keepTakes(
		audios: Blob[],
		latents: (Blob | null)[],
		tracks: PendingJob['tracks'],
		run: { name: string; format: string }
	): Promise<Song[]> {
		const now = Date.now();
		const kept: Song[] = [];
		for (let i = audios.length - 1; i >= 0; i--) {
			const t = tracks[i] || {
				caption: '',
				seed: 0,
				duration: 0,
				task: '',
				request: { caption: '' }
			};
			const song = {
				name: run.name,
				format: run.format,
				created: now + i,
				caption: t.caption,
				seed: t.seed,
				duration: t.duration,
				request: t.request,
				audio: audios[i],
				latents: latents[i]
			} as Song;
			song.id = await putSong(song);
			kept.push(song);
		}
		return kept;
	}

	// a run's jobs, one per group, in turn: each submitted, polled, and its
	// takes kept, its key saved with the compositions still to send, so a
	// reload puts them back as pending -- between two jobs too, under a key
	// with no job. A Cancel stops the rest; a card the run sends that was
	// deleted meanwhile stops it, said. `done` is told each group made.
	async function runSynthGroups(
		groups: SynthGroup[],
		run: SynthRun,
		saved: Run<PendingJob>,
		cancels: number,
		done?: (group: number) => void
	) {
		const restAfter = (g: number) => groups.slice(g + 1).flatMap((x) => x.pending);
		for (const [g, { batch }] of groups.entries()) {
			const { toSend, expanded } = batch;
			// a Cancel pressed between two jobs stops the rest, and leaves no
			// key: what it stopped is still pending here
			if (app.synthCancels !== cancels) {
				saved.clear();
				toast('Cancelled');
				return;
			}
			// find source audio (cover/lego/repaint) and reference audio (timbre)
			const card = (id: number | null) => (id != null ? app.songs.find((s) => s.id === id) : null);
			const srcSong = card(run.srcSongId);
			const refSong = card(run.refSongId);
			if (
				(run.readsSource && run.srcSongId != null && !srcSong) ||
				(run.refSongId != null && !refSong)
			) {
				saved.clear();
				throw new Error(
					g > 0
						? 'A card this synth sends was deleted: the rest of it was not sent.'
						: 'A card this synth sends was deleted: nothing was sent.'
				);
			}

			// submit job, poll until done, fetch result. When the source song
			// or timbre reference already carries cached latents, we upload
			// those instead of the audio: the server skips the matching VAE
			// encode entirely. A run of several durations sends them with
			// each job, and an uncached one is decoded by each.
			const jobId =
				srcSong || refSong
					? await synthSubmitWithAudio(
							toSend,
							srcSong?.latents ? null : (srcSong?.audio ?? null),
							srcSong?.latents ?? null,
							refSong?.latents ? null : (refSong?.audio ?? null),
							refSong?.latents ?? null,
							run.format
						)
					: await synthSubmit(toSend, run.format);
			// sent: a finished LM job's kept result is not resumed over the form
			// after the form has gone (#1344)
			clearFinishedLmJobs();
			synthJobId = jobId;
			// a Cancel pressed while it uploaded: stopped now, its id known, and
			// no key left for a reload to resume
			if (app.synthCancels !== cancels) {
				saved.clear();
				await cancelJob(jobId);
				toast('Cancelled');
				return;
			}
			const tracks = expanded.map((r) => ({
				caption: r.caption || '',
				seed: r.seed || 0,
				duration: r.duration || 0,
				task: r.task_type || 'text2music',
				request: r
			}));
			const job = { name: run.name, format: run.format, variant: run.variant };
			saved.save({ id: jobId, ...job, tracks, rest: restAfter(g) });
			// as lmCall: a job that failed or was cancelled is none to resume
			try {
				await pollJob(jobId);
			} catch (e) {
				saved.clear();
				throw e;
			}
			// done: a Cancel now has no job to stop
			synthJobId = null;
			const { audios, latents } = await jobResultBlobs(jobId);
			// kept, the key goes: to the next job's, or one with no job that
			// holds what is still to send, or none
			const rest = restAfter(g);
			if (rest.length > 0) saved.save({ id: '', ...job, tracks: [], rest });
			else saved.clear();
			// first take first, as the cards list them
			app.songs.unshift(...(await keepTakes(audios, latents, tracks, run)).reverse());
			done?.(g);
		}
		saved.clear();
	}

	function clearMetadata() {
		if (formBusy()) return;
		clearSection(app.request, 'metadata');
	}

	function clearFlowMatching() {
		if (formBusy()) return;
		clearSection(app.request, 'flow');
		app.srcRangeStart = null;
		app.srcRangeEnd = null;
	}

	function clearAdvanced() {
		if (formBusy()) return;
		clearSection(app.request, 'advanced');
	}

	function clearAdvancedLm() {
		if (formBusy()) return;
		clearSection(app.request, 'lm');
	}

	function ph(v: unknown): string {
		return v != null ? String(v) : '';
	}
</script>

<form class="request-form" onsubmit={(e) => e.preventDefault()}>
	<input
		type="file"
		accept=".json,.yml,.yaml,.mp3,.wav,.vae"
		bind:this={fileInput}
		onchange={onFileSelected}
		hidden
	/>
	<div class="toolbar">
		<button
			type="button"
			onclick={importJson}
			title="Open JSON/YAML prompt, MP3, WAV or VAE latents"><FolderOpen size={14} /> Open</button
		>
		<button
			type="button"
			onclick={() => (saveFormatOpen = true)}
			title="Save prompt as JSON or YAML"><Download size={14} /> Save</button
		>
		<button type="button" disabled={formBusy()} onclick={reset} title="Reset prompt"
			><RotateCcw size={14} /> Reset</button
		>
	</div>

	<details>
		<summary>Models</summary>
		<div class="details-body">
			<div class="model-row">
				<span class="model-label">LM</span>
				<select
					class="model-select"
					bind:value={app.request.lm_model}
					title="Language Model for Inspire, Format and Compose. Scanned from --models directory at startup."
				>
					{#each lmModels as name}
						<option value={name}>{name}</option>
					{/each}
				</select>
			</div>
			<div class="model-row">
				<span class="model-label">DiT</span>
				<select
					class="model-select"
					bind:value={app.request.synth_model}
					title="Diffusion Transformer for Synthesize. Scanned from --models directory at startup."
				>
					{#each ditModels as name}
						<option value={name}>{name}</option>
					{/each}
				</select>
			</div>
			<div class="model-row">
				<span class="model-label">LoRA</span>
				<select
					class="model-select"
					bind:value={app.request.adapter}
					title="Adapter merged into DiT at load time. Must match the exact DiT it was trained on. Scanned from --adapters directory. Supports LoRA as a ComfyUI single .safetensors or a PEFT directory with adapter_model.safetensors and adapter_config.json."
				>
					<option value="">Disabled</option>
					{#if adapterUnlisted}
						<option value={app.request.adapter} disabled
							>{app.request.adapter}{adapterStale ? ' (not on the server)' : ''}</option
						>
					{/if}
					{#each adapterList as name}
						<option value={name}>{name}</option>
					{/each}
				</select>
				<input
					type="text"
					class="batch-input"
					placeholder="1.0"
					bind:value={app.request.adapter_scale}
					title="Adapter scale factor. Lower if you hear structured noise or artifacts. Raise for stronger effect."
				/>
			</div>
			<div class="model-row">
				<span class="model-label">VAE</span>
				<select
					class="model-select"
					bind:value={app.request.vae}
					title="Variational Auto-Encoder for audio <-> latent conversion. Scanned from --models directory at startup."
				>
					{#each vaeList as name}
						<option value={name}>{name}</option>
					{/each}
				</select>
			</div>
		</div>
	</details>

	<div class="section-title">Name</div>
	<input type="text" bind:value={app.name} placeholder="Untitled" />

	<div class="section-title caption-header">
		Caption
		<label
			class="header-toggle"
			title="Lock caption: LM keeps your text intact (skips CoT caption refinement)"
		>
			<input
				type="checkbox"
				checked={!app.request.use_cot_caption}
				onchange={(e) => (app.request.use_cot_caption = !e.currentTarget.checked)}
			/> Lock
		</label>
	</div>
	<textarea
		rows="8"
		placeholder="Upbeat pop rock with driving guitars... (the only required field, enriched by the LM unless all prompt fields are filled.)"
		bind:value={app.request.caption}
	></textarea>

	<div class="section-title lyrics-header">
		Lyrics
		<label class="header-toggle" title="Set lyrics to [Instrumental] and language to unknown">
			<input
				type="checkbox"
				checked={instrumental}
				disabled={formBusy()}
				onchange={toggleInstrumental}
			/> Instrumental
		</label>
	</div>
	<textarea
		rows="8"
		placeholder="Write your own lyrics or leave empty to let the LM create them..."
		bind:value={app.request.lyrics}
	></textarea>

	<div class="section-title metadata-header">
		Metadata
		<button
			type="button"
			class="clear-btn"
			disabled={formBusy()}
			title="Clear metadata"
			onclick={clearMetadata}
			aria-label="Clear metadata"
		>
			<X size={20} />
		</button>
	</div>
	<div class="meta-grid">
		<label
			>Language <input
				type="text"
				placeholder={ph(d?.vocal_language)}
				bind:value={app.request.vocal_language}
			/></label
		>
		<label>BPM <input type="text" placeholder={ph(d?.bpm)} bind:value={app.request.bpm} /></label>
		<label
			>Duration <input
				type="text"
				placeholder={ph(d?.duration)}
				bind:value={app.request.duration}
			/></label
		>
		<label
			>Key <input
				type="text"
				placeholder={ph(d?.keyscale)}
				bind:value={app.request.keyscale}
			/></label
		>
		<label
			>Time sig <input
				type="text"
				placeholder={ph(d?.timesignature)}
				bind:value={app.request.timesignature}
			/></label
		>
		<label
			>LM seed <input
				type="text"
				placeholder={ph(d?.lm_seed)}
				bind:value={app.request.lm_seed}
			/></label
		>
	</div>

	<div class="lm-row">
		<button
			type="button"
			disabled={pipelineLocked}
			onclick={dice}
			title="Pick a random example from ACE-Step sample prompts. Use Inspire next to complete missing fields."
			>Dice</button
		>
		<button
			type="button"
			disabled={pipelineLocked}
			onclick={inspire}
			title="Step 1: LM inference to generate metadata and lyrics from your caption. Next: Compose."
			>Inspire</button
		>
		<button
			type="button"
			disabled={pipelineLocked}
			onclick={format}
			title="Step 1: LM inference to format existing lyrics for better generation quality. Next: Compose."
			>Format</button
		>
	</div>

	<details class="has-clear">
		<summary>Advanced LM</summary>
		<button
			type="button"
			class="clear-btn details-clear"
			disabled={formBusy()}
			title="Clear advanced LM"
			onclick={clearAdvancedLm}
			aria-label="Clear advanced LM"
		>
			<X size={20} />
		</button>
		<div class="details-body">
			<div class="meta-grid">
				<label
					>Temperature <input
						type="text"
						placeholder={ph(d?.lm_temperature)}
						bind:value={app.request.lm_temperature}
					/></label
				>
				<label
					>CFG scale <input
						type="text"
						placeholder={ph(d?.lm_cfg_scale)}
						bind:value={app.request.lm_cfg_scale}
					/></label
				>
				<label
					>Top P <input
						type="text"
						placeholder={ph(d?.lm_top_p)}
						bind:value={app.request.lm_top_p}
					/></label
				>
				<label
					>Top K <input
						type="text"
						placeholder={ph(d?.lm_top_k)}
						bind:value={app.request.lm_top_k}
					/></label
				>
			</div>
			<label
				>Negative prompt
				<textarea
					rows="4"
					placeholder="Styles or instruments to steer away from, e.g. saxophone, autotune, screaming, low quality..."
					bind:value={app.request.lm_negative_prompt}
				></textarea>
			</label>
			<label
				>Audio codes
				<textarea
					rows="4"
					placeholder="Filled by Compose. Do not edit unless you know what you are doing."
					bind:value={app.request.audio_codes}
				></textarea>
			</label>
		</div>
	</details>

	<div class="model-row">
		<span class="model-label">Batch</span>
		<input
			type="number"
			class="batch-input"
			min="1"
			max={app.props?.cli?.max_batch}
			placeholder={ph(d?.lm_batch_size)}
			bind:value={app.request.lm_batch_size}
			title="Number of LM variations per Compose. Server must be started with --max-batch N (default 1). Higher values use more VRAM for the KV cache."
		/>
		<span class="spacer"></span>
		<span class="row-label">Pending</span>
		<div class="pending-nav">
			<button
				type="button"
				class="nav-btn"
				disabled={formBusy() || app.synthBusy}
				onclick={() => switchPending(-1)}
				title="Previous pending variation">&lt;</button
			>
			<span class="nav-label"
				>{app.pendingRequests.length > 0 ? app.pendingIndex + 1 : 0} / {app.pendingRequests
					.length}</span
			>
			<button
				type="button"
				class="nav-btn"
				disabled={formBusy() || app.synthBusy}
				onclick={() => switchPending(1)}
				title="Next pending variation">&gt;</button
			>
		</div>
	</div>

	<div class="action-row">
		<button
			type="button"
			disabled={pipelineLocked}
			onclick={compose}
			title="Step 2: LM inference to generate audio codes that drive the flow matching. Next: Synthesize."
			>Compose</button
		>
		<button
			type="button"
			disabled={!app.lmBusy && app.scans === 0}
			onclick={cancelLm}
			title="Cancel the active LM job or song analysis">Cancel</button
		>
	</div>

	<details open>
		<summary>Task</summary>
		<div class="details-body">
			<div class="model-row">
				<span class="model-label">Type</span>
				<select
					class="model-select"
					value={taskType}
					onchange={(e) => {
						app.request.task_type = e.currentTarget.value;
					}}
				>
					{#each taskNames as name (name)}
						<option value={name}
							>{Object.hasOwn(TASK_LABELS, name) ? TASK_LABELS[name] : name}</option
						>
					{/each}
				</select>
			</div>
			<div class="model-row track-row">
				<span class="model-label">Track</span>
				<div class="track-grid">
					{#each TRACK_NAMES as name}
						<button
							type="button"
							class="track-pill"
							class:active={selectedTracks.has(name)}
							disabled={!needsTrack}
							onclick={() => toggleTrack(name)}>{name}</button
						>
					{/each}
				</div>
			</div>
		</div>
	</details>

	<details open class="has-clear">
		<summary>Flow matching parameters</summary>
		<button
			type="button"
			class="clear-btn details-clear"
			disabled={formBusy()}
			title="Clear flow matching parameters"
			onclick={clearFlowMatching}
			aria-label="Clear flow matching parameters"
		>
			<X size={20} />
		</button>
		<div class="details-body">
			<div class="meta-grid">
				<label
					>Steps <input
						type="text"
						placeholder={ph(dp?.inference_steps)}
						bind:value={app.request.inference_steps}
					/></label
				>
				<label
					>Cover strength <input
						type="text"
						placeholder={ph(d?.audio_cover_strength)}
						bind:value={app.request.audio_cover_strength}
					/></label
				>
				<label
					>Cover noise <input
						type="text"
						placeholder={ph(d?.cover_noise_strength)}
						bind:value={app.request.cover_noise_strength}
					/></label
				>
				<label
					>Repaint start <input
						type="text"
						placeholder={ph(d?.repainting_start)}
						value={app.srcRangeStart != null ? Math.round(app.srcRangeStart * 100) / 100 : ''}
						oninput={(e) => {
							const s = e.currentTarget.value.trim();
							app.srcRangeStart =
								s === '' ? null : isNaN(Number(s)) ? app.srcRangeStart : Number(s);
						}}
					/></label
				>
				<label
					>Repaint end <input
						type="text"
						placeholder={ph(d?.repainting_end)}
						value={app.srcRangeEnd != null ? Math.round(app.srcRangeEnd * 100) / 100 : ''}
						oninput={(e) => {
							const s = e.currentTarget.value.trim();
							app.srcRangeEnd = s === '' ? null : isNaN(Number(s)) ? app.srcRangeEnd : Number(s);
						}}
					/></label
				>
				<label
					>CFG scale <input
						type="text"
						placeholder={ph(dp?.guidance_scale)}
						bind:value={app.request.guidance_scale}
					/></label
				>
				<label
					>Shift <input
						type="text"
						placeholder={ph(dp?.shift)}
						bind:value={app.request.shift}
					/></label
				>
				<label
					>Seed <input type="text" placeholder={ph(d?.seed)} bind:value={app.request.seed} /></label
				>
			</div>
		</div>
	</details>

	<details class="has-clear">
		<summary>Advanced and post-processing</summary>
		<button
			type="button"
			class="clear-btn details-clear"
			disabled={formBusy()}
			title="Clear advanced and post-processing"
			onclick={clearAdvanced}
			aria-label="Clear advanced and post-processing"
		>
			<X size={20} />
		</button>
		<div class="details-body">
			<label
				>Custom scheduler <input
					type="text"
					placeholder="Descending floats 1 -> 0, comma-separated"
					bind:value={app.request.custom_timesteps}
				/></label
			>
			<div class="meta-grid">
				<label
					>DCW mode <select
						value={app.request.dcw_mode || d?.dcw_mode || ''}
						onchange={(e) => {
							app.request.dcw_mode = e.currentTarget.value;
						}}
					>
						<option value={DCW_MODE_LOW}>Low</option>
						<option value={DCW_MODE_HIGH}>High</option>
						<option value={DCW_MODE_DOUBLE}>Double</option>
						<option value={DCW_MODE_PIX}>Pix</option>
					</select></label
				>
				<label
					>DCW scaler <input
						type="text"
						placeholder={ph(d?.dcw_scaler)}
						bind:value={app.request.dcw_scaler}
					/></label
				>
				<label
					>DCW high scaler <input
						type="text"
						placeholder={ph(d?.dcw_high_scaler)}
						bind:value={app.request.dcw_high_scaler}
					/></label
				>
				<label
					>Solver <select
						value={app.request.solver || d?.solver || ''}
						onchange={(e) => {
							app.request.solver = e.currentTarget.value;
						}}
					>
						<option value={SOLVER_EULER}>ODE Euler</option>
						<option value={SOLVER_SDE}>SDE Ancestral</option>
						<option value={SOLVER_DPM3M}>DPM++ 3M</option>
						<option value={SOLVER_STORK4}>STORK 4</option>
					</select></label
				>
				<label
					>STORK substeps <input
						type="text"
						placeholder={ph(d?.stork_substeps)}
						bind:value={app.request.stork_substeps}
					/></label
				>
				<label
					>Latent shift <input
						type="text"
						placeholder={ph(d?.latent_shift)}
						bind:value={app.request.latent_shift}
					/></label
				>
				<label
					>Latent rescale <input
						type="text"
						placeholder={ph(d?.latent_rescale)}
						bind:value={app.request.latent_rescale}
					/></label
				>
				<label
					>Peak clip <input
						type="text"
						placeholder={ph(d?.peak_clip)}
						bind:value={app.request.peak_clip}
					/></label
				>
				<label
					>MP3 bitrate <input
						type="text"
						placeholder={ph(d?.mp3_bitrate)}
						bind:value={app.request.mp3_bitrate}
					/></label
				>
			</div>
		</div>
	</details>

	<div class="model-row">
		<span class="model-label">Batch</span>
		<input
			type="number"
			class="batch-input"
			min="1"
			max={batchMax(maxTakes, app.pendingRequests.length)}
			placeholder={ph(d?.synth_batch_size)}
			bind:value={app.request.synth_batch_size}
			title="Number of DiT variations per request. Each uses a consecutive seed."
		/>
		<span class="spacer"></span>
		<span class="model-label">Format</span>
		<select
			bind:value={app.format}
			title="Output audio format. WAV32 outputs raw IEEE float without normalization."
		>
			<option value="mp3">MP3</option>
			<option value="wav16">WAV16</option>
			<option value="wav24">WAV24</option>
			<option value="wav32">WAV32</option>
		</select>
	</div>

	<div class="model-row cond-row">
		<span class="model-label">Cond</span>
		<div class="track-grid">
			<span class="dit-ind" class:on={hasCodes}>LM codes</span>
			<span class="dit-ind" class:on={hasSrc}>Src audio</span>
			<span class="dit-ind" class:on={hasRange}>Range</span>
			<span class="dit-ind" class:on={hasRef}>Timbre ref</span>
		</div>
	</div>

	<div class="action-row">
		<button
			type="button"
			disabled={pipelineLocked}
			onclick={synthesize}
			title="Step 3: DiT flow matching + VAE decoding to synthesize audio from codes. No green indicators above (LM codes, Src audio, Timbre ref)? The DiT will hallucinate freely from your prompt: very creative, but unpredictable."
			>Synthesize</button
		>
		<button
			type="button"
			disabled={!app.synthBusy}
			onclick={cancelSynth}
			title="Cancel the active synth job">Cancel</button
		>
	</div>
</form>

<Dialog bind:open={saveFormatOpen} title="Save format">
	{#snippet actions(close)}
		<DialogButton onclick={close}>Cancel</DialogButton>
		<DialogButton
			onclick={() => {
				saveAs('json');
				close();
			}}>JSON</DialogButton
		>
		<DialogButton
			onclick={() => {
				saveAs('yaml');
				close();
			}}>YAML</DialogButton
		>
	{/snippet}
</Dialog>

<style>
	.request-form {
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
	}
	.toolbar {
		display: flex;
		gap: 0.5rem;
	}
	.toolbar button {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0.3rem;
	}
	label {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		font-size: 0.85rem;
		color: var(--fg-dim);
	}
	.section-title {
		font-size: 0.85rem;
		color: var(--fg);
		font-weight: 600;
		padding: 0.4rem 0 0;
	}
	.lyrics-header,
	.caption-header,
	.metadata-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}
	.header-toggle {
		display: flex;
		flex-direction: row;
		align-items: center;
		gap: 0.25rem;
		font-size: 0.8rem;
		font-weight: 400;
		color: var(--fg-dim);
		cursor: pointer;
	}
	.header-toggle input[type='checkbox'] {
		cursor: pointer;
	}
	.has-clear {
		position: relative;
	}
	.details-clear {
		position: absolute;
		top: 0.4rem;
		right: 0;
	}
	.clear-btn {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		padding: 0;
		border: none;
		background: transparent;
		color: var(--fg-dim);
		cursor: pointer;
		line-height: 0;
	}
	.clear-btn:hover {
		color: var(--fg);
	}
	textarea,
	input[type='text'],
	input[type='number'],
	select {
		font-family: inherit;
		font-size: 0.9rem;
		padding: 0.4rem 0.5rem;
		border: 1px solid var(--border);
		border-radius: 4px;
		background: var(--bg-input);
		color: var(--fg);
		resize: vertical;
	}
	textarea:focus,
	input:focus {
		outline: 2px solid var(--focus);
		outline-offset: -1px;
	}
	.meta-grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(8rem, 1fr));
		gap: 0.5rem;
	}
	details summary {
		cursor: pointer;
		font-size: 0.85rem;
		color: var(--fg);
		font-weight: 600;
		padding: 0.4rem 0;
	}
	details summary:hover {
		color: var(--fg);
	}
	.details-body {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		padding: 0.25rem 0 0.5rem;
	}
	.model-row {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}
	.model-label {
		font-size: 0.85rem;
		color: var(--fg-dim);
		flex-shrink: 0;
		min-width: 2rem;
	}
	.model-select {
		flex: 1;
		min-width: 0;
	}
	.spacer {
		flex: 1;
	}
	.row-label {
		font-size: 0.85rem;
		color: var(--fg-dim);
	}
	.batch-input {
		padding: 0.2rem 0.3rem;
		font-size: 0.8rem;
		border: 1px solid var(--border);
		border-radius: 4px;
		background: var(--bg-input);
		color: var(--fg);
	}
	input.batch-input {
		width: 3rem;
		text-align: center;
	}
	.pending-nav {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.nav-btn {
		padding: 0.4rem 0.4rem !important;
		font-size: 0.75rem !important;
		min-width: 0 !important;
	}
	.nav-label {
		font-size: 0.75rem;
		font-family: monospace;
		color: var(--fg);
	}
	button {
		padding: 0.5rem 1rem;
		border: 1px solid var(--border);
		border-radius: 4px;
		background: var(--bg-btn);
		color: var(--fg);
		cursor: pointer;
		font-size: 0.85rem;
	}
	button:hover:not(:disabled) {
		background: var(--bg-btn-hover);
	}
	button:disabled {
		opacity: 0.4;
	}
	.dit-ind {
		padding: 0.15rem 0.4rem;
		border-radius: 4px;
		font-size: 0.8rem;
		white-space: nowrap;
		background: var(--bg-err, #c0392b);
		color: #fff;
		opacity: 0.6;
		text-align: center;
		flex: 1;
	}
	.dit-ind.on {
		background: var(--bg-ok, #27ae60);
		opacity: 1;
	}
	.track-row,
	.cond-row {
		align-items: flex-start;
	}
	.track-row .model-label,
	.cond-row .model-label {
		padding-top: 0.2rem;
	}
	.track-grid {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
		flex: 1;
	}
	.track-pill {
		padding: 0.2rem 0.5rem;
		border: 1px solid var(--border);
		border-radius: 4px;
		font-size: 0.8rem;
		font-family: inherit;
		cursor: pointer;
		background: var(--bg-input);
		color: var(--fg-dim);
		text-align: center;
		flex: 1;
		max-width: 33%;
	}
	.track-pill.active {
		background: var(--bg-btn-hover);
		color: var(--fg);
		border-color: var(--focus);
	}
	.lm-row {
		display: flex;
		gap: 0.5rem;
	}
	.lm-row button {
		flex: 1;
	}
	.action-row {
		display: flex;
		gap: 0.5rem;
	}
	.action-row button {
		flex: 1;
	}
</style>
