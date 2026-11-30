import type { AceRequest, AceProps, Song } from './types.js';

const STORAGE_KEY = 'ace';

interface Saved {
	name: string;
	volume: number;
	format: string;
	dark: boolean;
	logsOpen: boolean;
	request: AceRequest;
}

function load(): Saved {
	try {
		const raw = localStorage.getItem(STORAGE_KEY);
		if (raw) {
			const parsed = JSON.parse(raw);
			return {
				name: parsed.name || '',
				volume: parsed.volume ?? 0.5,
				format: ['mp3', 'wav16', 'wav24', 'wav32'].includes(parsed.format) ? parsed.format : 'mp3',
				dark: parsed.dark ?? true,
				logsOpen: parsed.logsOpen ?? true,
				request: parsed.request || { caption: '', use_cot_caption: true }
			};
		}
	} catch {
		// corrupt or unavailable
	}
	return {
		name: '',
		volume: 0.5,
		format: 'mp3',
		dark: false,
		logsOpen: true,
		request: { caption: '', use_cot_caption: true }
	};
}

const saved = load();

export const app = $state({
	name: saved.name,
	volume: saved.volume,
	format: saved.format,
	dark: saved.dark,
	logsOpen: saved.logsOpen,
	request: saved.request as AceRequest,
	songs: [] as Song[],
	props: null as AceProps | null,
	toast: '' as string,
	toastOk: false,
	pendingRequests: [] as AceRequest[],
	pendingIndex: 0,
	refSongId: null as number | null,
	srcSongId: null as number | null,
	srcRangeStart: null as number | null,
	srcRangeEnd: null as number | null,
	// what writes the form or the pending requests as it ends -- an LM call
	// the form runs, the understands song cards run, a synth, which clears
	// the pending requests -- so none starts while another runs
	// (cadenza-audio #1344). Not saved.
	lmBusy: false,
	synthBusy: false,
	scans: 0,
	// the server's jobs for the understands song cards run, by id, for the
	// LM row's Cancel to stop (cadenza-audio #1344)
	understandJobs: [] as string[],
	// a count of Cancels pressed, by row: a call notes it as it starts, and
	// one pressed before its job had an id -- while its request uploads --
	// cancels the job the moment the id comes (#1344)
	lmCancels: 0,
	synthCancels: 0,
	// setRequest's writes, counted: a late end -- Open's decode -- names the
	// form only if none came while it waited (#1344)
	formWrites: 0
});

let toastTimer = 0;

export function toast(msg: string, ms = 4000, ok = false) {
	clearTimeout(toastTimer);
	app.toast = msg;
	app.toastOk = ok;
	toastTimer = setTimeout(() => {
		app.toast = '';
	}, ms) as unknown as number;
}

// overwrite app.request, preserving model routing fields unless the
// incoming request provides them (non-empty string / non-null number).
export function setRequest(incoming: AceRequest) {
	if (!incoming.synth_model) incoming.synth_model = app.request.synth_model;
	if (!incoming.lm_model) incoming.lm_model = app.request.lm_model;
	if (!incoming.adapter) incoming.adapter = app.request.adapter;
	if (incoming.adapter_scale == null) incoming.adapter_scale = app.request.adapter_scale;
	if (!incoming.vae) incoming.vae = app.request.vae;
	if (incoming.use_cot_caption === undefined) incoming.use_cot_caption = true;
	app.request = incoming;
	app.formWrites++;
	app.srcRangeStart = incoming.repainting_start ?? null;
	app.srcRangeEnd = incoming.repainting_end ?? null;
}

// sync srcRange to request fields (srcRange is the UI source of truth,
// request fields are the serialization layer read by FIELDS helpers)
$effect.root(() => {
	$effect(() => {
		app.request.repainting_start = app.srcRangeStart ?? undefined;
		app.request.repainting_end = app.srcRangeEnd ?? undefined;
	});
});

// persist on every change, written to storage at most once an animation
// frame: a drag of the source's region changes the request on every pointer
// move, some 120 writes a second (cadenza-audio #1182). Only the write is
// held back: the JSON is still built on each change, since reading the state
// whole is what makes the effect see a nested field change. A hidden page
// runs no animation frame, so a change made while hidden is written at once,
// and one still due as the page hides or is left is written then.
let unsaved: string | null = null;
let saveQueued = 0;
let saveWarned = false;
function saveNow() {
	cancelAnimationFrame(saveQueued);
	saveQueued = 0;
	if (unsaved == null) return;
	try {
		localStorage.setItem(STORAGE_KEY, unsaved);
	} catch (e) {
		// full or blocked, as load() allows for: the page goes on, unsaved
		// (cadenza-audio #1182)
		if (!saveWarned) console.warn('ace: could not save the settings', e);
		saveWarned = true;
	}
	unsaved = null;
}
addEventListener('pagehide', saveNow);
document.addEventListener('visibilitychange', () => {
	if (document.hidden) saveNow();
});
$effect.root(() => {
	$effect(() => {
		const data: Saved = {
			name: app.name,
			volume: app.volume,
			format: app.format,
			dark: app.dark,
			logsOpen: app.logsOpen,
			request: app.request
		};
		unsaved = JSON.stringify(data);
		if (document.hidden) saveNow();
		else if (!saveQueued) saveQueued = requestAnimationFrame(saveNow);
	});
});

// an LM call or a card's understand runs: each writes the form and the
// pending requests as it ends, so what else writes the form -- a card's
// Edit prompt, Open, Reset, a section's Clear, the pending switch --
// waits, rather than be written over a moment later (cadenza-audio
// #1344). A synth leaves the form, but clears the pending requests as it
// ends, so the pending switch waits for one too.
export function formBusy(): boolean {
	return app.lmBusy || app.scans > 0;
}
