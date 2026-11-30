// field descriptor table: single source of truth for AceRequest field knowledge.
//
// every field in AceRequest is listed here with its section and type.
// helpers derive clear, preserve, serialize, and pick logic from this table.
// adding a field = adding one line here.

import type { AceRequest, AceTaskInfo } from './types.js';

export type FieldSection =
	| 'content'
	| 'metadata'
	| 'lm'
	| 'flow'
	| 'advanced'
	| 'toolbar'
	| 'routing';

interface FieldDef {
	key: keyof AceRequest;
	section: FieldSection;
	type: 'str' | 'num' | 'bool';
}

export const FIELDS: readonly FieldDef[] = [
	// content: per-variation, replaced by LM results
	{ key: 'caption', section: 'content', type: 'str' },
	{ key: 'lyrics', section: 'content', type: 'str' },
	{ key: 'audio_codes', section: 'content', type: 'str' },
	{ key: 'use_cot_caption', section: 'content', type: 'bool' },

	// metadata: per-variation, cleared by Clear metadata
	{ key: 'vocal_language', section: 'metadata', type: 'str' },
	{ key: 'bpm', section: 'metadata', type: 'num' },
	{ key: 'duration', section: 'metadata', type: 'num' },
	{ key: 'keyscale', section: 'metadata', type: 'str' },
	{ key: 'timesignature', section: 'metadata', type: 'str' },

	// LM control: user settings, preserved across Compose/variation switch
	{ key: 'lm_batch_size', section: 'lm', type: 'num' },
	{ key: 'lm_temperature', section: 'lm', type: 'num' },
	{ key: 'lm_cfg_scale', section: 'lm', type: 'num' },
	{ key: 'lm_top_p', section: 'lm', type: 'num' },
	{ key: 'lm_top_k', section: 'lm', type: 'num' },
	{ key: 'lm_negative_prompt', section: 'lm', type: 'str' },
	{ key: 'lm_seed', section: 'metadata', type: 'num' },

	// flow matching: cleared by Clear flow matching, preserved across Compose
	{ key: 'inference_steps', section: 'flow', type: 'num' },
	{ key: 'guidance_scale', section: 'flow', type: 'num' },
	{ key: 'shift', section: 'flow', type: 'num' },
	{ key: 'audio_cover_strength', section: 'flow', type: 'num' },
	{ key: 'cover_noise_strength', section: 'flow', type: 'num' },
	{ key: 'repainting_start', section: 'flow', type: 'num' },
	{ key: 'repainting_end', section: 'flow', type: 'num' },
	{ key: 'seed', section: 'flow', type: 'num' },

	// advanced and post-processing: cleared by its own Clear, preserved across Compose
	{ key: 'custom_timesteps', section: 'advanced', type: 'str' },
	{ key: 'dcw_mode', section: 'advanced', type: 'str' },
	{ key: 'dcw_scaler', section: 'advanced', type: 'num' },
	{ key: 'dcw_high_scaler', section: 'advanced', type: 'num' },
	{ key: 'solver', section: 'advanced', type: 'str' },
	{ key: 'stork_substeps', section: 'advanced', type: 'num' },
	{ key: 'latent_shift', section: 'advanced', type: 'num' },
	{ key: 'latent_rescale', section: 'advanced', type: 'num' },
	{ key: 'peak_clip', section: 'advanced', type: 'num' },
	{ key: 'mp3_bitrate', section: 'advanced', type: 'num' },

	// toolbar: preserved, not in any clear section
	{ key: 'synth_batch_size', section: 'toolbar', type: 'num' },

	// routing: model and task selection, preserved across Compose
	{ key: 'task_type', section: 'routing', type: 'str' },
	{ key: 'track', section: 'routing', type: 'str' },
	{ key: 'synth_model', section: 'routing', type: 'str' },
	{ key: 'lm_model', section: 'routing', type: 'str' },
	{ key: 'adapter', section: 'routing', type: 'str' },
	{ key: 'adapter_scale', section: 'routing', type: 'num' },
	{ key: 'vae', section: 'routing', type: 'str' }
];

// convert to number, undefined if empty/NaN
export function num(v: unknown): number | undefined {
	if (v == null || String(v).trim() === '') return undefined;
	const n = Number(v);
	return isNaN(n) ? undefined : n;
}

// typed dynamic access helpers
type Rec = Record<string, unknown>;
function get(r: AceRequest | Partial<AceRequest>, key: keyof AceRequest): unknown {
	return (r as Rec)[key];
}
function set(r: AceRequest | Partial<AceRequest>, key: keyof AceRequest, val: unknown): void {
	(r as Rec)[key] = val;
}

// resolve a field value to its serialized form, undefined if empty
function resolveField(f: FieldDef, raw: unknown): unknown {
	if (f.type === 'num') {
		const n = num(raw);
		return n != null ? n : undefined;
	}
	if (f.type === 'str') return raw ? String(raw) : undefined;
	return raw ?? undefined;
}

// serialize non-empty fields for JSON export.
// caller injects srcRange (repainting_start/end) and validates adapter.
export function buildSparse(r: AceRequest): AceRequest {
	const out: AceRequest = { caption: String(r.caption || '') };
	for (const f of FIELDS) {
		if (f.key === 'caption') continue;
		const val = resolveField(f, get(r, f.key));
		if (val !== undefined) set(out, f.key, val);
	}
	return out;
}

// reset all fields in a section to empty/undefined.
// caller handles srcRange for 'flow'.
export function clearSection(r: AceRequest, section: FieldSection): void {
	for (const f of FIELDS) {
		if (f.section !== section) continue;
		set(r, f.key, f.type === 'str' ? '' : undefined);
	}
}

// the sections a pending request is: its content and metadata, what the LM
// or an understand gives per variation, and the LM settings it was composed
// with, its provenance. Its other settings are the form's.
export const CONTENT_SECTIONS: readonly FieldSection[] = ['content', 'metadata'];
const PENDING_SECTIONS: readonly FieldSection[] = [...CONTENT_SECTIONS, 'lm'];
// and the LM model it was composed on, a routing field the batch otherwise
// takes from the form: the LM settings' own model (cadenza-audio #1182)
const PENDING_KEYS: readonly (keyof AceRequest)[] = ['lm_model'];

// a request as a pending one is kept: its content, metadata, LM settings and
// LM model alone, no flow, advanced, toolbar or other routing setting the LM
// echoed into it
// -- stripped as it is stored, so no reader has to scrub it (cadenza-audio
// #1182). A take's song keeps those LM settings, the ones it was made with.
export function contentOf(r: AceRequest): AceRequest {
	const out: AceRequest = { caption: String(r.caption ?? '') };
	for (const f of FIELDS) {
		if (f.key === 'caption') continue;
		if (!PENDING_SECTIONS.includes(f.section) && !PENDING_KEYS.includes(f.key)) continue;
		const v = get(r, f.key);
		if (v !== undefined) set(out, f.key, v);
	}
	return out;
}

// an LM or understand result as a pending one: contentOf it, with the LM
// model the asking request named when the echo names none -- a server older
// than its naming the model it resolved (cadenza-audio #1344) -- so a take's
// song records a model, not the form's at synth time (cadenza-audio #1182)
export function composedOf(result: AceRequest, asked: AceRequest): AceRequest {
	const kept = contentOf(result);
	if (!kept.lm_model && asked.lm_model) kept.lm_model = asked.lm_model;
	return kept;
}

// the one section rule: r, with every field of `sections` taken from
// `from` and none kept from r -- a field `from` leaves unset is unset
function withSections(
	r: AceRequest,
	from: Partial<AceRequest>,
	sections: readonly FieldSection[]
): AceRequest {
	const out = { ...r } as Rec;
	for (const f of FIELDS) {
		if (!sections.includes(f.section)) continue;
		delete out[f.key];
		const v = get(from, f.key);
		if (v !== undefined) out[f.key] = v;
	}
	return out as unknown as AceRequest;
}

// the form's settings: every section but a pending request's
const SETTINGS_SECTIONS: readonly FieldSection[] = [
	...new Set(FIELDS.map((f) => f.section).filter((s) => !CONTENT_SECTIONS.includes(s)))
];

// a pending request as the form saves it back: the form's content and
// metadata, the edits made to it, with the LM settings it was composed with
// kept -- the form shows its own, not the pending one's, so saving the form's
// would write them over (cadenza-audio #1182)
export function savedPending(existing: AceRequest | undefined, form: AceRequest): AceRequest {
	const edited = contentOf(form);
	return existing ? withSections(contentOf(existing), edited, CONTENT_SECTIONS) : edited;
}

// whether a request holds a setting of its own: a field of a section a
// pending request takes from the form, given (cadenza-audio #1182)
export function holdsSettings(r: AceRequest): boolean {
	return FIELDS.some((f) => {
		if (CONTENT_SECTIONS.includes(f.section)) return false;
		const v = get(r, f.key);
		return v != null && v !== '';
	});
}

// a pending request loaded into the form: its content and metadata, and
// every setting the form's -- the one section rule (cadenza-audio #1182)
export function withCurrentSettings(incoming: AceRequest, current: AceRequest): AceRequest {
	return withSections(incoming, current, SETTINGS_SECTIONS);
}

// the sections a /synth batch shares: the form's, for every request.
export const SYNTH_SECTIONS: readonly FieldSection[] = ['flow', 'advanced', 'toolbar', 'routing'];

// one request of a batch: r's own fields, with every field of the shared
// sections taken from shared -- a pickSections() result -- and none kept
// from r. A field cleared in the form is gone from every request, not left
// as the copy the LM echoed into r (cadenza-audio #1164).
function batchRequest(r: AceRequest, shared: Partial<AceRequest>): AceRequest {
	return withSections(r, shared, SYNTH_SECTIONS);
}

// the adapter a request may keep: one the server lists, or any before a
// /props has said which it has (`adapters` undefined) -- dropped then, it
// was lost unsaid; the server says an adapter it lacks (cadenza-audio #1182)
export function keptAdapter(
	adapter: string | undefined,
	adapters: readonly string[] | undefined
): string | undefined {
	if (!adapter) return undefined;
	return adapters == null || adapters.includes(adapter) ? adapter : undefined;
}

// a request's audio codes as the webui sends them: the white space a paste
// leaves trimmed, and any inside -- a line break, a tab -- made a space,
// which the server skips between codes where it stops at a break
// (parse_csv). So a stray newline is no codes, as the form's "LM codes"
// light shows it, and codes wrapped over lines are sent whole
// (cadenza-audio #1182).
export function codesOf(r: Partial<AceRequest>): string {
	return String(r.audio_codes ?? '')
		.replace(/\s+/g, ' ')
		.trim();
}

// a request as an export writes it: its codes as a synth would send them
// (codesOf), so the file says what would run; none for codes that are none.
// The form and the pending requests keep the codes as typed.
export function asSent(r: AceRequest): AceRequest {
	const out = { ...r };
	const codes = codesOf(r);
	if (codes) out.audio_codes = codes;
	else delete out.audio_codes;
	return out;
}

// the range of the int the server reads a code into (ops_codes_given's
// from_chars)
const CODE_MIN = -(2 ** 31);
const CODE_MAX = 2 ** 31 - 1;

// the server's rule for codes that are given: whether one is held -- past
// leading commas and spaces, an integer starts that fits an int, as
// ops_codes_given reads it with from_chars, so a run of digits past an
// int's range holds none (cadenza-audio #1182)
export function holdsCode(codes: string): boolean {
	const first = /^-?[0-9]+/.exec(codes.replace(/^[, ]*/, ''));
	if (!first) return false;
	const v = Number(first[0]);
	return v >= CODE_MIN && v <= CODE_MAX;
}

// the largest seed a take runs: the engine's seeds are [0, UINT32_MAX], and a
// larger one runs as its low 32 bits (request.h), so another take's twin
export const SEED_MAX = 2 ** 32 - 1;

// a number as the server reads one into an integer: whole, toward zero
function whole(n: number | undefined): number | undefined {
	return n == null ? undefined : Math.trunc(n);
}

// a /synth batch: what is sent, and the takes it makes, one per seed.
export interface SynthBatch {
	toSend: AceRequest[];
	expanded: AceRequest[];
}

// the engine's row for a task, from the list /props gives; undefined for
// one it does not list, or before /props has loaded (cadenza-audio #1124)
export function taskRow(
	tasks: readonly AceTaskInfo[] | undefined,
	name: string
): AceTaskInfo | undefined {
	return tasks?.find((t) => t.name === name);
}

// a region's end as the engine reads it (asked_region_end): a negative end
// is the source's end, or for a start before the source its start
function askedEnd(start: number, end: number, duration: number): number {
	return end >= 0 ? end : start < 0 ? 0 : duration;
}

// the part of a region the source's waveform can show, in seconds, or null
// for none: its end read as the engine reads it (asked_region_end) -- a
// negative end is the source's end, or for a start before the source its
// start -- and the whole cut to the source's [0, duration]. So a repaint or
// a lego from a start to -1 shows to the source's end, and an outpaint
// before the source shows only its part on the source (cadenza-audio #1189).
export function regionOnSource(
	start: number,
	end: number,
	duration: number
): [number, number] | null {
	const asked = askedEnd(start, end, duration);
	const from = Math.max(0, start);
	const to = Math.min(duration, asked);
	return rangeHolds(from, to) ? [from, to] : null;
}

// whether a range from `start` to `end` seconds holds any of the source: the
// one test of a drawn range's emptiness, the waveform's draw, loop and press
// and regionOnSource alike (cadenza-audio #1182)
export function rangeHolds(start: number, end: number): boolean {
	return end > start;
}

// the numbers a region's frame rule reads, as /props gives them
// (cli.latent_fps, cli.frame_slack), or undefined for a /props without them
// -- an older server's, or none yet (cadenza-audio #1334)
export interface FrameRule {
	fps: number;
	slack: number;
}

export function frameRuleOf(
	props: { cli?: { latent_fps?: unknown; frame_slack?: unknown } } | null | undefined
): FrameRule | undefined {
	const fps = props?.cli?.latent_fps;
	const slack = props?.cli?.frame_slack;
	return typeof fps === 'number' && fps > 0 && typeof slack === 'number' && slack >= 0
		? { fps, slack }
		: undefined;
}

// whether a lego's bounds ask a region, as the engine's lego_asks_region
// reads them: an end of its own past the start, or for a -1 end a start that
// reaches a frame -- one inside the first frame, or within the slack of 0,
// is the whole song, which a lego runs unspliced (cadenza-audio #1334)
export function legoAsksRegion(start: number, end: number, rule: FrameRule): boolean {
	// the bounds as the engine holds them, in a float: at a frame's edge the
	// double and the float floor differently (0.0396 s)
	const rs = Math.fround(start);
	const re = Math.fround(end);
	if (re >= 0) return re > rs;
	return rs > 0
		? Math.floor(rs * Math.fround(rule.fps) + rule.slack) > 0
		: Math.ceil(-rs * Math.fround(rule.fps) - rule.slack) > 0;
}

// the region the source card draws for a request of the task `row` with
// bounds `start` and `end` (null when left blank: the engine's 0 and -1), on
// a source of `duration` seconds: the region as its run splices it
// (cadenza-audio #1334). A task that never splices draws none; a repaint
// its region, a lego only when its bounds ask one. Both bounds at the
// defaults draw none for any task: a repaint of the whole song shown as a
// range would take a press as its edge's and loop the song. Before /props
// says when the task splices, or for an older server's, as before.
export function regionDrawn(
	row: AceTaskInfo | undefined,
	rule: FrameRule | undefined,
	start: number | null,
	end: number | null,
	duration: number
): [number, number] | null {
	// the bounds as the engine holds them, in a float: a tiny negative end
	// is its -0, an end of its own, and a tiny start its 0
	const rs = Math.fround(start ?? 0);
	const re = Math.fround(end ?? -1);
	const defaults = rs === 0 && re < 0;
	// an older server's row says no `splice`, but `splices`: one that never
	// does draws none
	const never = row?.splice === 'never' || (row?.splice == null && row?.splices === false);
	if (never || defaults) return null;
	if (row?.splice === 'asked_region' && rule && !legoAsksRegion(rs, re, rule)) return null;
	return start != null || end != null ? regionOnSource(rs, re, duration) : null;
}

// the edge a waveform drag moves: 'lo' the start alone, 'hi' the end alone,
// 'new' both -- a new range, or edges that crossed (cadenza-audio #1189)
export type DragEdge = 'lo' | 'hi' | 'new';

// the region a request asks, a bound null when left blank
export interface AskedRegion {
	start: number | null;
	end: number | null;
}

// the region when a card becomes the source: none when the source moves to
// it from another card, whose region is in that song's seconds -- the
// owner's call (cadenza-audio #1182 item 19) -- and the request's as it was
// when no card was the source, so a region typed first is kept
export function regionForNewSource(previous: number | null, asked: AskedRegion): AskedRegion {
	return previous == null ? asked : { start: null, end: null };
}

// a drag's phase, as the waveform reports each step: 'start' as it takes
// hold, 'move', and 'end' as it is released or cancelled
export type DragPhase = 'start' | 'move' | 'end';

// what a drag carries from step to step: whether it has written a region,
// and whether its last step's region was empty
export interface DragState {
	wrote: boolean;
	empty: boolean;
}

export const DRAG_UNSTARTED: DragState = { wrote: false, empty: false };

// the region after one step of a drag, from the request's region `asked`,
// and the drag's state after it. A step applies only the edge the user
// moved, so the other keeps the bound the request asked -- an outpaint's
// start before the source, a -1 end, an end past the source (#1189) -- and
// judges the result empty as the engine reads it (askedEnd), not by the
// range drawn cut to the source: an outpaint's end dragged to the source's
// start is the region before it, written (#1182). A step whose region is
// empty writes nothing. The drag's end applies no edge: it clears the
// region when the drag wrote one and its last step was empty -- a handle
// dropped on the other, a new range pulled back to its start -- so the
// request asks none where the waveform shows none, and otherwise keeps
// what the drag wrote. A click that wrote nothing keeps a region the
// waveform cannot show (#1182).
export function regionAfterDrag(
	edge: DragEdge,
	start: number,
	end: number,
	asked: AskedRegion,
	duration: number,
	phase: DragPhase,
	state: DragState
): { region: AskedRegion; state: DragState } {
	if (phase === 'end') {
		const clear = state.wrote && state.empty;
		return { region: clear ? { start: null, end: null } : asked, state: DRAG_UNSTARTED };
	}
	const wrote = phase === 'start' ? false : state.wrote;
	const next: AskedRegion = {
		start: edge === 'hi' ? asked.start : start,
		end: edge === 'lo' ? asked.end : end
	};
	const from = next.start ?? 0;
	if (rangeHolds(from, askedEnd(from, next.end ?? -1, duration))) {
		return { region: next, state: { wrote: true, empty: false } };
	}
	return { region: asked, state: { wrote, empty: true } };
}

// the takes cap a /props says (cli.max_takes): a whole number from 1, or
// undefined for none -- a /props not loaded, or an older server's, which
// says none (cadenza-audio #1182)
export function takesCapOf(
	props: { cli?: { max_takes?: unknown } } | null | undefined
): number | undefined {
	const n = props?.cli?.max_takes;
	return typeof n === 'number' && Number.isInteger(n) && n >= 1 ? n : undefined;
}

// why no batch is built without a takes cap: /props not yet loaded, or
// loaded from a server older than the page, which says none (#1182)
export function noTakesCapWords(propsSeen: boolean): string {
	return propsSeen
		? "The server doesn't say how many takes a batch may make: it is older than this page, so update ace-server."
		: "The server's settings have not loaded yet: synthesize once it answers.";
}

// buildSynthBatch's refusal when it is given no takes cap, which the form
// says as noTakesCapWords
export const NO_TAKES_CAP = noTakesCapWords(false);

// the most a request's Batch may be, the cap shared among the compositions a
// synth sends, one at least; none without a cap
export function batchMax(maxTakes: number | undefined, compositions: number): number | undefined {
	return maxTakes == null
		? undefined
		: Math.max(1, Math.floor(maxTakes / Math.max(1, compositions)));
}

// the pending requests grouped by duration, each group the indices of its
// requests in order, the groups in the order each duration first comes: a
// text2music batch has one duration, and the server refuses one whose
// requests differ in it (cadenza-audio #1162), so synthesize() sends a
// /synth per group. Compared as the engine compares it, as a float. Any
// duration of 0 or less is the server's default, one group: the default's
// value is the engine's, which /props does not give, so an unset one and one
// set to it go as two jobs rather than a copy of it be kept here. A task the
// table says works from a source runs at its source's length whatever its
// duration says: one group. So is a task no row is listed for, the
// server's to judge.
export function durationGroups(
	pending: AceRequest[],
	task: string,
	tasks: readonly AceTaskInfo[] | undefined
): number[][] {
	const row = taskRow(tasks, task);
	if (!row || row.needs_source) return [pending.map((_, i) => i)];
	const groups = new Map<number | 'default', number[]>();
	for (const [i, p] of pending.entries()) {
		const d = num(p.duration);
		const key = d != null && d > 0 ? Math.fround(d) : 'default';
		const group = groups.get(key);
		if (group) group.push(i);
		else groups.set(key, [i]);
	}
	return [...groups.values()];
}

// the task a batch built from `form` runs, as buildSynthBatch reads it: the
// form's synth sections' task_type, text2music when none
export function batchTask(form: AceRequest): string {
	return String(pickSections(form, SYNTH_SECTIONS).task_type || 'text2music');
}

// build a /synth batch from the pending requests and the form, or say why
// it cannot be sent (cadenza-audio #1175). Every request takes the form's
// synth sections (batchRequest); each its own seed, `seed()` when the form
// sets none, and the form's batch size, which the server expands to
// seed, seed+1, ... and `expanded` predicts for the take list. An adapter
// the server does not list is dropped. A text2music batch whose requests
// mix audio codes and none is refused, and so are codes that hold no code,
// both as the server refuses them (cadenza-audio #1159) -- for a task the
// engine's table says takes no source, by the rows /props lists, and with
// none listed the server says it (#1124); so is a batch past the takes cap
// /props says (`maxTakes`), which the server refuses too, and any batch
// given no cap (#1182). So is a duration that sets a take's length and is
// short of one latent frame, by the frame rule /props gives (`rule`), as
// the server refuses it (#1351); with no rule, the server says it. The
// batch's requests are sent as they are, so give it one duration's
// (durationGroups).
export function buildSynthBatch(
	pending: AceRequest[],
	form: AceRequest,
	adapters: readonly string[] | undefined,
	seed: () => number,
	tasks: readonly AceTaskInfo[] | undefined,
	maxTakes: number | undefined,
	rule?: FrameRule
): SynthBatch | string {
	// whole, as the server reads it, and 1 at least
	const synthBatch = Math.max(1, whole(num(form.synth_batch_size)) ?? 1);
	// whole, as the server reads it, so the take list says the seeds it ran;
	// a negative one is a random seed
	const userSeed = whole(num(form.seed));
	const hasSeed = userSeed != null && userSeed >= 0;
	const shared = pickSections(form, SYNTH_SECTIONS);
	// seed and synth_batch_size are per request, set below
	delete shared.seed;
	delete shared.synth_batch_size;
	if (!keptAdapter(shared.adapter ? String(shared.adapter) : undefined, adapters))
		delete shared.adapter;

	// the server's rules, as it reads codes: given when not empty, and then
	// holding one (holdsCode)
	const task = batchTask(form);
	const codes = pending.map(codesOf);
	const given = codes.map((c) => c !== '');
	const row = taskRow(tasks, task);
	if (row && !row.needs_source) {
		if (codes.some((c, i) => given[i] && !holdsCode(c))) {
			return "A composition's audio codes hold no code: fix them, or clear them.";
		}
		if (given.some(Boolean) && !given.every(Boolean)) {
			return 'Some compositions carry audio codes and some do not: give every one its codes, or clear them all.';
		}
		// a duration the length is read from -- no codes -- under one frame,
		// floored as the engine floors it (sec_latent_frame), in a float
		const noFrame = (p: AceRequest, i: number) => {
			const d = num(p.duration);
			return (
				rule != null &&
				!given[i] &&
				d != null &&
				d > 0 &&
				Math.floor(Math.fround(d) * Math.fround(rule.fps) + rule.slack) < 1
			);
		};
		if (pending.some(noFrame)) {
			return "A composition's duration is too short to make anything: give it a longer one.";
		}
	}
	// the server's cap on a batch's takes, as /props says it (cli.max_takes),
	// so the batch is not sent to be refused (#1182). None, and no take list
	// is built for a Batch nothing bounds: the caller says why -- /props not
	// yet loaded, or loaded from a server that says no cap
	if (maxTakes == null) return NO_TAKES_CAP;
	if (pending.length * synthBatch > maxTakes) {
		return `A batch makes ${maxTakes} takes at most, and this asks for ${pending.length * synthBatch}: lower Batch, or synthesize fewer compositions.`;
	}
	// a Seed whose last take passes the engine's range would run as another
	// seed's twin (or, past a double's, be sent as null): refused. A random
	// seed is held below it, so its takes stay in range too.
	const lastSeed = SEED_MAX - (synthBatch - 1);
	if (hasSeed && (userSeed as number) > lastSeed) {
		return `A Seed runs its takes from it up: give one from 0 to ${lastSeed}, or none for a random seed.`;
	}

	const toSend: AceRequest[] = [];
	const expanded: AceRequest[] = [];
	for (const [i, p] of pending.entries()) {
		const r = batchRequest(p, shared);
		if ('audio_codes' in r) r.audio_codes = codes[i];
		const base = hasSeed ? (userSeed as number) : Math.min(seed(), lastSeed);
		toSend.push({ ...r, seed: base, synth_batch_size: synthBatch });
		// each take's song keeps the batch size it was made at, so loading
		// it sets the toolbar's again, and the LM settings and model its
		// composition was made with, which the pending request keeps -- the
		// model a routing field the batch took from the form (#1182)
		const song = p.lm_model ? { ...r, lm_model: p.lm_model } : r;
		for (let take = 0; take < synthBatch; take++) {
			expanded.push({ ...song, seed: base + take, synth_batch_size: synthBatch });
		}
	}
	return { toSend, expanded };
}

// extract non-null fields from specified sections.
// caller removes per-expansion fields (seed, synth_batch_size) and injects srcRange.
export function pickSections(
	r: AceRequest,
	sections: readonly FieldSection[]
): Partial<AceRequest> {
	const out: Partial<AceRequest> = {};
	const allow = new Set(sections);
	for (const f of FIELDS) {
		if (!allow.has(f.section)) continue;
		const val = resolveField(f, get(r, f.key));
		if (val !== undefined) set(out, f.key, val);
	}
	return out;
}

// How long a finished LM job's key is kept for a reload to resume, from its
// finish: a job whose result fetch failed keeps its key so the next load can
// read it, but the server keeps only so many finished jobs, and forgets
// them all when it restarts, and the form moves on -- so a key past this is
// dropped rather than resumed into the form (cadenza-audio #1344).
export const KEPT_LM_JOB_MS = 60 * 60 * 1000;

export function lmJobFresh(saved: number | undefined, now: number): boolean {
	// either way: a clock stepped back is no reason to drop a key
	return typeof saved === 'number' && Math.abs(now - saved) <= KEPT_LM_JOB_MS;
}
