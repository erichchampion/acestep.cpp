// A /synth batch as synthesize() builds it (cadenza-audio #1164, #1175):
// every request takes the form's synth sections, a field cleared after
// Compose included, its own seed and the form's batch size; a text2music
// batch mixing audio codes and none is refused before it is sent. Run with
// Node's own TypeScript support, no packages: `node tools/webui/test/fields.test.ts`
// (ctest test-webui-fields). Outside src/, so svelte-check does not type it;
// it imports fields.ts directly, which works while fields.ts imports only
// types: Node strips them, but a value import's './x.js' names a file only
// the bundler maps to x.ts. lint-webui-fields-imports holds fields.ts to
// that, and says so plainly, where this would fail to load as
// ERR_MODULE_NOT_FOUND (cadenza-audio #1182).

import {
	asSent,
	composedOf,
	contentOf,
	holdsSettings,
	savedPending,
	keptAdapter,
	lmJobFresh,
	KEPT_LM_JOB_MS,
	withCurrentSettings,
	batchMax,
	noTakesCapWords,
	takesCapOf,
	buildSparse,
	buildSynthBatch,
	durationGroups,
	SEED_MAX,
	codesOf,
	holdsCode,
	regionAfterDrag,
	regionForNewSource,
	regionOnSource,
	taskRow,
	pickSections,
	SYNTH_SECTIONS,
	type SynthBatch
} from '../src/lib/fields.ts';
import type { AceRequest, AceTaskInfo } from '../src/lib/types.ts';
import type { DragEdge } from '../src/lib/fields.ts';
import {
	DRAG_UNSTARTED,
	frameRuleOf,
	legoAsksRegion,
	rangeHolds,
	regionDrawn
} from '../src/lib/fields.ts';

let failed = 0;
function expect(what: string, ok: boolean, got?: unknown): void {
	if (!ok) {
		failed++;
		console.error(`FAIL: ${what}${got === undefined ? '' : `: ${JSON.stringify(got)}`}`);
	}
}
function built(b: SynthBatch | string): SynthBatch {
	if (typeof b === 'string') throw new Error(`refused: ${b}`);
	return b;
}
// a batch as the form builds it, with /props' cap of 9 unless given
const batchOf = (
	p: AceRequest[],
	f: AceRequest,
	a: readonly string[] | undefined,
	s: () => number,
	t?: readonly AceTaskInfo[],
	cap: number | undefined = 9
) => buildSynthBatch(p, f, a, s, t, cap);
let next = 100;
const seed = () => (next += 1000);

// The real case: Compose made two; request 0 is savePending's copy of the
// form, Steps since cleared and a track still set, and request 1 the LM's
// echo, Steps 8 and a track. The form sets a solver, an adapter the server
// lists, and Batch 2.
const pending = [
	{ caption: 'one', lyrics: 'a', bpm: 120, track: 'drums' },
	{ caption: 'two', lyrics: 'b', bpm: 96, inference_steps: 8, track: 'guitar', lm_seed: 7 }
] as AceRequest[];
const form = {
	caption: 'one',
	solver: 'euler',
	track: '',
	adapter: 'warm.gguf',
	synth_batch_size: 2
} as AceRequest;
const { toSend, expanded } = built(batchOf(pending, form, ['warm.gguf'], seed));

const synthOf = (r: AceRequest) => {
	const s = pickSections(r, SYNTH_SECTIONS);
	delete s.seed;
	return JSON.stringify(s);
};
expect(
	'the requests agree in every synth field',
	synthOf(toSend[0]) === synthOf(toSend[1]),
	toSend
);
for (const [i, r] of toSend.entries()) {
	expect(`request ${i} keeps no cleared Steps`, !('inference_steps' in r), r);
	expect(`request ${i} keeps no cleared track`, !('track' in r), r);
	expect(
		`request ${i} has the form's solver and adapter`,
		r.solver === 'euler' && r.adapter === 'warm.gguf',
		r
	);
	expect(`request ${i} asks the form's batch`, r.synth_batch_size === 2, r);
}
const own =
	toSend[0].caption === 'one' &&
	toSend[0].bpm === 120 &&
	toSend[1].caption === 'two' &&
	toSend[1].lyrics === 'b' &&
	toSend[1].bpm === 96;
expect("each request's content and metadata stay its own", own, toSend);
expect('a per-item LM seed stays', toSend[1].lm_seed === 7, toSend[1]);
expect('each request its own seed', toSend[0].seed === 1100 && toSend[1].seed === 2100, toSend);
const seeds = expanded.map((r) => r.seed).join();
expect('the takes are each seed and the next', seeds === '1100,1101,2100,2101', seeds);
expect(
	'each take keeps the batch size',
	expanded.every((r) => r.synth_batch_size === 2),
	expanded
);
expect('the pending request is not changed', pending[1].inference_steps === 8, pending[1]);

// The form's seed, when set, is every request's base; an adapter the
// server does not list is dropped.
const seeded = built(batchOf(pending, { ...form, seed: 5, adapter: 'gone.gguf' }, [], seed));
expect(
	"the form's seed for each",
	seeded.toSend.every((r) => r.seed === 5),
	seeded.toSend
);
expect(
	'an unlisted adapter dropped',
	seeded.toSend.every((r) => !('adapter' in r)),
	seeded.toSend
);

// Codes, as the server reads them: all or none run; a text2music mix is
// refused, and so are codes that hold no code -- white space or commas
// alone; a cover's codes are each request's own.
const codes = (c: string[]) =>
	c.map((a, i) => ({ caption: `c${i}`, audio_codes: a }) as AceRequest);
// The task rows /props lists (#1124): the codes rule is a task's that takes
// no source, by its row; with no rows loaded the server says it.
const row = (name: string, needs_source: boolean): AceTaskInfo => ({
	name,
	needs_source,
	needs_caption: true,
	cover_knobs: false,
	reads_region: false,
	reads_track: false,
	splices: false
});
const tasks = [row('text2music', false), row('cover', true), row('a-new-task', false)];
expect('a row is found by name', taskRow(tasks, 'cover')?.needs_source === true);
expect('no row for a task not listed', taskRow(tasks, 'covers') === undefined);
expect('no row before /props loads', taskRow(undefined, 'cover') === undefined);
const sourceless = (task: string, c: string[]) =>
	batchOf(codes(c), { ...form, task_type: task }, [], seed, tasks);
const unloaded = batchOf(codes(['1,2', '']), form, [], seed);
expect("with no rows, a mix is the server's to refuse", typeof unloaded !== 'string', unloaded);
const newTask = sourceless('a-new-task', ['1,2', '']);
expect(
	'a new sourceless task the engine lists is held to the codes rule',
	typeof newTask === 'string' && newTask.includes('some do not'),
	newTask
);

// The region the source's waveform shows, its -1 end read as the engine
// reads it (asked_region_end, #1189).
const same = (a: [number, number] | null, b: [number, number] | null) =>
	a === b || (a !== null && b !== null && a[0] === b[0] && a[1] === b[1]);
expect('a region of its own', same(regionOnSource(2, 5, 10), [2, 5]));
expect('a -1 end is the source end', same(regionOnSource(2, -1, 10), [2, 10]));
expect('an end past the source is cut to it', same(regionOnSource(2, 12, 10), [2, 10]));
expect(
	'an outpaint before the source shows its part on it',
	same(regionOnSource(-3, 4, 10), [0, 4])
);
expect('an outpaint to -1 shows nothing on the source', same(regionOnSource(-3, -1, 10), null));
expect('an end at or before the start shows nothing', same(regionOnSource(5, 5, 10), null));
expect('a region past the source shows nothing', same(regionOnSource(11, 12, 10), null));
// One test of a drawn range's emptiness, the waveform's and regionOnSource's
// (#1182): a range holds the source only when its end is past its start.
expect('a range holds when its end is past its start', rangeHolds(2, 5));
expect('a range of no length holds nothing', !rangeHolds(5, 5));
expect('a reversed range holds nothing', !rangeHolds(5, 2));

// A lego's region as the engine's lego_asks_region reads it (#1334), on the
// engine's own cases (test-model-store's): /props' rate and slack.
const rule = frameRuleOf({ cli: { latent_fps: 25, frame_slack: 0.01 } })!;
expect('/props gives the frame rule', rule?.fps === 25 && rule?.slack === 0.01, rule);
expect('an older /props gives none', frameRuleOf({ cli: {} }) === undefined);
for (const [rs, re, want] of [
	[10, 20, true],
	[10, -1, true],
	[-5, -1, true],
	[0, -1, false],
	[20, 10, false],
	[0, 0, false],
	[-0.0001, -1, false],
	[0.0001, -1, false],
	[-0.001, -1, true],
	[0.02, -1, false],
	[0.05, -1, true],
	// a float's edge: 0.0396 floors to frame 0 as the engine holds it
	[0.0396, -1, false]
] as [number, number, boolean][]) {
	expect(
		`a lego from ${rs} to ${re} asks ${want ? 'a' : 'no'} region`,
		legoAsksRegion(rs, re, rule) === want
	);
}
// What the card draws (#1334): a repaint its region, none at the defaults;
// a lego only when its bounds ask one; a task that never splices none; and
// before /props says, as before.
const splicing = (splice?: AceTaskInfo['splice']) => ({ ...tasks[0], splice }) as AceTaskInfo;
expect(
	'a repaint at the defaults draws none',
	same(regionDrawn(splicing('always'), rule, null, null, 10), null)
);
expect('a repaint draws its region', same(regionDrawn(splicing('always'), rule, 2, 5, 10), [2, 5]));
expect(
	'a lego at the defaults draws none',
	same(regionDrawn(splicing('asked_region'), rule, null, null, 10), null)
);
expect(
	'a lego inside the first frame draws none',
	same(regionDrawn(splicing('asked_region'), rule, 0.02, -1, 10), null)
);
expect(
	'a lego asking a region draws it',
	same(regionDrawn(splicing('asked_region'), rule, 2, -1, 10), [2, 10])
);
expect(
	'a task that never splices draws none',
	same(regionDrawn(splicing('never'), rule, 2, 5, 10), null)
);
expect(
	'an older /props: a region given draws',
	same(regionDrawn({ ...tasks[0], splices: true }, undefined, 2, 5, 10), [2, 5])
);
expect(
	'an older /props: the defaults draw none',
	same(regionDrawn(undefined, undefined, 0, -1, 10), null)
);
expect(
	"an older server's row that never splices draws none",
	same(regionDrawn({ ...tasks[0], splices: false }, undefined, 2, 5, 10), null)
);
expect(
	'an end a float holds as -0 is its own, and empty',
	same(regionDrawn(splicing('always'), rule, 2, -1e-50, 10), null)
);
expect(
	'a start a float holds as 0 is the default',
	same(regionDrawn(splicing('always'), rule, 1e-50, null, 10), null)
);
expect(
	'an older /props: none given draws none',
	same(regionDrawn(undefined, undefined, null, null, 10), null)
);
expect(
	'a lego without the frame rule: as before',
	same(regionDrawn(splicing('asked_region'), undefined, 0.02, -1, 10), [Math.fround(0.02), 10])
);

// A drag's edit of the region (#1189, #1182): only the edge moved is applied
// to the region the request asks, and that region's emptiness is the
// engine's, not the drawn range's. A step that leaves it empty writes
// nothing; a drag's end that leaves it empty clears it once the drag has
// written one; a click that wrote nothing keeps the request's.
type Region = { start: number | null; end: number | null };
const region = (r: Region) => `${r.start},${r.end}`;
// one drag on a 10 s source, from `asked`: its start, its moves, and its
// end, each [edge, start, end] as the waveform reports it -- through the
// card's own rule, phase by phase
function drag(asked: Region, steps: [DragEdge, number, number][]): string {
	let r = asked;
	let state = DRAG_UNSTARTED;
	steps.forEach(([edge, start, end], i) => {
		const phase = i === 0 ? 'start' : i === steps.length - 1 ? 'end' : 'move';
		const next = regionAfterDrag(edge, start, end, r, 10, phase, state);
		r = next.region;
		state = next.state;
	});
	return region(r);
}
const outpaint = { start: -3, end: -1 };
expect(
	'moving the start keeps the asked end',
	drag(outpaint, [
		['lo', 2, 10],
		['lo', 2, 10]
	]) === '2,-1'
);
expect(
	'moving the end keeps the asked start',
	drag({ start: -3, end: 8 }, [
		['hi', 0, 4],
		['hi', 0, 4]
	]) === '-3,4'
);
expect(
	'a new range writes both',
	drag(outpaint, [
		['new', 1, 1],
		['new', 1, 3],
		['new', 1, 3]
	]) === '1,3'
);
expect(
	'a click on no drawn region keeps the request',
	drag(outpaint, [
		['new', 2, 2],
		['new', 2, 2]
	]) === '-3,-1'
);
expect(
	'a handle dropped on the other clears the region',
	drag({ start: 4, end: 8 }, [
		['lo', 5, 8],
		['lo', 8, 8],
		['lo', 8, 8]
	]) === 'null,null'
);
expect(
	'a handle on the other mid-drag writes nothing',
	drag({ start: 4, end: 8 }, [
		['lo', 5, 8],
		['lo', 8, 8],
		['lo', 6, 8],
		['lo', 6, 8]
	]) === '6,8'
);
expect(
	'a new range pulled back to its start clears what it drew',
	drag(outpaint, [
		['new', 2, 2],
		['new', 2, 3],
		['new', 2, 2],
		['new', 2, 2]
	]) === 'null,null'
);
expect(
	"an outpaint's end dragged to the source's start is the region before it",
	drag({ start: -3, end: 5 }, [
		['hi', 0, 2],
		['hi', 0, 0],
		['hi', 0, 0]
	]) === '-3,0'
);
expect(
	"a start dragged to the source's end keeps a region past it",
	drag({ start: 2, end: 12 }, [
		['lo', 8, 10],
		['lo', 10, 10],
		['lo', 10, 10]
	]) === '10,12'
);
// The end applies no edge: the range the waveform leaves at release -- reset
// to none where the region cannot be drawn -- is not written (#1182).
expect(
	"a drag's end keeps what it wrote, whatever range is left drawn",
	drag({ start: 2, end: 12 }, [
		['lo', 8, 10],
		['lo', 10, 10],
		['lo', 0, 0]
	]) === '10,12'
);
expect(
	'a click after a drag that wrote clears nothing',
	drag({ start: -3, end: -1 }, [
		['new', 2, 2],
		['new', 2, 2]
	]) === '-3,-1'
);
expect(
	'a start dragged onto a -1 end, the source end, clears it',
	drag({ start: 2, end: -1 }, [
		['lo', 6, 10],
		['lo', 10, 10],
		['lo', 10, 10]
	]) === 'null,null'
);

// A new source card resets the region (#1182 item 19, the owner's call); a
// region typed before any card was the source is kept.
expect(
	'a source moved from another card starts with no region',
	region(regionForNewSource(7, { start: 2, end: 5 })) === 'null,null'
);
expect(
	'a first source keeps the region typed for it',
	region(regionForNewSource(null, { start: 2, end: 5 })) === '2,5'
);

const all = batchOf(codes(['1,2', ' ,3']), form, [], seed, tasks);
expect('codes in all run', typeof all !== 'string', all);
const none = batchOf(codes(['', '']), form, [], seed, tasks);
expect('codes in none run', typeof none !== 'string', none);
const mixed = batchOf(codes(['1,2', '']), form, [], seed, tasks);
expect('a mix is refused', typeof mixed === 'string' && mixed.includes('some do not'), mixed);
// The white space a paste leaves around codes is trimmed, as the form's
// light reads it (#1182): a space or a newline alone is no codes, and codes
// in a newline are sent without it.
const blank = batchOf(codes(['', ' ']), form, [], seed, tasks);
expect('codes of a space alone are none', typeof blank !== 'string', blank);
const pasted = batchOf(codes(['\n1,2\n', ' 3 ']), form, [], seed, tasks);
expect(
	'pasted codes are sent trimmed',
	typeof pasted !== 'string' && pasted.toSend.map((r) => r.audio_codes).join('|') === '1,2|3',
	pasted
);
const strayNewline = batchOf(codes(['1,2', '\n']), form, [], seed, tasks);
expect(
	'a newline alone is no codes, so beside codes it is a mix',
	typeof strayNewline === 'string' && strayNewline.includes('some do not'),
	strayNewline
);
expect("codesOf trims as it's sent", codesOf({ audio_codes: '\t 5,6 \n' } as AceRequest) === '5,6');
// Codes wrapped over lines are sent whole: the server stops at a break.
const wrapped = batchOf(codes(['1,2,3\n4,5,6', '7\t8']), form, [], seed, tasks);
expect(
	'codes over lines are sent whole',
	typeof wrapped !== 'string' &&
		wrapped.toSend.map((r) => r.audio_codes).join('|') === '1,2,3 4,5,6|7 8',
	wrapped
);
expect(
	'an export carries the codes as sent',
	asSent({ caption: 'x', audio_codes: '\n1,2\n3\n' } as AceRequest).audio_codes === '1,2 3'
);
expect(
	'an export of a newline alone carries no codes',
	!('audio_codes' in asSent({ caption: 'x', audio_codes: '\n' } as AceRequest))
);
expect(
	'a pending request keeps its codes as typed',
	buildSparse({ caption: 'x', audio_codes: '1,2\n3' } as AceRequest).audio_codes === '1,2\n3'
);
const commas = batchOf(codes([',', '']), form, [], seed, tasks);
expect(
	'codes of a comma hold no code',
	typeof commas === 'string' && commas.includes('no code'),
	commas
);
// A code is an int, as from_chars reads it (ops_codes_given, #1182): a run of
// digits past an int's range holds none.
expect('the largest int is a code', holdsCode('2147483647'));
expect('the smallest int is a code', holdsCode(', -2147483648'));
expect('one past the largest int is none', !holdsCode('4294967296'));
expect('one past the smallest int is none', !holdsCode('-2147483649'));
expect('a sign alone is none', !holdsCode('-,1'));
const tooBig = batchOf(codes(['4294967296', '1']), form, [], seed, tasks);
expect(
	'codes past an int are refused as holding none',
	typeof tooBig === 'string' && tooBig.includes('no code'),
	tooBig
);
const cover = batchOf(codes(['1,2', '']), { ...form, task_type: 'cover' }, [], seed, tasks);
expect("a cover's codes are each request's own", typeof cover !== 'string', cover);

// The takes cap /props says (cli.max_takes, #1182): 4 compositions at Batch
// 3 are refused by it, not cut to 9, and no batch is built before /props
// has first said it. A Batch of 2.5 is 2, as the server reads it.
const many = batchOf(codes(['', '', '', '']), { ...form, synth_batch_size: 3 }, [], seed, tasks, 9);
expect('past the cap is refused', typeof many === 'string' && many.includes('9 takes'), many);
const unloadedCap = buildSynthBatch(codes(['', '']), form, [], seed, tasks, undefined);
expect(
	'no batch is built before /props has first said the cap',
	typeof unloadedCap === 'string' && unloadedCap.includes('not loaded'),
	unloadedCap
);
const otherCap = batchOf(codes(['', '', '']), { ...form, synth_batch_size: 3 }, [], seed, tasks, 8);
expect(
	'the cap is the one /props says',
	typeof otherCap === 'string' && otherCap.includes('8 takes'),
	otherCap
);
// The cap as /props says it, and the words for none (#1182).
expect('a cap is read from /props', takesCapOf({ cli: { max_takes: 9 } }) === 9);
expect('an older /props says none', takesCapOf({ cli: {} }) === undefined);
expect('no /props says none', takesCapOf(null) === undefined);
for (const bad of [0, -3, 2.5, '9x', '9', true, [9], null]) {
	expect(
		`a cap of ${JSON.stringify(bad)} is none`,
		takesCapOf({ cli: { max_takes: bad } }) === undefined
	);
}
expect(
	'none before /props loads says it has not loaded',
	noTakesCapWords(false).includes('not loaded')
);
expect(
	'none from a loaded /props says the server is older',
	noTakesCapWords(true).includes('older')
);
// The Batch input's max shares the cap among the compositions sent.
expect('one composition may ask the whole cap', batchMax(9, 1) === 9);
expect('three share it', batchMax(9, 3) === 3);
expect('none pending is the whole cap', batchMax(9, 0) === 9);
expect('more than the cap still asks one', batchMax(9, 12) === 1);
expect('no cap, no max', batchMax(undefined, 3) === undefined);

const half = built(batchOf(pending, { ...form, synth_batch_size: 2.5 }, [], seed));
expect(
	'a fractional Batch is whole',
	half.expanded.length === 4 && half.toSend[0].synth_batch_size === 2,
	half
);
// Exactly 9 takes run (#1182): 3 compositions at Batch 3.
const nine = batchOf(codes(['', '', '']), { ...form, synth_batch_size: 3 }, [], seed, tasks, 9);
expect('exactly 9 takes run', typeof nine !== 'string' && nine.expanded.length === 9, nine);
// A Batch below 1, or none, is 1: one take a composition.
for (const below of [0, -2, 0.5, '', undefined]) {
	const b = batchOf(pending, { ...form, synth_batch_size: below as number }, [], seed);
	expect(
		`a Batch of ${JSON.stringify(below)} is 1`,
		typeof b !== 'string' &&
			b.expanded.length === 2 &&
			b.toSend.every((r) => r.synth_batch_size === 1),
		b
	);
}
// A Seed's takes run from it up, in the engine's [0, UINT32_MAX] (request.h):
// one whose last take passes it is refused -- Infinity too, which JSON would
// send as null -- and a random seed is held below it.
const atBatch2 = (s: number) =>
	batchOf(pending, { ...form, seed: s, synth_batch_size: 2 }, [], seed);
expect('a Seed whose last take is the most runs', typeof atBatch2(SEED_MAX - 1) !== 'string');
for (const big of [SEED_MAX, 2 ** 53, 1e400]) {
	const b = atBatch2(big);
	expect(`a Seed of ${big} at Batch 2 is refused`, typeof b === 'string' && b.includes('0 to'), b);
}
for (const negative of [-1, -1e400, ' ']) {
	const b = built(atBatch2(negative as number));
	expect(
		`a Seed of ${JSON.stringify(negative)} is a random one`,
		b.toSend.every((r) => (r.seed as number) >= 0 && (r.seed as number) < SEED_MAX),
		b
	);
}
const topRandom = built(batchOf(pending, { ...form, synth_batch_size: 2 }, [], () => SEED_MAX));
expect(
	"a random seed's takes stay in range",
	topRandom.expanded.every((r) => (r.seed as number) <= SEED_MAX),
	topRandom.expanded
);
// The cap is said before the Seed: a Batch past it is the cap's to refuse.
const hugeBatch = batchOf(
	pending,
	{ ...form, seed: 5, synth_batch_size: 1e20 },
	[],
	seed,
	undefined,
	9
);
expect(
	'a huge Batch is refused by the cap, not the Seed',
	typeof hugeBatch === 'string' && hugeBatch.includes('takes at most'),
	hugeBatch
);
const hugeUnloaded = buildSynthBatch(
	pending,
	{ ...form, seed: 5, synth_batch_size: 1e20 },
	[],
	seed,
	undefined,
	undefined
);
expect(
	'a huge Batch with no cap loaded builds no take list',
	typeof hugeUnloaded === 'string' && hugeUnloaded.includes('not loaded'),
	hugeUnloaded
);
// A fractional Seed is whole, as the server reads it (toward zero), so the
// take list says the seeds that ran.
const fractional = built(batchOf(pending, { ...form, seed: 5.5 }, [], seed));
expect(
	'a fractional Seed is whole',
	fractional.toSend.every((r) => r.seed === 5) &&
		fractional.expanded.map((r) => r.seed).join() === '5,6,5,6',
	fractional
);

// two objects with the same fields and values, in any order
const sameFields = (a: object, b: object) =>
	JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());
// A pending request is kept as its content and metadata alone (#1182): the
// LM's echo of a setting is stripped as it is stored, and loading it takes
// every setting from the form -- one section rule for both.
{
	const echo = {
		caption: 'neon',
		lyrics: '[verse]',
		bpm: 120,
		lm_seed: 7,
		audio_codes: '1,2',
		inference_steps: 8,
		lm_temperature: 0.9,
		adapter: 'old',
		task_type: 'cover',
		synth_batch_size: 3
	} as AceRequest;
	const kept = contentOf(echo);
	expect(
		'a pending request keeps its content, metadata and LM settings',
		sameFields(kept, {
			caption: 'neon',
			lyrics: '[verse]',
			bpm: 120,
			lm_seed: 7,
			lm_temperature: 0.9,
			audio_codes: '1,2'
		}),
		kept
	);
	const formNow = {
		caption: 'x',
		lm_temperature: 0.5,
		task_type: 'text2music',
		solver: 'euler'
	} as AceRequest;
	const loaded = withCurrentSettings(kept, formNow);
	expect(
		"loaded, its settings are the form's",
		loaded.lm_temperature === 0.5 && loaded.solver === 'euler',
		loaded
	);
	expect('loaded, its content its own', loaded.caption === 'neon' && loaded.bpm === 120, loaded);
	expect(
		'loaded from the raw echo, the same: no setting of the echo kept',
		sameFields(withCurrentSettings(echo, formNow), loaded),
		withCurrentSettings(echo, formNow)
	);
}

// A pending request keeps the LM settings it was composed with, and so
// does each take's song; the form's own are not written over them (#1182).
{
	const composed = contentOf({ caption: 'a', lm_temperature: 0.2, solver: 'x' } as AceRequest);
	expect('a pending request keeps its LM settings', composed.lm_temperature === 0.2, composed);
	expect('...and not its other settings', composed.solver === undefined, composed);
	const b = built(batchOf([composed], { caption: 'a', lm_temperature: 0.6 }, [], seed));
	expect(
		"a take's song keeps its composition's LM settings",
		b.expanded[0].lm_temperature === 0.2,
		b.expanded[0]
	);
	const loaded = withCurrentSettings(composed, { caption: 'f', lm_temperature: 0.6 } as AceRequest);
	expect('loaded into the form, the form keeps its own', loaded.lm_temperature === 0.6, loaded);
}
// Saving the form back into a pending request keeps the LM settings it was
// composed with, then the synth's take records them (#1182): save, then synth.
{
	const composed = contentOf({ caption: 'a', lyrics: 'x', lm_temperature: 0.9 } as AceRequest);
	const formNow = {
		caption: 'a edited',
		lyrics: 'y',
		lm_temperature: 0.3,
		solver: 'euler'
	} as AceRequest;
	const saved = savedPending(composed, formNow);
	expect('the save takes the edits', saved.caption === 'a edited' && saved.lyrics === 'y', saved);
	expect('...and keeps the composed LM settings', saved.lm_temperature === 0.9, saved);
	expect('...and no other setting', saved.solver === undefined, saved);
	const b = built(batchOf([saved], formNow, [], seed));
	expect(
		"the take's song says the composed LM settings",
		b.expanded[0].lm_temperature === 0.9,
		b.expanded[0]
	);
	expect(
		'with nothing pending, the form is the composition',
		savedPending(undefined, formNow).lm_temperature === 0.3
	);
}
expect(
	'a caption alone holds no settings',
	!holdsSettings({ caption: '', duration: 0, use_cot_caption: true } as AceRequest)
);
expect('a task holds a setting', holdsSettings({ caption: '', task_type: 'cover' } as AceRequest));
expect('an empty one holds none', !holdsSettings({ caption: '', solver: '' } as AceRequest));
// ...and the LM model it was composed on, which its take's song keeps; the
// /synth request is the form's routing (#1182 item 27).
{
	const composed = contentOf({
		caption: 'a',
		lm_model: 'lm-a.gguf',
		synth_model: 'dit-a'
	} as AceRequest);
	expect('a pending request keeps its LM model', composed.lm_model === 'lm-a.gguf', composed);
	expect('...but not its DiT', composed.synth_model === undefined, composed);
	const b = built(
		batchOf([composed], { caption: 'a', lm_model: 'lm-b.gguf', synth_model: 'dit-b' }, [], seed)
	);
	expect(
		"a take's song keeps its composition's LM model",
		b.expanded[0].lm_model === 'lm-a.gguf',
		b.expanded[0]
	);
	expect("...and the form's DiT", b.expanded[0].synth_model === 'dit-b', b.expanded[0]);
	expect(
		"the /synth request is the form's routing",
		b.toSend[0].lm_model === 'lm-b.gguf',
		b.toSend[0]
	);
	const kept = savedPending(composed, { caption: 'a2', lm_model: 'lm-b.gguf' } as AceRequest);
	expect('a save keeps the composed LM model', kept.lm_model === 'lm-a.gguf', kept);
}
// A result whose echo names no LM model keeps the one its request asked
// (#1182): the server resolved an empty one and doesn't say which.
expect(
	'a result keeps the asked LM model when the echo names none',
	composedOf({ caption: 'a' } as AceRequest, { caption: 'a', lm_model: 'lm-a.gguf' } as AceRequest)
		.lm_model === 'lm-a.gguf'
);
expect(
	"...and the echo's own when it names one",
	composedOf(
		{ caption: 'a', lm_model: 'lm-e.gguf' } as AceRequest,
		{ caption: 'a', lm_model: 'lm-a.gguf' } as AceRequest
	).lm_model === 'lm-e.gguf'
);
expect(
	'a null caption is kept as none',
	contentOf({ caption: null } as unknown as AceRequest).caption === ''
);

// An adapter is dropped only once a /props has said the server lacks it;
// before one loads, the server says it (#1182 item 10).
expect('an adapter before /props is kept', keptAdapter('mine', undefined) === 'mine');
expect('an adapter /props lists is kept', keptAdapter('mine', ['mine']) === 'mine');
expect('an adapter /props does not list is dropped', keptAdapter('mine', ['other']) === undefined);
expect('no adapter is none', keptAdapter(undefined, undefined) === undefined);
{
	const b = built(batchOf([{ caption: 'a' }], { caption: 'a', adapter: 'mine' }, undefined, seed));
	expect(
		"a batch before /props lists adapters keeps the form's",
		b.toSend[0].adapter === 'mine',
		b.toSend[0]
	);
}

// A kept LM job's key is resumed within KEPT_LM_JOB_MS of its finish, and
// not past it, nor with no time; a clock a little behind keeps it (#1344).
{
	const now = 1_000_000_000_000;
	expect('a key just saved is fresh', lmJobFresh(now, now));
	expect('a key at the limit is fresh', lmJobFresh(now - KEPT_LM_JOB_MS, now));
	expect('a key past the limit is stale', !lmJobFresh(now - KEPT_LM_JOB_MS - 1, now));
	expect('a key with no time is stale', !lmJobFresh(undefined, now));
	expect('a key a clock stepped back from is fresh', lmJobFresh(now + 1, now));
	expect('a key far in the future is stale', !lmJobFresh(now + KEPT_LM_JOB_MS + 1, now));
}

// A text2music batch has one duration, so the requests are sent as one
// /synth per duration, in the order each first comes; an unset one is the
// server's default, one group; a source task, or one no row is listed for,
// groups whole (cadenza-audio #1162).
{
	const of = (...d: (number | undefined)[]) => d.map((duration) => ({ caption: 'c', duration }));
	const groups = (
		p: AceRequest[],
		task = 'text2music',
		t: readonly AceTaskInfo[] | undefined = tasks
	) => JSON.stringify(durationGroups(p, task, t));
	expect('one duration, one group', groups(of(30, 30, 30)) === '[[0,1,2]]', groups(of(30, 30, 30)));
	expect(
		'three durations, three groups in order',
		groups(of(120, 90, 120, 60)) === '[[0,2],[1],[3]]',
		groups(of(120, 90, 120, 60))
	);
	expect('unset and 0 are the default', groups(of(undefined, 0, -1)) === '[[0,1,2]]');
	expect('as a float: 30.0000001 is 30', groups(of(30, 30.0000001)) === '[[0,1]]');
	expect('a cover groups whole', groups(of(30, 60), 'cover') === '[[0,1]]');
	expect('no rows: one group', groups(of(30, 60), 'text2music', []) === '[[0,1]]');
}
// A duration that sets the length short of one latent frame is refused as
// the server refuses it, by /props' frame rule, and not without one; codes
// set the length, so a short duration with them is sent (#1351).
{
	const frames = frameRuleOf({ cli: { latent_fps: 25, frame_slack: 0.01 } })!;
	const short = [{ caption: 'c', duration: 0.02 }];
	const refused = buildSynthBatch(short, form, [], seed, tasks, 9, frames);
	expect(
		'a 0.02 s duration is refused',
		typeof refused === 'string' && /too short/.test(refused),
		refused
	);
	expect(
		'one frame is sent',
		typeof buildSynthBatch([{ caption: 'c', duration: 0.04 }], form, [], seed, tasks, 9, frames) !==
			'string'
	);
	expect(
		'no rule: the server says it',
		typeof buildSynthBatch(short, form, [], seed, tasks, 9) !== 'string'
	);
	expect(
		'codes set the length',
		typeof buildSynthBatch(
			[{ caption: 'c', duration: 0.02, audio_codes: '1,2' }],
			form,
			[],
			seed,
			tasks,
			9,
			frames
		) !== 'string'
	);
}
if (failed) {
	console.error(`${failed} failed`);
	process.exit(1);
}
console.log('fields: ok');
