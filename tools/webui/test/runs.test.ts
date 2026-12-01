// A page's saved runs (cadenza-audio #1344): each under a key of its own and
// held by a lock while its page runs it, so a load resumes only the runs no
// live page runs -- once, however many loads race for it -- and a tab's run
// never writes another's key. Run with Node's own TypeScript support, no
// packages: `node tools/webui/test/runs.test.ts` (ctest test-webui-runs).
// Pages here share one localStorage and one lock manager, as a browser's
// tabs do, each with its own sessionStorage.

import {
	adoptOldKey,
	forgetInherited,
	NO_STORE,
	claimRuns,
	newRunId,
	runKey,
	ownRuns,
	STALE_RUN_MS,
	startRun,
	type Run,
	type RunDeps,
	type RunKind,
	type RunLocks,
	type RunStore
} from '../src/lib/runs.ts';

let failed = 0;
function expect(what: string, ok: boolean, got?: unknown): void {
	if (!ok) {
		failed++;
		console.error(`FAIL: ${what}${got === undefined ? '' : `: ${JSON.stringify(got)}`}`);
	}
}

class Store implements RunStore {
	items = new Map<string, string>();
	get length() {
		return this.items.size;
	}
	key(i: number) {
		return [...this.items.keys()][i] ?? null;
	}
	getItem(k: string) {
		return this.items.get(k) ?? null;
	}
	setItem(k: string, v: string) {
		this.items.set(k, v);
	}
	removeItem(k: string) {
		this.items.delete(k);
	}
}

// exclusive locks, granted in the order asked, a waiter given up when its
// signal aborts -- as the Web Locks API's
class Locks implements RunLocks {
	private tails = new Map<string, Promise<void>>();
	request(
		name: string,
		options: { signal?: AbortSignal },
		callback: (lock: unknown) => Promise<unknown>
	): Promise<unknown> {
		const before = this.tails.get(name) ?? Promise.resolve();
		let done!: () => void;
		const mine = new Promise<void>((r) => (done = r));
		this.tails.set(
			name,
			before.then(() => mine)
		);
		return new Promise((resolve, reject) => {
			let granted = false;
			let gaveUp = false;
			options.signal?.addEventListener('abort', () => {
				if (granted) return;
				gaveUp = true;
				done();
				reject(options.signal!.reason);
			});
			void before.then(async () => {
				if (gaveUp) return;
				granted = true;
				try {
					resolve(await callback({ name }));
				} catch (e) {
					reject(e);
				} finally {
					done();
				}
			});
		});
	}
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
// AbortSignal.timeout's timer doesn't hold Node's event loop open, as a
// page's would: this does, until the checks are done
const alive = setInterval(() => {}, 1000);

// the saved runs' keys of `kind`
function keys(b: ReturnType<typeof browser>, kind: RunKind): string[] {
	return [...b.storage.items.keys()].filter((k) => k.startsWith(runKey(kind, '')));
}

function browser() {
	return { storage: new Store(), locks: new Locks() };
}
function page(
	b: ReturnType<typeof browser>,
	opts: { reloaded?: boolean; session?: Store; locks?: boolean } = {}
): RunDeps {
	return {
		storage: b.storage,
		session: opts.session ?? new Store(),
		locks: opts.locks === false ? null : b.locks,
		reloaded: opts.reloaded ?? false,
		waitMs: 60
	};
}

type Job = { id: string };
async function resumed(deps: RunDeps, hold = 0): Promise<string[]> {
	const seen: string[] = [];
	await claimRuns<Job>('synth', deps, async (run, job) => {
		seen.push(job.id);
		await sleep(hold);
		run.clear();
	});
	return seen;
}

// ids sort by their start, oldest first
expect(
	'ids sort by start',
	newRunId(1000, () => 0.9) < newRunId(2000, () => 0.1) &&
		newRunId(Date.now()).length === newRunId(0).length
);

{
	// another tab's live run is left: its lock is held, and its key kept
	const b = browser();
	const a = await startRun<Job>('synth', page(b));
	a.save({ id: 'job-a' });
	expect('a live tab runs, another load leaves it', (await resumed(page(b))).length === 0);
	expect('its key is kept', a.read()?.id === 'job-a');

	// closed: the tab let its lock go, its key still saved -- resumed once
	a.end();
	const first = resumed(page(b), 20);
	const second = resumed(page(b), 20);
	const both = [...(await first), ...(await second)];
	expect('a closed tab’s run is resumed by one of two racing loads', both.length === 1, both);
	expect('and its key is gone', keys(b, 'synth').length === 0);
}

{
	// a reload: the page it replaces lets its locks go a little after the
	// new page asks, which waits for them
	const b = browser();
	const session = new Store();
	const a = await startRun<Job>('synth', page(b, { session }));
	a.save({ id: 'job-r' });
	setTimeout(() => a.end(), 20);
	const seen = await resumed(page(b, { session, reloaded: true }));
	expect('a reload resumes its own run once the old page lets go', seen[0] === 'job-r', seen);
}

{
	// each run writes only its own key
	const b = browser();
	const a = await startRun<Job>('synth', page(b));
	const c = await startRun<Job>('synth', page(b));
	a.save({ id: 'a' });
	c.save({ id: 'c' });
	c.clear();
	expect('a tab’s clear leaves another tab’s key', a.read()?.id === 'a' && c.read() === null);
	expect('two runs, two keys', runKey('synth', a.id) !== runKey('synth', c.id));
	a.end();
	c.end();
}

{
	// a key whose run cleared it while the load waited is skipped
	const b = browser();
	const a = await startRun<Job>('synth', page(b));
	a.save({ id: 'quick' });
	setTimeout(() => {
		a.clear();
		a.end();
	}, 10);
	expect(
		'a run that ends while a load waits is not resumed',
		(await resumed(page(b))).length === 0
	);
}

{
	// newest first; each kind its own
	const b = browser();
	const deps = page(b);
	const old = await startRun<Job>('synth', deps, 1000);
	const recent = await startRun<Job>('synth', deps, 2000);
	const lm = await startRun<Job>('lm', deps, 3000);
	old.save({ id: 'old' });
	recent.save({ id: 'recent' });
	lm.save({ id: 'lm' });
	for (const r of [old, recent, lm]) r.end();
	const seen = await resumed(page(b));
	expect('newest first, the synth runs alone', seen.join() === 'recent,old', seen);
	expect('the LM run left', keys(b, 'lm').length === 1);
}

{
	// without locks: only a reload's own runs
	const b = browser();
	const mine = new Store();
	const a = await startRun<Job>('synth', page(b, { session: mine, locks: false }));
	const other = await startRun<Job>('synth', page(b, { locks: false }));
	a.save({ id: 'mine' });
	other.save({ id: 'other' });
	expect(
		'no locks, no reload: nothing resumed',
		(await resumed(page(b, { session: mine, locks: false }))).length === 0
	);
	const seen = await resumed(page(b, { session: mine, locks: false, reloaded: true }));
	expect('no locks: a reload resumes its own run alone', seen.join() === 'mine', seen);
	expect('the other tab’s key kept', other.read()?.id === 'other');
}

{
	// a run's lock is held from before its first save
	const b = browser();
	const a: Run<Job> = await startRun<Job>('synth', page(b));
	a.save({ id: 'held' });
	let got = false;
	await b.locks
		.request(runKey('synth', a.id), { signal: AbortSignal.timeout(20) }, async () => {
			got = true;
		})
		.catch(() => {});
	expect('a started run’s lock is held', !got);
	a.end();
}

{
	// an older page's shared key: moved to a run of its own, once however
	// many loads race for it, then resumed
	const b = browser();
	b.storage.setItem('ace-job-synth', JSON.stringify({ id: 'legacy' }));
	b.storage.setItem('ace-job-lm', 'not json');
	const deps = page(b, { reloaded: true });
	await Promise.all([
		adoptOldKey<Job>('synth', deps, 'ace-job-synth', (raw) => JSON.parse(raw)),
		adoptOldKey<Job>('synth', page(b), 'ace-job-synth', (raw) => JSON.parse(raw)),
		adoptOldKey<Job>('lm', deps, 'ace-job-lm', () => null)
	]);
	expect('the old keys are gone, one copy made', b.storage.length === 1, [
		...b.storage.items.keys()
	]);
	const seen = await resumed(deps);
	expect('an adopted key is resumed', seen.join() === 'legacy', seen);
	expect('one adopt reads as nothing is dropped', keys(b, 'lm').length === 0);

	// only a reload adopts -- the old page's own tab -- locks or none: an
	// older page still open elsewhere would be resumed twice
	b.storage.setItem('ace-job-synth', JSON.stringify({ id: 'legacy' }));
	const json = (raw: string) => JSON.parse(raw);
	await adoptOldKey<Job>('synth', page(b, { locks: false }), 'ace-job-synth', json);
	await adoptOldKey<Job>('synth', page(b), 'ace-job-synth', json);
	expect('no reload: not adopted', b.storage.getItem('ace-job-synth') !== null);
}

{
	// a load waits once, however many runs other pages hold: the locks are
	// asked for at once, and the resumes go in turn
	const b = browser();
	const live = [
		await startRun<Job>('synth', page(b), 3000),
		await startRun<Job>('synth', page(b), 2000)
	];
	live.forEach((r, i) => r.save({ id: `live${i}` }));
	const closed = await startRun<Job>('synth', page(b), 1000);
	closed.save({ id: 'closed' });
	closed.end();
	// one wait is 300 ms, two would be 600: the margin a busy runner's
	// timers need
	const from = Date.now();
	const seen = await resumed({ ...page(b), waitMs: 300 });
	const took = Date.now() - from;
	expect('the closed run is resumed past two live ones', seen.join() === 'closed', seen);
	expect('in one wait, not one each', took < 550, took);
	live.forEach((r) => r.end());
}

{
	// resumes go one at a time, newest first, though both locks are free
	const b = browser();
	const deps = page(b);
	for (const [at, id] of [
		[1000, 'old'],
		[2000, 'new']
	] as const) {
		const r = await startRun<Job>('synth', deps, at);
		r.save({ id });
		r.end();
	}
	const order: string[] = [];
	let running = 0;
	let overlapped = false;
	await claimRuns<Job>('synth', page(b), async (run, job) => {
		if (running++ > 0) overlapped = true;
		order.push(job.id);
		await sleep(15);
		running--;
		run.clear();
	});
	expect('one resume at a time, newest first', order.join() === 'new,old' && !overlapped, order);
}

{
	// locks refused (an opaque origin): as with no locks
	const b = browser();
	const session = new Store();
	const refusing: RunLocks = {
		request: () => Promise.reject(Object.assign(new Error('refused'), { name: 'SecurityError' }))
	};
	const deps: RunDeps = { ...page(b, { session, reloaded: true }), locks: refusing };
	const a = await startRun<Job>('synth', deps);
	a.save({ id: 'unheld' });
	const seen = await resumed(deps);
	expect('refused locks: a reload resumes its own run', seen.join() === 'unheld', seen);
}

{
	// without locks, another tab's run past STALE_RUN_MS is dropped; a
	// fresh one, and this tab's own, are left
	const b = browser();
	const mine = new Store();
	const now = 10 * STALE_RUN_MS;
	const stale = await startRun<Job>('synth', page(b, { locks: false }), now - STALE_RUN_MS - 1);
	const fresh = await startRun<Job>('synth', page(b, { locks: false }), now - 1000);
	const own = await startRun<Job>('synth', page(b, { locks: false, session: mine }), 0);
	for (const r of [stale, fresh, own]) r.save({ id: r.id });
	await claimRuns<Job>('synth', page(b, { locks: false, session: mine }), async () => {}, now);
	expect(
		'no locks: only another tab’s stale run is dropped',
		stale.read() === null && fresh.read() !== null && own.read() !== null
	);
}

{
	// a tab's own runs: started or claimed here, not another tab's
	const b = browser();
	const mine = page(b);
	const other = page(b);
	const a = await startRun<Job>('lm', mine);
	const c = await startRun<Job>('lm', other);
	a.save({ id: 'a' });
	c.save({ id: 'c' });
	expect(
		'own runs: this tab’s alone',
		ownRuns<Job>('lm', mine)
			.map((r) => r.read()?.id)
			.join() === 'a'
	);
	c.end();
	await claimRuns<Job>('lm', mine, async () => {});
	expect(
		'a claimed run is this tab’s too',
		ownRuns<Job>('lm', mine)
			.map((r) => r.read()?.id)
			.sort()
			.join() === 'a,c'
	);
	a.end();
}

{
	// a key there but unreadable is dropped by the load that claims it
	const b = browser();
	b.storage.setItem(runKey('synth', newRunId(1000)), '{truncated');
	const seen = await resumed(page(b));
	expect(
		'an unreadable key: dropped, not resumed',
		seen.length === 0 && b.storage.length === 0,
		seen
	);
}

{
	// a duplicated tab's copied list isn't its own; a reload's is
	const b = browser();
	const session = new Store();
	const a = await startRun<Job>('lm', page(b, { session }));
	a.save({ id: 'a' });
	const copy = new Store();
	copy.items = new Map(session.items);
	forgetInherited(page(b, { session: copy }));
	forgetInherited(page(b, { session, reloaded: true }));
	expect('a duplicate owns none', ownRuns('lm', page(b, { session: copy })).length === 0);
	expect('a reload keeps its own', ownRuns('lm', page(b, { session })).length === 1);
	a.end();
}

{
	// blocked storage: a run goes on unsaved
	const deps: RunDeps = { storage: NO_STORE, session: NO_STORE, locks: null, reloaded: false };
	const a = await startRun<Job>('synth', deps);
	expect(
		'blocked storage: nothing saved, nothing thrown',
		!a.save({ id: 'x' }) && a.read() === null
	);
	a.clear();
	await claimRuns('synth', deps, async () => {});
}

{
	// a run that saved nothing leaves no entry in its tab's list; one saved
	// and kept for a later load stays this tab's
	const b = browser();
	const deps = page(b);
	const failed = await startRun<Job>('synth', deps);
	failed.end();
	const kept = await startRun<Job>('synth', deps);
	kept.save({ id: 'kept' });
	kept.end();
	const list = JSON.parse(deps.session.getItem('ace-runs') ?? '[]');
	expect('only the saved run is listed', list.join() === runKey('synth', kept.id), list);
}

clearInterval(alive);
if (failed) {
	console.error(`${failed} failed`);
	process.exit(1);
}
console.log('runs: ok');
