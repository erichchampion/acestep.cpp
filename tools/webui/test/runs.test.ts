// A page's saved runs (cadenza-audio #1344): each under a key of its own and
// held by a lock while its page runs it, so a load resumes only the runs no
// live page runs -- once, however many loads race for it -- and a tab's run
// never writes another's key. Run with Node's own TypeScript support, no
// packages: `node tools/webui/test/runs.test.ts` (ctest test-webui-runs).
// Pages here share one localStorage and one lock manager, as a browser's
// tabs do, each with its own sessionStorage.

import {
	adoptOldKey,
	claimRuns,
	newRunId,
	runKey,
	savedRuns,
	startRun,
	type Run,
	type RunDeps,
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
	expect('and its key is gone', savedRuns('synth', page(b)).length === 0);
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
	expect('the LM run left', savedRuns<Job>('lm', deps)[0]?.read()?.id === 'lm');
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
	// an older page's shared key: moved to a run of its own, then resumed
	const b = browser();
	b.storage.setItem('ace-job-synth', JSON.stringify({ id: 'legacy' }));
	b.storage.setItem('ace-job-lm', 'not json');
	const deps = page(b, { reloaded: true });
	adoptOldKey<Job>('synth', deps, 'ace-job-synth', (raw) => JSON.parse(raw));
	adoptOldKey<Job>('lm', deps, 'ace-job-lm', () => null);
	expect('the old keys are gone', b.storage.length === 1, [...b.storage.items.keys()]);
	const seen = await resumed(deps);
	expect('an adopted key is resumed', seen.join() === 'legacy', seen);
	expect('one adopt reads as nothing is dropped', savedRuns('lm', deps).length === 0);
}

clearInterval(alive);
if (failed) {
	console.error(`${failed} failed`);
	process.exit(1);
}
console.log('runs: ok');
