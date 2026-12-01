// A job a page runs for its form -- an LM call, a synth run -- saved under a
// key of its own, and held by a Web Lock of the key's name for as long as the
// page runs it (cadenza-audio #1344). The keys are in localStorage, which
// every tab shares:
//
// - a run writes and clears only its own key, so a tab's run never
//   overwrites or clears another tab's;
// - a load resumes a saved run only once it holds that run's lock, and reads
//   the key again inside it. A run another page still runs keeps its lock, so
//   the load leaves it; two loads racing for a closed tab's run both ask for
//   its lock, and one gets it. The load waits a little for a lock before
//   leaving the run, which covers a reload: the page it replaces is still
//   letting go of its locks.
//
// Without Web Locks (a page served over plain http to another machine) no
// load can tell a live tab's run from a closed one's, so a load resumes only
// the runs its own tab started, and only when it reloads that tab: each tab
// lists its runs in its sessionStorage, which a reload keeps.
//
// No value imports: test/runs.test.ts loads this file under Node's own
// TypeScript support, with storage and locks of its own.

// the Storage calls a run makes: localStorage's, or sessionStorage's
export interface RunStore {
	readonly length: number;
	key(index: number): string | null;
	getItem(key: string): string | null;
	setItem(key: string, value: string): void;
	removeItem(key: string): void;
}

// the LockManager call a run makes
export interface RunLocks {
	request(
		name: string,
		options: { signal?: AbortSignal },
		callback: (lock: unknown) => Promise<unknown>
	): Promise<unknown>;
}

export interface RunDeps {
	// every tab's runs (localStorage)
	storage: RunStore;
	// this tab's run keys (sessionStorage), for a load without locks
	session: RunStore;
	// navigator.locks, or null where the page has none
	locks: RunLocks | null;
	// whether this load is a reload of its tab
	reloaded: boolean;
	// how long a load waits for a run's lock before leaving the run
	waitMs?: number;
}

export type RunKind = 'lm' | 'synth';

export const RUN_PREFIX = 'ace-run-';
// long enough for the page a reload replaces to let go of its locks, short
// enough that a run another tab holds is left soon
export const CLAIM_WAIT_MS = 3000;
const SESSION_KEY = 'ace-runs';

// a run's key, which is also its lock's name
export function runKey(kind: RunKind, id: string): string {
	return `${RUN_PREFIX}${kind}-${id}`;
}

// a new run's id: its start time first, so ids sort oldest to newest
export function newRunId(now: number, random: () => number = Math.random): string {
	const tail = Math.floor(random() * 36 ** 8)
		.toString(36)
		.padStart(8, '0');
	return now.toString(36).padStart(9, '0') + '-' + tail;
}

export interface Run<T> {
	readonly id: string;
	// the run's saved value, or none
	read(): T | null;
	// false when storage is full or blocked: the run goes on unsaved, and a
	// load has no key to resume
	save(value: T): boolean;
	// the run's key gone: nothing for a load to resume
	clear(): void;
	// the run's lock let go; its key, if still saved, a later load's to resume
	end(): void;
}

// a list of strings kept under `name` in `store` (a tab's sessionStorage:
// its runs, its understands): none when unread or unreadable
export function readList(store: RunStore, name: string): string[] {
	try {
		const items = JSON.parse(store.getItem(name) ?? '[]');
		return Array.isArray(items) ? items.filter((k): k is string => typeof k === 'string') : [];
	} catch {
		return [];
	}
}

// the list kept, or gone when empty; full or blocked storage keeps nothing
export function writeList(store: RunStore, name: string, items: string[]) {
	try {
		if (items.length > 0) store.setItem(name, JSON.stringify(items));
		else store.removeItem(name);
	} catch {
		// full or blocked: a load then finds none listed
	}
}

const listed = (session: RunStore) => readList(session, SESSION_KEY);
const list = (session: RunStore, keys: string[]) => writeList(session, SESSION_KEY, keys);

// storage the page can't use (blocked site data): it holds nothing and
// keeps nothing, so a run goes on unsaved
export const NO_STORE: RunStore = {
	length: 0,
	key: () => null,
	getItem: () => null,
	setItem: () => {
		throw new Error('storage is blocked');
	},
	removeItem: () => {}
};

// A load that isn't a reload starts its tab's list afresh: a duplicated
// tab's sessionStorage is a copy of its original's, whose runs are still
// the original's. A same-tab navigation's runs, left unheld, any load claims.
export function forgetInherited(deps: RunDeps) {
	if (!deps.reloaded) list(deps.session, []);
}

// a signal that aborts after `ms`, where AbortSignal.timeout is missing too,
// and a call that stops its timer once it's no longer waited on
function timeoutSignal(ms: number): { signal: AbortSignal; done: () => void } {
	if (typeof AbortSignal.timeout === 'function')
		return { signal: AbortSignal.timeout(ms), done: () => {} };
	const controller = new AbortController();
	const timer = setTimeout(
		() => controller.abort(Object.assign(new Error('timed out'), { name: 'TimeoutError' })),
		ms
	);
	return { signal: controller.signal, done: () => clearTimeout(timer) };
}

function runOf<T>(kind: RunKind, id: string, deps: RunDeps, release: () => void): Run<T> {
	const key = runKey(kind, id);
	return {
		id,
		read() {
			try {
				const raw = deps.storage.getItem(key);
				return raw == null ? null : (JSON.parse(raw) as T);
			} catch {
				return null;
			}
		},
		save(value) {
			try {
				deps.storage.setItem(key, JSON.stringify(value));
				return true;
			} catch (e) {
				console.warn('ace: could not save the job', e);
				return false;
			}
		},
		clear() {
			try {
				deps.storage.removeItem(key);
			} catch {
				// blocked: nothing was saved
			}
			list(
				deps.session,
				listed(deps.session).filter((k) => k !== key)
			);
		},
		end() {
			release();
			// a run that saved nothing -- its first send failed -- leaves no
			// entry in its tab's list
			if (this.read() == null)
				list(
					deps.session,
					listed(deps.session).filter((k) => k !== key)
				);
		}
	};
}

// the lock `name`, held until the returned call lets it go
function hold(locks: RunLocks, name: string): Promise<() => void> {
	return new Promise((granted, refused) => {
		let release!: () => void;
		const held = new Promise<void>((r) => (release = r));
		locks
			.request(name, {}, async () => {
				granted(release);
				await held;
			})
			.catch(refused);
	});
}

// a new run, its lock held from before its key is first saved -- so no load
// finds the key with no page holding it -- until its end()
export async function startRun<T>(kind: RunKind, deps: RunDeps, now = Date.now()): Promise<Run<T>> {
	const id = newRunId(now);
	let release = () => {};
	if (deps.locks) {
		try {
			release = await hold(deps.locks, runKey(kind, id));
		} catch {
			// locks refused (an opaque origin): the run is saved unheld
		}
	}
	list(deps.session, [...listed(deps.session), runKey(kind, id)]);
	return runOf<T>(kind, id, deps, release);
}

// the ids of every saved run of `kind`, newest first
function savedIds(storage: RunStore, kind: RunKind): string[] {
	const prefix = runKey(kind, '');
	const ids: string[] = [];
	try {
		for (let i = 0; i < storage.length; i++) {
			const key = storage.key(i);
			if (key?.startsWith(prefix)) ids.push(key.slice(prefix.length));
		}
	} catch {
		// blocked: none saved that can be read
	}
	return ids.sort().reverse();
}

// every saved run of `kind` this tab lists as its own -- started here, or
// claimed here -- newest first, unclaimed: for a look at their values, not a
// resume. Another tab's are its own to keep or clear.
export function ownRuns<T>(kind: RunKind, deps: RunDeps): Run<T>[] {
	const mine = new Set(listed(deps.session));
	return savedIds(deps.storage, kind)
		.filter((id) => mine.has(runKey(kind, id)))
		.map((id) => runOf<T>(kind, id, deps, () => {}));
}

// How old another tab's run may grow before a load without locks drops its
// key: no lock says whether its page still runs it, and no load of another
// tab would ever claim it. Far longer than any run.
export const STALE_RUN_MS = 24 * 60 * 60 * 1000;

// when run `id` started, from its id (newRunId's)
function startedAt(id: string): number {
	const t = parseInt(id.split('-')[0], 36);
	return Number.isFinite(t) ? t : 0;
}

function own(session: RunStore, key: string) {
	const keys = listed(session);
	if (!keys.includes(key)) list(session, [...keys, key]);
}

function waited(e: unknown): boolean {
	return e instanceof Error && (e.name === 'AbortError' || e.name === 'TimeoutError');
}

// Each saved run of `kind` that no live page runs, handed to `resume` with
// its value as read inside its lock, which is held until `resume` settles.
// Every run's lock is asked for at once, so a load waits once however many
// runs other pages hold; the resumes go one at a time, newest first. A run
// whose key went while the load waited is skipped. A claimed run is listed as
// this tab's, and `resume` owns its key from there: it clears it, or leaves
// it for a later load. A run whose lock isn't free within the wait is another
// page's, and left. Without locks -- none, or refused (an opaque origin) --
// a reload resumes the runs its tab lists, and another tab's run past
// STALE_RUN_MS is dropped.
export async function claimRuns<T>(
	kind: RunKind,
	deps: RunDeps,
	resume: (run: Run<T>, value: T) => Promise<void>,
	now = Date.now()
): Promise<void> {
	const mine = new Set(listed(deps.session));
	let turn: Promise<unknown> = Promise.resolve();
	const claims = savedIds(deps.storage, kind).map((id) => {
		const run = runOf<T>(kind, id, deps, () => {});
		const key = runKey(kind, id);
		const before = turn;
		const take = async () => {
			await before;
			const value = run.read();
			if (value == null) {
				// gone while the load waited -- or there but unreadable: dropped
				run.clear();
				return;
			}
			own(deps.session, key);
			await resume(run, value);
		};
		const unlocked = async () => {
			if (deps.reloaded && mine.has(key)) return take();
			if (!mine.has(key) && now - startedAt(id) > STALE_RUN_MS) run.clear();
			await before;
		};
		let claim: Promise<unknown>;
		if (!deps.locks) {
			claim = unlocked();
		} else {
			let granted = false;
			const wait = timeoutSignal(deps.waitMs ?? CLAIM_WAIT_MS);
			claim = deps.locks
				.request(key, { signal: wait.signal }, async () => {
					granted = true;
					wait.done();
					await take();
				})
				.catch((e) => {
					// refused before it was asked for: as with no locks
					if (!granted && !waited(e)) return unlocked();
					// waited out -- another page runs it -- or resume's own failure,
					// which it says itself; the next waits its turn either way
					if (granted) console.warn('ace: a saved job could not be resumed', e);
					return before;
				});
		}
		turn = claim.catch(() => {});
		return claim;
	});
	await Promise.allSettled(claims);
}

// A key an older page saved for every tab (`ace-job-synth`, `ace-job-lm`),
// moved to a run of its own for claimRuns to find, as `adopt` reads it (null:
// dropped), and listed as this tab's. Only by a reload -- the old page's own
// tab, as the old page resumed it: an older page still open in another tab
// holds no lock a load would wait for, and would be resumed twice. Under one
// lock, so two reloads at once can't each make a copy.
export async function adoptOldKey<T>(
	kind: RunKind,
	deps: RunDeps,
	oldKey: string,
	adopt: (raw: string) => T | null,
	now = Date.now()
) {
	const move = () => {
		let raw: string | null = null;
		try {
			raw = deps.storage.getItem(oldKey);
			if (raw == null) return;
			deps.storage.removeItem(oldKey);
		} catch {
			return;
		}
		const value = adopt(raw);
		if (value == null) return;
		const id = newRunId(now);
		if (runOf<T>(kind, id, deps, () => {}).save(value)) own(deps.session, runKey(kind, id));
	};
	if (!deps.reloaded) return;
	if (deps.locks) {
		try {
			await deps.locks.request(RUN_PREFIX + 'adopt', {}, async () => move());
			return;
		} catch {
			// refused: as with no locks
		}
	}
	move();
}
