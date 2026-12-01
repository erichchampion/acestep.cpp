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

function listed(session: RunStore): string[] {
	try {
		const keys = JSON.parse(session.getItem(SESSION_KEY) ?? '[]');
		return Array.isArray(keys) ? keys.filter((k): k is string => typeof k === 'string') : [];
	} catch {
		return [];
	}
}

function list(session: RunStore, keys: string[]) {
	try {
		if (keys.length > 0) session.setItem(SESSION_KEY, JSON.stringify(keys));
		else session.removeItem(SESSION_KEY);
	} catch {
		// full or blocked: a load without locks then finds none of its own
	}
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
		end: release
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

// every saved run of `kind`, newest first, unclaimed: for a look at their
// values, not a resume
export function savedRuns<T>(kind: RunKind, deps: RunDeps): Run<T>[] {
	return savedIds(deps.storage, kind).map((id) => runOf<T>(kind, id, deps, () => {}));
}

function waited(e: unknown): boolean {
	return e instanceof Error && (e.name === 'AbortError' || e.name === 'TimeoutError');
}

// Each saved run of `kind` that no live page runs, newest first and one at a
// time, handed to `resume` with its value as read inside its lock, which is
// held until `resume` settles. A run whose key went while the load waited is
// skipped. `resume` owns its run's key from there: it clears it, or leaves it
// for a later load. A run whose lock isn't free within the wait is another
// page's, and left.
export async function claimRuns<T>(
	kind: RunKind,
	deps: RunDeps,
	resume: (run: Run<T>, value: T) => Promise<void>
): Promise<void> {
	const mine = new Set(listed(deps.session));
	for (const id of savedIds(deps.storage, kind)) {
		const run = runOf<T>(kind, id, deps, () => {});
		if (!deps.locks) {
			if (!deps.reloaded || !mine.has(runKey(kind, id))) continue;
			const value = run.read();
			if (value != null) await resume(run, value);
			continue;
		}
		try {
			await deps.locks.request(
				runKey(kind, id),
				{ signal: AbortSignal.timeout(deps.waitMs ?? CLAIM_WAIT_MS) },
				async () => {
					const value = run.read();
					if (value != null) await resume(run, value);
				}
			);
		} catch (e) {
			// waited out: another page runs it. Anything else is resume's own,
			// which it says itself
			if (!waited(e)) console.warn('ace: a saved job could not be resumed', e);
		}
	}
}

// A key an older page saved for every tab (`ace-job-synth`, `ace-job-lm`),
// moved to a run of its own for claimRuns to find, as `adopt` reads it (null:
// dropped). Listed as this tab's, so a reload without locks resumes it as
// the old page did.
export function adoptOldKey<T>(
	kind: RunKind,
	deps: RunDeps,
	oldKey: string,
	adopt: (raw: string) => T | null,
	now = Date.now()
) {
	let raw: string | null = null;
	try {
		raw = deps.storage.getItem(oldKey);
		deps.storage.removeItem(oldKey);
	} catch {
		return;
	}
	const value = raw == null ? null : adopt(raw);
	if (value == null) return;
	const id = newRunId(now);
	if (runOf<T>(kind, id, deps, () => {}).save(value))
		list(deps.session, [...listed(deps.session), runKey(kind, id)]);
}
