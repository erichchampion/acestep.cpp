import type { Song, AceRequest } from './types.js';
import { lmJobFresh } from './fields.js';
import {
	adoptOldKey,
	forgetInherited,
	NO_STORE,
	readList,
	writeList,
	claimRuns,
	ownRuns,
	startRun,
	type Run,
	type RunDeps,
	type RunStore,
	type RunKind
} from './runs.js';

const DB_NAME = 'ace-songs';
const DB_VERSION = 1;
const STORE = 'songs';

// Module-scoped singleton: one IDB connection for the whole page lifetime.
// The old pattern reopened the DB on every tx(), which leaked handles and
// eventually tripped the "unrecoverable UnknownError" under concurrent
// writes. Connection is lazy, retriable on error (null reset), and shared
// by every put/get/delete call below.
let dbPromise: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
	if (dbPromise) return dbPromise;
	dbPromise = new Promise((resolve, reject) => {
		const req = indexedDB.open(DB_NAME, DB_VERSION);
		req.onupgradeneeded = () => {
			const db = req.result;
			if (!db.objectStoreNames.contains(STORE)) {
				db.createObjectStore(STORE, { keyPath: 'id', autoIncrement: true });
			}
		};
		req.onsuccess = () => resolve(req.result);
		req.onerror = () => {
			dbPromise = null;
			reject(req.error);
		};
	});
	return dbPromise;
}

// wrap a single IDB transaction operation into a promise
function tx<T>(mode: IDBTransactionMode, fn: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
	return open().then(
		(db) =>
			new Promise((resolve, reject) => {
				const store = db.transaction(STORE, mode).objectStore(STORE);
				const req = fn(store);
				req.onsuccess = () => resolve(req.result);
				req.onerror = () => reject(req.error);
			})
	);
}

export function putSong(song: Song): Promise<number> {
	// IDBValidKey -> number (autoIncrement)
	return tx('readwrite', (s) => s.put(song)) as Promise<number>;
}

export function getAllSongs(): Promise<Song[]> {
	return tx('readonly', (s) => s.getAll());
}

export function deleteSong(id: number): Promise<void> {
	return tx('readwrite', (s) => s.delete(id)) as Promise<void>;
}

// A synth run's and an LM call's jobs: each run saved under a key of its
// own and held by a lock while its page runs it, so a load resumes only runs
// no live page runs, and a tab's run never writes another's key (runs.ts,
// cadenza-audio #1344).

// the page's storage, or NO_STORE where its site data is blocked -- whose
// getter itself throws -- so a run goes on unsaved, as it did before runs
function storeOf(get: () => Storage): RunStore {
	try {
		return get();
	} catch {
		return NO_STORE;
	}
}

// read once, as the page loads: a load that isn't a reload starts its tab's
// list of runs afresh (forgetInherited)
const pageLocks = navigator.locks ?? null;
const pageDeps: RunDeps = {
	storage: storeOf(() => localStorage),
	session: storeOf(() => sessionStorage),
	locks: pageLocks,
	reloaded: reloaded()
};
forgetInherited(pageDeps);

// the one key each an older page saved for every tab, adopted as runs
const OLD_SYNTH_KEY = 'ace-job-synth';
const OLD_LM_KEY = 'ace-job-lm';

function runDeps(): RunDeps {
	return pageDeps;
}

// The saved runs of `kind` no live page runs, each read by `parse` (null:
// its key dropped) and handed to `resume` (runs.ts' claimRuns); an older
// page's shared key, `oldKey`, adopted first, read the same way -- as JSON,
// or as the bare text an older page saved.
async function claimParsed<T>(
	kind: RunKind,
	oldKey: string,
	parse: (value: unknown) => T | null,
	resume: (run: Run<T>, value: T) => Promise<void>
) {
	const deps = runDeps();
	await adoptOldKey(kind, deps, oldKey, (raw) => {
		let value: unknown = null;
		try {
			value = JSON.parse(raw);
		} catch {
			// bare text
		}
		return parse(value) ?? parse(raw);
	});
	await claimRuns<unknown>(kind, deps, async (run, value) => {
		const parsed = parse(value);
		if (parsed == null) run.clear();
		else await resume(run as Run<T>, parsed);
	});
}

// a synth run's job as saved: its id and track metadata for proper SongCard
// creation -- no id between two of a run's jobs
export interface PendingJob {
	id: string;
	name: string;
	format: string;
	variant: string;
	tracks: Array<{
		caption: string;
		seed: number;
		duration: number;
		task: string;
		request: AceRequest;
	}>;
	// a synth run's compositions still to send, its later durations' requests
	// as sent, which a reload puts back as pending rather than sends: no job
	// is started that no one asked of this page (cadenza-audio #1162)
	rest?: AceRequest[];
}

function pendingJobOf(value: unknown): PendingJob | null {
	if (!value || typeof value !== 'object') return null;
	const job = value as PendingJob;
	return typeof job.id === 'string' && Array.isArray(job.tracks) ? job : null;
}

// a synth run started: its key saved, cleared and its lock let go by the
// caller
export function startSynthRun(): Promise<Run<PendingJob>> {
	return startRun<PendingJob>('synth', runDeps());
}

// every saved synth run no live page runs, newest first, to `resume`, which
// clears its key (runs.ts' claimRuns); an older page's key first adopted
export function claimSynthRuns(resume: (run: Run<PendingJob>, job: PendingJob) => Promise<void>) {
	return claimParsed('synth', OLD_SYNTH_KEY, pendingJobOf, resume);
}

// an LM job as it is saved: its id and the LM model it was sent with, for a
// resume after a reload to record -- the form may have moved on, and the
// result's echo names none from an older server (cadenza-audio #1344)
export interface LmJob {
	id: string;
	lm_model?: string;
}

// what a saved LM job's key holds beside the job: once the job has finished
// -- its key kept for a result fetch that failed -- the time it finished and
// the form's content as it was then
export interface KeptLmJob extends LmJob {
	finished?: boolean;
	saved?: number;
	form?: string;
}

// a saved LM job, or a bare id as an older page saved it
function keptLmJobOf(value: unknown): KeptLmJob | null {
	if (typeof value === 'string') return value ? { id: value } : null;
	if (!value || typeof value !== 'object') return null;
	const job = value as Record<string, unknown>;
	if (typeof job.id !== 'string') return null;
	return {
		id: job.id,
		lm_model: typeof job.lm_model === 'string' ? job.lm_model : undefined,
		finished: job.finished === true,
		saved: typeof job.saved === 'number' ? job.saved : undefined,
		form: typeof job.form === 'string' ? job.form : undefined
	};
}

// an LM call started: its key saved, cleared and its lock let go by the
// caller
export function startLmRun(): Promise<Run<KeptLmJob>> {
	return startRun<KeptLmJob>('lm', runDeps());
}

// a job finished, its result still to be read: its key kept with the time
// and `form`, the form's content as it is now, for a load to hold a resume
// to -- unless it already finished, a resume's, whose time and form a
// resume keeps rather than re-stamps
export function markLmJobFinished(run: Run<KeptLmJob>, job: LmJob, form: string) {
	if (keptLmJobOf(run.read())?.finished) return;
	run.save({ ...job, finished: true, saved: Date.now(), form });
}

// Every saved LM job no live page runs, newest first, to `resume` -- which
// clears its key -- with `form()`, the form's content when the job is
// claimed. A running job -- or one an older page saved, with no finish said
// -- is resumed however long it has queued. A finished one is resumed only
// while the form is the one it finished over and within KEPT_LM_JOB_MS of
// its finish: past either, the form has moved on -- typed, rolled, loaded,
// reset, in this tab or another -- and its key is dropped (#1344).
export function claimLmRuns(
	form: () => string,
	resume: (run: Run<KeptLmJob>, job: LmJob, finished: boolean) => Promise<void>
) {
	return claimParsed('lm', OLD_LM_KEY, keptLmJobOf, async (run, job) => {
		if (job.finished && (job.form !== form() || !lmJobFresh(job.saved, Date.now()))) {
			run.clear();
			return;
		}
		await resume(run, { id: job.id, lm_model: job.lm_model }, !!job.finished);
	});
}

// a synth sent, or the pending requests written: a finished LM job's kept
// result -- this tab's; another tab's kept key it leaves, which a claim
// still holds to the form it finished over -- is not resumed over the form
// after the form has gone. A running job's key is left
export function clearFinishedLmJobs() {
	for (const run of ownRuns<unknown>('lm', runDeps()))
		if (keptLmJobOf(run.read())?.finished) run.clear();
}

// A card's understand while it runs (cadenza-audio #1344): its id kept in
// this tab's sessionStorage, which a reload keeps, and a Web Lock named for
// it held by the page that runs it until its card is done with it. A load
// stops those its tab's reload cut off -- all it lists, whatever a lock read
// racing the old page's teardown says -- and, on another load, each whose
// lock no page holds: a navigation's, whose card would never hear its
// result. It drops, unstopped, one another page holds: a duplicated tab
// copies the list, and the tab it came from runs that one and clears it.
// Without Web Locks (a page served over plain http to another machine) only
// a reload's are stopped; a navigation's are dropped, as a copy's would be.
const SCANS_KEY = 'ace-scans';
const SCAN_LOCK_PREFIX = 'ace-scan-';

function scans(): string[] {
	return readList(pageDeps.session, SCANS_KEY);
}

function keepScans(ids: string[]) {
	writeList(pageDeps.session, SCANS_KEY, ids);
}

// an understand sent: kept, and its lock held until `ended` settles
export function scanStarted(id: string, ended: Promise<unknown>) {
	keepScans([...scans(), id]);
	pageLocks
		?.request(SCAN_LOCK_PREFIX + id, () => ended.catch(() => {}))
		.catch(() => {
			// locks refused (an opaque origin): the reload rule alone holds
		});
}

export function scanEnded(id: string) {
	keepScans(scans().filter((s) => s !== id));
}

// whether this page load is a reload of its tab
function reloaded(): boolean {
	try {
		const nav = performance.getEntriesByType('navigation')[0] as
			| PerformanceNavigationTiming
			| undefined;
		return nav?.type === 'reload';
	} catch {
		return false;
	}
}

// the understands a load finds cut off, for it to stop: every one listed
// when it is a reload; else those no page holds the lock of. All found are
// taken off the list -- cut off, or another page's -- leaving any this page
// has started since.
export async function scansCutOff(): Promise<string[]> {
	const found = scans();
	if (found.length === 0) return [];
	let cut: string[];
	if (pageDeps.reloaded) {
		cut = found;
	} else {
		let held: Set<string> | null = null;
		try {
			const query = await pageLocks?.query();
			if (query) held = new Set((query.held ?? []).map((lock) => lock.name ?? ''));
		} catch {
			held = null;
		}
		cut = held ? found.filter((id) => !held!.has(SCAN_LOCK_PREFIX + id)) : [];
	}
	keepScans(scans().filter((id) => !found.includes(id)));
	return cut;
}
