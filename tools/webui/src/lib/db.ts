import type { Song, AceRequest } from './types.js';
import { lmJobFresh } from './fields.js';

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

// pending jobs: saved before polling starts, cleared on completion.
// stores the job ID and track metadata for proper SongCard creation.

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

// false when storage is full or blocked: the job runs on, unsaved, and a
// reload has no key to resume (cadenza-audio #1162)
export function saveJob(key: string, job: PendingJob | string): boolean {
	const val = typeof job === 'string' ? job : JSON.stringify(job);
	try {
		localStorage.setItem('ace-job-' + key, val);
		return true;
	} catch (e) {
		console.warn('ace: could not save the job', e);
		return false;
	}
}

export function loadJob(key: string): PendingJob | null {
	const raw = localStorage.getItem('ace-job-' + key);
	if (!raw) return null;
	try {
		return JSON.parse(raw);
	} catch {
		return null;
	}
}

export function loadJobId(key: string): string | null {
	const raw = localStorage.getItem('ace-job-' + key);
	if (!raw) return null;
	// a saved job's id, or a bare id as an older page saved it -- one that
	// reads as JSON (all digits, say) is still that id (#1344)
	try {
		const parsed = JSON.parse(raw);
		if (parsed && typeof parsed === 'object' && typeof parsed.id === 'string') return parsed.id;
	} catch {
		// a bare id
	}
	return raw;
}

export function clearJob(key: string) {
	localStorage.removeItem('ace-job-' + key);
}

// an LM job as it is saved: its id and the LM model it was sent with, for a
// resume after a reload to record -- the form may have moved on, and the
// result's echo may name none (cadenza-audio #1344)
export interface LmJob {
	id: string;
	lm_model?: string;
}

// what a saved LM job's key holds beside the job: once the job has finished
// -- its key kept for a result fetch that failed -- the time it finished and
// the form's content as it was then. A call marks or clears the key only
// while it holds the call's own job, so another tab's call -- the key is
// one for every tab -- never marks or clears this one's.
interface KeptLmJob extends LmJob {
	finished?: boolean;
	saved?: number;
	form?: string;
}

function keptLmJob(): KeptLmJob | null {
	const raw = localStorage.getItem('ace-job-lm');
	if (!raw) return null;
	let parsed: unknown = null;
	try {
		parsed = JSON.parse(raw);
	} catch {
		// a bare id, as an older page saved it
	}
	if (!parsed || typeof parsed !== 'object') return { id: raw };
	const job = parsed as Record<string, unknown>;
	if (typeof job.id !== 'string') return null;
	return {
		id: job.id,
		lm_model: typeof job.lm_model === 'string' ? job.lm_model : undefined,
		finished: job.finished === true,
		saved: typeof job.saved === 'number' ? job.saved : undefined,
		form: typeof job.form === 'string' ? job.form : undefined
	};
}

// a write the page goes on past should storage be full or blocked, as the
// form's own save does: a key not kept is a resume not offered, never a
// result not fetched (#1344)
function keep(job: KeptLmJob) {
	try {
		localStorage.setItem('ace-job-lm', JSON.stringify(job));
	} catch {
		// full or blocked
	}
}

// a job sent: its key, running
export function saveLmJob(job: LmJob) {
	keep(job);
}

// a job finished, its result still to be read: its key kept with the time
// and `form`, the form's content as it is now, for loadLmJob to hold a
// resume to
// -- unless the key holds another job, or this one already finished, whose
// time and form a resume keeps rather than re-stamps
export function markLmJobFinished(job: LmJob, form: string) {
	const kept = keptLmJob();
	if (kept?.id !== job.id || kept.finished) return;
	keep({ ...job, finished: true, saved: Date.now(), form });
}

// the key cleared, while it holds job `id`: a call's own end clears its own
export function clearLmJob(id: string) {
	if (keptLmJob()?.id === id) clearJob('lm');
}

// the saved LM job to resume into `form`, the form's content now, or none.
// A running job -- or one an older page saved, with no finish said -- is
// resumed however long it has queued. A finished one is resumed only while
// the form is the one it finished over and within KEPT_LM_JOB_MS of its
// finish: past either, the form has moved on -- typed, rolled, loaded,
// reset, in this tab or another -- and its key is dropped (#1344).
export function loadLmJob(form: string): LmJob | null {
	const job = keptLmJob();
	if (!job) {
		clearJob('lm');
		return null;
	}
	if (job.finished && (job.form !== form || !lmJobFresh(job.saved, Date.now()))) {
		clearJob('lm');
		return null;
	}
	return { id: job.id, lm_model: job.lm_model };
}

// a synth sent: a finished job's kept result is not resumed over the form
// after the form has gone; a running job's key, another tab's, is left
export function clearFinishedLmJob() {
	if (keptLmJob()?.finished) clearJob('lm');
}
