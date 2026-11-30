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

interface PendingJob {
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
}

export function saveJob(key: string, job: PendingJob | string) {
	const val = typeof job === 'string' ? job : JSON.stringify(job);
	localStorage.setItem('ace-job-' + key, val);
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
	// the job finished, and its key is kept for a fetch that failed: aged
	// from then; a job not yet finished is resumed however long it queues
	finished?: boolean;
}

// saved with the time it was, so a key kept past KEPT_LM_JOB_MS is dropped
export function saveLmJob(job: LmJob) {
	localStorage.setItem('ace-job-lm', JSON.stringify({ ...job, saved: Date.now() }));
}

// the saved LM job, or none: a finished one kept past KEPT_LM_JOB_MS, or
// one an older page saved with no time -- a bare id among them -- is
// dropped, not resumed into a form that has moved on; one not yet
// finished is resumed, however long it has queued (cadenza-audio #1344)
export function loadLmJob(): LmJob | null {
	const raw = localStorage.getItem('ace-job-lm');
	if (!raw) return null;
	let parsed: unknown = null;
	try {
		parsed = JSON.parse(raw);
	} catch {
		// a bare id, saved with no time
	}
	const job = parsed as {
		id?: unknown;
		lm_model?: unknown;
		saved?: unknown;
		finished?: unknown;
	} | null;
	const saved =
		job && typeof job === 'object' && typeof job.saved === 'number' ? job.saved : undefined;
	if (
		!job ||
		typeof job !== 'object' ||
		typeof job.id !== 'string' ||
		saved === undefined ||
		(job.finished === true && !lmJobFresh(saved, Date.now()))
	) {
		clearJob('lm');
		return null;
	}
	return { id: job.id, lm_model: typeof job.lm_model === 'string' ? job.lm_model : undefined };
}
