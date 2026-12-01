<script lang="ts">
	import {
		Play,
		Square,
		Pencil,
		Ear,
		Download,
		Cpu,
		Trash2,
		ChevronDown,
		Heart,
		Type,
		TriangleAlert
	} from '@lucide/svelte';
	import { app, formBusy, setRequest, toast } from '../lib/state.svelte.js';
	import { deleteSong, scanStarted, scanEnded } from '../lib/db.js';
	import {
		understandSubmit,
		vaeEncode,
		pollJob,
		jobResultUnderstand,
		jobResultLatents,
		cancelJob
	} from '../lib/api.js';
	import { putSong, clearFinishedLmJobs } from '../lib/db.js';
	import type { AceRequest, AceTaskInfo, Song } from '../lib/types.js';
	import { displaySongName } from '../lib/songName.js';
	import {
		DRAG_UNSTARTED,
		regionAfterDrag,
		regionForNewSource,
		regionDrawn,
		composedOf,
		holdsSettings,
		withCurrentSettings,
		frameRuleOf,
		taskRow,
		type FrameRule,
		type DragEdge,
		type DragPhase,
		type DragState
	} from '../lib/fields.js';
	import Waveform from './Waveform.svelte';
	import Menu, { type MenuItem } from './Menu.svelte';
	import Dialog from './Dialog.svelte';

	let { song }: { song: Song } = $props();

	let playing = $state(false);
	let time = $state(0);
	let dur = $state(0);
	let rangeStart = $state(0);
	let rangeEnd = $state(0);

	let isRef = $derived(app.refSongId === song.id);
	let isSrc = $derived(app.srcSongId === song.id);
	// what the last /props that loaded said -- its task rows, its default
	// task and its frame rule -- kept through a failed poll, which sets
	// app.props to null, so the card's rules don't fall back to an older
	// server's for as long as the server doesn't answer (as RequestForm's
	// knownTasks; #1334)
	let knownTasks = $state<AceTaskInfo[] | undefined>(undefined);
	let knownDefaultTask = $state('');
	let knownRule = $state<FrameRule | undefined>(undefined);
	$effect(() => {
		if (!app.props) return;
		knownTasks = app.props.tasks;
		knownDefaultTask = app.props.default?.task_type || '';
		knownRule = frameRuleOf(app.props);
	});
	// the request's task's row: a blank task is /props' default request's,
	// then the engine's text2music, as the engine parses a blank one (#1334)
	let taskRowNow = $derived(
		taskRow(knownTasks, app.request.task_type || knownDefaultTask || 'text2music')
	);
	// a region is drawn and dragged only for a task that reads one, once
	// /props says which: a drag on another's would write bounds its run
	// ignores, then vanish (#1334)
	let regionAsked = $derived(isSrc && (taskRowNow?.reads_region ?? true));

	// "(variant task)" suffix rebuilt from the request, used for the card
	// title and download filenames. Song.name itself stays the base name.
	let displayName = $derived(displaySongName(song));

	function toggleRef() {
		if (isRef) {
			app.refSongId = null;
		} else {
			app.refSongId = song.id ?? null;
		}
	}

	function toggleSrc() {
		if (isSrc) {
			app.srcSongId = null;
			app.srcRangeStart = null;
			app.srcRangeEnd = null;
		} else {
			const region = regionForNewSource(app.srcSongId, {
				start: app.srcRangeStart,
				end: app.srcRangeEnd
			});
			app.srcRangeStart = region.start;
			app.srcRangeEnd = region.end;
			app.srcSongId = song.id ?? null;
		}
	}

	// waveform drag to global state, by regionAfterDrag: only the edge the
	// user moved, applied to the region the request asks, so the other bound
	// keeps what it asked and a handle moved to the waveform's edge is
	// written as moved (#1189); a drag that wrote a region and ends with it
	// empty clears it, and a click that wrote nothing keeps a region the
	// waveform cannot show (#1182). The drawn range is never written back
	// for having been drawn.
	// the drag in progress: its state from step to step, and whether one is
	// held, while which the request's region is not drawn back into the
	// waveform -- a region it cannot draw would reset the range mid-drag
	let drag: DragState = DRAG_UNSTARTED;
	let dragHeld = $state(false);
	// a drag held as the waveform stops taking one ends with no end step
	// (Waveform reports none while not selectable): let it go here, so the
	// card draws from the request again (#1334)
	$effect(() => {
		if (!regionAsked && dragHeld) {
			dragHeld = false;
			drag = DRAG_UNSTARTED;
		}
	});
	function onRange(edge: DragEdge, start: number, end: number, phase: DragPhase) {
		if (!isSrc) return;
		const next = regionAfterDrag(
			edge,
			start,
			end,
			{ start: app.srcRangeStart, end: app.srcRangeEnd },
			dur,
			phase,
			drag
		);
		drag = next.state;
		dragHeld = phase !== 'end';
		app.srcRangeStart = next.region.start;
		app.srcRangeEnd = next.region.end;
	}

	// global state to waveform visual (field input)
	$effect(() => {
		// not while a drag is held: the drag draws its own range, and this
		// redraws from the request as it ends (#1182)
		if (dragHeld) return;
		if (isSrc) {
			const rs = app.srcRangeStart;
			const re = app.srcRangeEnd;
			// the region as the request's run splices it: a -1 end is the
			// source's end, or for a start before the source its start
			// (#1189); a bound left blank is the engine's default, 0 and -1;
			// a repaint its region, a lego only when its bounds ask one, any
			// other task none (#1334)
			const length = dur > 0 ? dur : song.duration;
			const shown = regionDrawn(taskRowNow, knownRule, rs, re, length);
			[rangeStart, rangeEnd] = shown ?? [0, 0];
		} else {
			// a card no longer the source draws no region and loops in none,
			// whichever card the source moved to (#1182)
			rangeStart = 0;
			rangeEnd = 0;
		}
	});

	function toggle() {
		playing = !playing;
	}

	function load() {
		// an LM call or an understand would write over it as it ends (#1344)
		if (formBusy()) return;
		app.name = song.name;
		setRequest({ ...song.request });
		app.pendingRequests = [];
		app.pendingIndex = 0;
	}

	// a VAE encode this card runs, and its understand, each its own: one
	// never ends the other's (#1344)
	let scanning = $state(false);
	let understanding = $state(false);
	// this card's understand job on the server, while it runs
	let understandJob: string | null = null;

	// analyze audio: send to /understand, fill form with detected metadata.
	// Not saved for a reload to resume: its result goes to this card, which a
	// reload can't route it back to, and saved under the LM job's key it was
	// resumed as one and lost (#1344).
	// Uploads the cached latents when present so the server skips the VAE
	// encode. Understand is the canonical "complete this raw audio" op:
	// the source card is enriched in place with both outputs the server
	// produced for it, the latents that fed the FSQ tokenizer and the
	// detected metadata (caption, lyrics, codes, bpm, ...). Cover and synth
	// keep their "always create a new card" contract; only understand
	// touches an existing card and only the very one it analyzed.
	async function scan() {
		// an LM call and another card's understand write the form and the
		// pending requests as they end, as this does, and a synth clears the
		// pending requests: one waits for the other (#1344)
		if (understanding || app.scans > 0 || app.lmBusy || app.synthBusy) return;
		understanding = true;
		app.scans++;
		// settled as this understand's card is done with it: the lock on it
		// held till then (#1344)
		let endScan: () => void = () => {};
		const scanDone = new Promise<void>((resolve) => (endScan = resolve));
		const cancels = app.lmCancels;
		// the LM model this understand is sent with: the form may move on
		// while it runs, and an older server's echo names none (#1182, #1344)
		const asked = { caption: '', lm_model: app.request.lm_model } as AceRequest;
		try {
			const jobId = await understandSubmit(
				song.latents ? null : song.audio,
				song.latents ?? null,
				app.request.lm_model as string,
				app.request.synth_model as string
			);
			understandJob = jobId;
			app.understandJobs = [...app.understandJobs, jobId];
			// a Cancel pressed while it uploaded: stopped now, its id known
			if (app.lmCancels !== cancels) await cancelJob(jobId).catch(() => {});
			// kept, its lock held until this card is done with it, so a load
			// that finds it cut off stops it (#1344)
			scanStarted(jobId, scanDone);
			await pollJob(jobId);
			const { requests, latents } = await jobResultUnderstand(jobId);
			// the card deleted meanwhile: neither brought back nor read into the
			// form (#1344)
			if (!app.songs.some((s) => s.id === song.id)) return;
			if (song.id != null) {
				const useNewRequest = requests.length > 0 && !song.request.caption;
				// the understood content, with the card's own settings, not the
				// ones the server echoed -- unless the card holds none, an
				// import's caption alone, which then takes the echo's (#1182)
				const cardHasSettings = holdsSettings(song.request);
				const newRequest = !useNewRequest
					? song.request
					: cardHasSettings
						? withCurrentSettings(requests[0], song.request)
						: requests[0];
				const dirty = (latents && latents !== song.latents) || newRequest !== song.request;
				if (dirty) {
					if (latents) song.latents = latents;
					if (useNewRequest) {
						song.request = newRequest;
						song.caption = newRequest.caption ?? song.caption;
						song.seed = newRequest.seed ?? song.seed;
						song.duration = newRequest.duration ?? song.duration;
					}
					await putSong($state.snapshot(song));
				}
			}
			// deleted during that write: not read into the form
			if (!app.songs.some((s) => s.id === song.id)) return;
			app.name = song.name;
			// the understood content in the form, its settings the form's, and
			// the pending requests that content alone (#1182)
			if (requests.length > 0) {
				setRequest(withCurrentSettings(requests[0], app.request));
			}
			app.pendingRequests = requests.map((r) => composedOf(r, asked));
			app.pendingIndex = 0;
			// the pending requests written: a kept LM result is not resumed over
			// them by a reload (#1344)
			clearFinishedLmJobs();
		} catch (e: unknown) {
			toast(e instanceof Error ? e.message : String(e));
		} finally {
			understanding = false;
			app.scans--;
			const done = understandJob;
			app.understandJobs = app.understandJobs.filter((id) => id !== done);
			if (done) scanEnded(done);
			endScan();
			understandJob = null;
		}
	}

	function downloadAudio() {
		const url = URL.createObjectURL(song.audio);
		const a = document.createElement('a');
		a.href = url;
		const safe = displayName.replace(/[\\/:*?"<>|\x00-\x1f]/g, '') || 'song';
		const ext = song.format.startsWith('wav') ? '.wav' : '.mp3';
		a.download = `${safe}${ext}`;
		a.click();
		URL.revokeObjectURL(url);
	}

	// Download the cached latents blob as a .vae file. Symmetric to
	// downloadAudio: the .vae plays back via Open (POST /vae decode path)
	// or feeds a future synth/understand call as src_latents, skipping the
	// VAE encode on reuse.
	function downloadLatents() {
		if (!song.latents) return;
		const url = URL.createObjectURL(song.latents);
		const a = document.createElement('a');
		a.href = url;
		const safe = displayName.replace(/[\\/:*?"<>|\x00-\x1f]/g, '') || 'song';
		a.download = `${safe}.vae`;
		a.click();
		URL.revokeObjectURL(url);
	}

	// VAE-only scan: POST /vae with the source audio (encode path), attach
	// the fresh latents to the card non-destructively. Skips the LM
	// roundtrip. Ideal for priming a cover/repaint target without paying
	// the LM cost just to get the [VAE] badge lit.
	async function encodeOnly() {
		if (song.latents || song.id == null) return;
		scanning = true;
		try {
			const jobId = await vaeEncode(song.audio, app.request);
			await pollJob(jobId);
			const latents = await jobResultLatents(jobId);
			// the card deleted meanwhile: not written back (#1344)
			if (!app.songs.some((s) => s.id === song.id)) return;
			song.latents = latents;
			await putSong($state.snapshot(song));
		} catch (e: unknown) {
			toast(e instanceof Error ? e.message : String(e));
		} finally {
			scanning = false;
		}
	}

	let confirmDeleteOpen = $state(false);
	let confirmDeleteNonFavOpen = $state(false);
	let renameOpen = $state(false);
	let renameValue = $state('');

	async function toggleFavorite() {
		if (song.id == null) return;
		song.favorite = !song.favorite;
		await putSong($state.snapshot(song));
	}

	function openRename() {
		renameValue = song.name;
		renameOpen = true;
	}

	// Persists the new base name. The "(variant task)" suffix shown in the
	// header keeps deriving from request via displaySongName, so renaming
	// only touches the stored stem.
	async function doRename() {
		if (song.id == null) return;
		const v = renameValue.trim();
		if (!v || v === song.name) return;
		song.name = v;
		await putSong($state.snapshot(song));
	}

	async function doRemove() {
		if (song.id == null) return;
		if (app.refSongId === song.id) app.refSongId = null;
		if (app.srcSongId === song.id) app.srcSongId = null;
		// out of the list first, so a job of this card that ends during the
		// delete finds it gone and writes nothing back (#1344)
		const idx = app.songs.findIndex((s) => s.id === song.id);
		if (idx >= 0) app.songs.splice(idx, 1);
		try {
			await deleteSong(song.id);
		} catch (e: unknown) {
			// still stored: back in the list, as it will be on a reload
			if (idx >= 0) app.songs.splice(idx, 0, song);
			toast(e instanceof Error ? e.message : String(e));
		}
	}

	// Deletes every non-favorite track in the list, regardless of which
	// card the menu was opened from. The current card is included in the
	// purge if it is not flagged favorite.
	async function doRemoveNonFavorites() {
		const victims = app.songs.filter((s) => !s.favorite);
		// out of the list first, as doRemove (#1344)
		app.songs = app.songs.filter((s) => s.favorite);
		for (const s of victims) {
			if (s.id == null) continue;
			if (app.refSongId === s.id) app.refSongId = null;
			if (app.srcSongId === s.id) app.srcSongId = null;
			try {
				await deleteSong(s.id);
			} catch (e: unknown) {
				// still stored: back in the list, and the rest go on
				app.songs = [...app.songs, s];
				toast(e instanceof Error ? e.message : String(e));
			}
		}
	}

	// MM:SS:XX (hundredths) for current position
	function fmtPos(s: number): string {
		const m = Math.floor(s / 60);
		const sec = Math.floor(s % 60);
		const cs = Math.floor((s * 100) % 100);
		return (
			String(m).padStart(2, '0') +
			':' +
			String(sec).padStart(2, '0') +
			':' +
			String(cs).padStart(2, '0')
		);
	}

	// MM:SS for total duration
	function fmtDur(s: number): string {
		const m = Math.floor(s / 60);
		const sec = Math.floor(s % 60);
		return String(m).padStart(2, '0') + ':' + String(sec).padStart(2, '0');
	}

	// Single action menu: one entry per user intent. Order mirrors a natural
	// flow (tweak prompt -> rename -> grab audio -> work with latents -> inspect -> destroy).
	// Destructive entries open a confirm dialog.
	const actionItems: MenuItem[] = $derived([
		{ icon: Pencil, label: 'Edit prompt', onSelect: load, disabled: formBusy() },
		{ icon: Type, label: 'Rename song', onSelect: openRename },
		{ icon: Download, label: 'Download audio', onSelect: downloadAudio },
		{ icon: Cpu, label: 'Compute VAE latents', onSelect: encodeOnly, disabled: !!song.latents },
		{
			icon: Download,
			label: 'Download VAE latents',
			onSelect: downloadLatents,
			disabled: !song.latents
		},
		{
			icon: Ear,
			label: 'LM understand',
			onSelect: scan,
			disabled: app.scans > 0 || app.lmBusy || app.synthBusy
		},
		{ icon: Trash2, label: 'Delete this track', onSelect: () => (confirmDeleteOpen = true) },
		{
			icon: TriangleAlert,
			label: 'Delete non-favorites',
			onSelect: () => (confirmDeleteNonFavOpen = true)
		}
	]);
</script>

<div class="card">
	<div class="card-header">
		<button class="icon-btn" onclick={toggle} title={playing ? 'Stop' : 'Play'}>
			{#if playing}
				<Square size={14} />
			{:else}
				<Play size={14} />
			{/if}
		</button>
		<span class="card-name">{displayName}</span>
		<Menu items={actionItems}>
			{#snippet trigger()}<ChevronDown size={14} /> Menu{/snippet}
		</Menu>
		<button
			class="icon-btn"
			onclick={toggleFavorite}
			title={song.favorite ? 'Unfavorite' : 'Favorite'}
		>
			<Heart size={14} fill={song.favorite ? 'currentColor' : 'none'} />
		</button>
	</div>
	<Waveform
		{song}
		bind:playing
		bind:time
		bind:dur
		selectable={regionAsked}
		bind:rangeStart
		bind:rangeEnd
		onrange={onRange}
	/>
	<div class="card-footer">
		<span class="format-badge">{song.format.toUpperCase()}</span>
		{#if song.latents}
			<span class="format-badge">VAE</span>
		{/if}
		<span class="timecode">{fmtPos(time)} / {fmtDur(dur)}</span>
		<div class="card-actions">
			<label class="icon-btn"
				><input
					type="checkbox"
					class="ref-check"
					checked={isSrc}
					onchange={toggleSrc}
					title="Source audio"
				/> Src audio</label
			>
			<label class="icon-btn"
				><input
					type="checkbox"
					class="ref-check"
					checked={isRef}
					onchange={toggleRef}
					title="Timbre reference"
				/> Timbre ref</label
			>
		</div>
	</div>
</div>

<Dialog bind:open={confirmDeleteOpen} title="Delete this track?" onConfirm={doRemove} />

<Dialog
	bind:open={confirmDeleteNonFavOpen}
	title="Delete non-favorites?"
	onConfirm={doRemoveNonFavorites}
/>

<Dialog bind:open={renameOpen} title="Rename song" onConfirm={doRename}>
	{#snippet body()}
		<input type="text" class="rename-input" bind:value={renameValue} />
	{/snippet}
</Dialog>

<style>
	.card {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		padding: 0.5rem;
		border: none;
		border-radius: 4px;
		background: var(--bg-card);
	}
	.card-header {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.card-footer {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.card-name {
		font-size: 0.8rem;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
		flex: 1;
	}
	.format-badge {
		font-size: 0.6rem;
		font-family: monospace;
		padding: 0.05rem 0.3rem;
		border-radius: 2px;
		background: var(--fg);
		color: var(--bg);
		flex-shrink: 0;
	}
	.timecode {
		font-size: 0.7rem;
		font-family: monospace;
		color: var(--fg);
		white-space: nowrap;
		flex: 1;
	}
	.card-actions {
		display: flex;
		align-items: center;
		gap: 0.2rem;
		flex-shrink: 0;
		font-size: 0.8rem;
	}
	.icon-btn {
		background: none;
		border: none;
		cursor: pointer;
		padding: 0.15rem;
		color: var(--fg);
		display: flex;
		align-items: center;
		gap: 0.2rem;
		font-size: 0.8rem;
	}
	.icon-btn:hover {
		color: var(--focus);
	}
	.ref-check {
		cursor: pointer;
		accent-color: var(--focus);
	}
	.rename-input {
		width: 100%;
		background: var(--bg-input);
		border: none;
		border-radius: 3px;
		padding: 0.25rem 0.4rem;
		color: var(--fg);
		font-size: 0.8rem;
	}
	.rename-input:focus {
		outline: 1px solid var(--focus);
	}
</style>
