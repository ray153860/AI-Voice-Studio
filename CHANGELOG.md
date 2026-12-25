# Changelog

## Unreleased

- Run a real GPT-SoVITS v2 CPU integration test with public-domain speech, Chrome decoding and independent ASR diagnostics.
- Choose prompt and output languages independently, adjust speed, keep seeds on retry and download speech directly. Reject malformed, non-finite and silent WAV output.

- Verify real HTDemucs with licensed speech on CPU. Decode and validate both stems before publishing and clean intermediate files.
- Preview and remix completed separation jobs directly, including retries after a restart.

- Locate new interior silence against the source vocal, report duration changes and preview aligned A/B clips.

- Resample vocals to the backing rate and combine mono and stereo tracks without collapsing stereo.

- Mix uploaded files and project assets independently on either track. Recheck project ownership on retry.
- Preserve library files when audio validation fails. Remove only uploads created by the failed request.

## 0.1.0 - 2026-11-20

- Initial local workflow UI, WAV validation and normalization workflow, persistent job tracking, retry/cancellation, model registry and engine adapter contracts.
- Added persisted GPT-SoVITS, RVC, Demucs and DiffSinger request metadata, inference task retry, and task controls in the unified UI.
- Added persisted AI cover workflow parameters and end-to-end preset retry.
- Added real audio-mix retry and simulated-contract RVC training retry, completing retry coverage for current workflow job types.
- Added cooperative cancellation checks around real audio mixing, including output cleanup when cancellation arrives after processing.
- Added chunked, size-limited base audio uploads with HTTP 413 responses and partial-file cleanup.
- Applied the same bounded streaming upload path to GPT-SoVITS reference audio.
- Extended bounded streaming uploads to RVC, Demucs, cover, mixing, quality analysis/comparison, training datasets, MIDI, DiffSinger DS and model registration, with multi-file cleanup.
- Added a 4 GiB aggregate cap for imported training datasets, independent of the per-audio-file cap.
- Removed temporary MIDI and quality-analysis inputs after successful processing while preserving workflow inputs required for retry.
- Added normalized persisted task progress and stage-level progress for the four-step AI cover preset.
- Added validated project association for base audio jobs and a project selector in the unified UI.
- Added validated project association for GPT-SoVITS jobs, including retry preservation and a UI selector.
- Added validated project association for Applio RVC conversion jobs, including retry preservation and a UI selector.
- Added validated project association for the AI cover preset, including retry preservation and a UI selector.
- Added validated project association for Demucs separation jobs, including retry preservation and a UI selector.
- Added validated project association for DiffSinger synthesis jobs, including retry preservation and a UI selector.
- Added validated project association for RVC training jobs, including retry preservation and a UI selector.
- Added validated project association for audio mixing jobs, completing project selection across all current job workflows.
- Added project-scoped job filtering to the API and unified UI.
- Replaced manual RVC model, index, and training dataset IDs with registry-backed selectors in the unified UI.
- Added project-scoped output listing with deduplication, existing-file and safe-path checks, playback, and download controls.
- Added a project-scoped audio asset library with validated imports, rights notes, hashes, metadata, playback, and safe downloads.
- Allowed the base audio workflow and its retries to reuse a registered asset from the selected project instead of uploading it again.
- Allowed Applio RVC conversion and retries to use a registered audio asset from the selected project while preserving the existing upload path.
- Allowed Demucs vocal separation and retries to reuse a registered song asset from the selected project.
- Allowed the full AI cover preset and retries to reuse a registered song asset from the selected project.
- Allowed GPT-SoVITS generation and retries to reuse a registered reference-audio asset from the selected project.
- Added a MIDI-and-lyrics to DiffSinger DS draft export that preserves note pitch, duration, internal rests, and slur flags while explicitly reporting missing model-specific phoneme fields.
- Added per-segment DiffSinger DS validation in the UI/API and rejected structurally invalid DS files before inference submission without claiming model compatibility.
- Added GPT-SoVITS API, Applio RVC, Demucs separation, and DiffSinger DS acoustic-inference adapter contracts; all AI adapters remain explicitly unverified against real models.
- Added real WAV mixing, MIDI inspection, objective audio quality analysis, and Linux/Windows CI.
- Added an Applio preprocess/extract/train/index adapter contract without claiming real training execution.
- Added validated multi-file training dataset registration, RVC training jobs, and automatic unverified artifact registration.
- Added lightweight monophonic pitch-range screening for objective singing and conversion checks.
- Added the preset cover workflow: separation, RVC conversion, objective before/after comparison, and accompaniment mix.
- Added optional overlap-add chunked conversion for long vocals with exact length and boundary-step checks.
- Replaced the deprecated Starlette TestClient fallback with direct HTTPX ASGI transport and made CI fail on warnings.
- Added a Windows PyInstaller one-folder build, packaged API smoke test, and unsigned artifact upload workflow.
- Added resolved direct-dependency license reports to CI and Windows artifacts, with explicit separation from model and dataset rights.
- Added blocking Bandit and pip-audit checks with retained JSON security reports.
- Added deterministic monophonic MIDI/lyric syllable alignment with explicit slur markers and truthful pre-synthesis status.
