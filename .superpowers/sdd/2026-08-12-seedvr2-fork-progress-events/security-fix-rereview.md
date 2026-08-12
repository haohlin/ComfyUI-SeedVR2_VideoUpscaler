# Security Fix Re-review: `c55af900696fe834c5d9a4fd8ac312f400218f09`

## Verdict

**NOT APPROVED**

One Important issue remains. I1, I2, and I4 from the first review are closed. I3 is not safely closed because its fail-closed validation feeds an unsafe destructive cleanup path.

Scope: exact diff `47d9a930836ddf259972a8d0772e9829d720521a..c55af900696fe834c5d9a4fd8ac312f400218f09`, prior review, follow-up report, focused security tests, and adjacent CLI/ComfyUI/WebUI compatibility. No GPU, model download, network, encode, push, deploy, or stress operation ran.

## Important finding

### R1. Rejected registered-directory symlink can delete its target model

Locations:

- `src/utils/constants.py:57-86,89-107,110-132`
- `src/utils/downloads.py:247-280,285-296`
- `src/utils/secure_io.py:159-178`

ComfyUI explicitly supports model paths registered from `extra_model_paths.yaml`. Discovery uses `os.path.exists`, `os.listdir`, and joined pathnames, so a registered directory symlink/reparse path is followed and a model behind it is returned by `find_model_file`.

New `open_regular_file_nofollow` correctly rejects that model because `_open_safe_directory` rejects every directory symlink/reparse component. `validate_file` therefore returns `False`. `download_weight` interprets all validation failures as corruption and immediately calls raw `os.remove(filepath)`. Pathname deletion follows the directory symlink and deletes the regular target model, not the link component.

This is both a compatibility regression for legitimate linked ComfyUI model stores and an availability/integrity issue under the stated local attacker who can influence registered/shared model paths. Same raw cleanup pattern remains after failed download validation at `src/utils/downloads.py:328-331`.

Required closure:

- Never delete a path that failed secure no-follow/component validation.
- Distinguish unsafe-path rejection from corrupt regular-file content.
- Delete only a verified final directory entry through descriptor-relative no-follow operations; on Windows fallback, require unchanged parent/file identity before deletion.
- Preserve normal linked external model-store behavior by either safely validating/reading through an explicitly trusted configured root or rejecting it without modifying target content.

## Prior Important closure table

| Prior issue | Result | Evidence |
| --- | --- | --- |
| I1. Ineffective pixel-frame and multi-GPU materialization bounds | Closed | Independent `MAX_PIXEL_FRAMES` is materially below independent maxima. Multi-GPU peak estimate covers aggregate float output copies plus source copies and runs before NumPy conversion or worker launch. Current WebUI 300-frame 1080p single-MPS path remains admitted. |
| I2. Multi-GPU false failure and fixed deadline | Closed | Per-worker acknowledgement replaces all-worker barrier. Success cannot emit later failure. Queue operations are bounded. Result deadline scales with admitted megapixel-frames; worker liveness and termination cleanup remain bounded. |
| I3. Directory symlink/reparse handling | Open | Component walker and POSIX descriptor-relative publication are sound, and fallback detects symlink/reparse components. R1 makes rejection destructive for registered model paths. |
| I4. Model hash/identity race | Closed | Registered model bytes are opened no-follow, copied and hashed from same descriptor into private mode-600 staging, loaded from that exact staged copy, then cleaned in `finally`. Path replacement after hashing cannot change consumed bytes. |

## Compatibility and regression assessment

- CLI human/JSONL contracts unchanged by follow-up.
- ComfyUI tensor admission and node schema remain unchanged.
- WebUI profile values (`chunk_size=25`, normal 1080p/300-frame class workloads) remain admitted; WebUI single-MPS route does not use multi-GPU handoff.
- Registered model loading now requires a full private same-directory copy. This is security-preserving but adds temporary disk and load-time cost; cleanup is deterministic in reviewed paths.
- R1 breaks legitimate ComfyUI external model directories when configured through symlink/reparse components and can delete target content, so compatibility cannot be approved.

## Verification

- `30/30` focused tests passed: `tests.test_security_remediations` under existing SeedVR2 runtime Python.
- `git diff --check 47d9a93..c55af90`: passed.
- Runtime Python `-m compileall -q inference_cli.py src tests/test_security_remediations.py`: passed.
- Static source/control/sink trace established R1; no extra test was run beyond user cap of 30.

Remaining runtime uncertainty: no live Windows or multi-GPU execution. Windows fallback reparse detection was assessed statically.
