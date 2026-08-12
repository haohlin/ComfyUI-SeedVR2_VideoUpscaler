# Security Fix Review: `47d9a930836ddf259972a8d0772e9829d720521a`

## Verdict

**NOT APPROVED**

Four Important issues remain. Findings 2, 5, 6, and 7 are not fully closed under their stated attacker models. No Critical issue found.

Review scope: exact diff `6f547f548f004310b33cbb6f27105262a5ae5a95..47d9a930836ddf259972a8d0772e9829d720521a`, original scan report, remediation report, focused tests, and current WebUI adapter contract. Review was read-only except this requested report. No GPU, model, network, encode, deploy, push, or stress operation ran.

## Important findings

### I1. CLI admission still permits unbounded compute and multi-GPU full-result RAM exhaustion

Locations:

- `src/utils/resource_limits.py:15,79-83`
- `inference_cli.py:1351-1364`
- `inference_cli.py:1449`
- `inference_cli.py:1606-1632`

`MAX_PIXEL_FRAMES` equals the product of the independent maximum target pixels and maximum frames. Its check therefore adds no combined work bound: every workload satisfying both individual maxima also satisfies the pixel-frame check. Single-GPU CLI has no job deadline, so admitted inputs can retain compute resources for an effectively unbounded practical duration.

Multi-GPU streaming also defeats the 25-frame allocation estimate. Each worker materializes every processed chunk in `results`, concatenates the whole assigned segment, publishes that full tensor through shared memory, and the parent copies and concatenates the full results again. Admission accounts only `min(frames, chunk_size)`, not these segment and aggregate tensors. A valid admitted long video can exhaust RAM despite passing the new 16 GiB estimate.

Required closure: define a materially smaller combined pixel-frame/compute budget or an explicit bounded runtime policy, and keep multi-GPU results streaming to output or otherwise account for every simultaneously materialized segment, shared-memory copy, parent copy, and concatenation.

### I2. Successful multi-GPU workers can report false failure after 30 seconds

Locations:

- `inference_cli.py:152-153`
- `inference_cli.py:1376-1380`
- `inference_cli.py:1428-1449`
- `inference_cli.py:1581-1602`

A worker sends a successful result and immediately waits on the all-worker/parent barrier with a 30-second timeout. If another legitimate worker takes more than 30 seconds longer, the successful worker catches `BrokenBarrierError` and enqueues a second, failure record. Parent can consume that failure while still waiting for the slower worker and abort a valid job. Mixed GPU speeds, scheduling delay, and result-copy time make this a normal compatibility case, not only an adversarial one.

The exception-path `return_queue.put` is itself unbounded. The global result deadline is also a fixed 30 minutes despite admitted workloads up to 216,000 frames, so supported multi-GPU jobs can be killed solely for taking longer.

Required closure: separate successful result publication from worker-error publication, acknowledge each handed-off shared-memory result without an all-worker skew deadline, bound queue puts, and make the overall deadline workload-aware/configurable while retaining liveness checks and termination cleanup.

### I3. Directory symlink components are followed, not rejected

Locations:

- `src/utils/secure_io.py:32-49`
- `src/utils/secure_io.py:52-75`
- callers in `src/utils/downloads.py:153-176` and `inference_cli.py:897-919,1047-1061`

`ensure_safe_directory` calls `Path.resolve()` before inspecting components. That follows every existing directory symlink, then checks only the resolved target. A prepositioned symlink such as `outputs -> attacker-selected-directory` is accepted; staging and atomic publication occur in the symlink target. Focused reproduction returned `True` for `Path(staging_path(link / "output.bin")).parent == target.resolve()`.

Atomic replacement protects only the final destination entry. It does not close the original finding for symlinked cache/model/media directory components, and path-based check/use races remain between inspection, staging, and publication.

Required closure: walk the requested path without resolving it, reject symlink components with descriptor-relative/no-follow operations, and perform staging/publication relative to a verified directory descriptor.

### I4. Model hash and cached identity can describe different files

Locations:

- `src/utils/downloads.py:98-148`
- `src/utils/downloads.py:59-95`

`validate_file` checks/hash-reads by pathname, closes that file, then performs a separate pathname `stat` and records that later identity in the validation cache. A writer able to replace the model-directory entry between hash completion and `stat` can make the trusted digest belong to file A while cached device/inode/timestamps belong to attacker file B. Subsequent `is_file_validated_cached` accepts B without hashing it. Initial `islink` checks do not close this replacement race.

Required closure: open once with no-follow semantics, hash and `fstat` the same descriptor, confirm pathname still names that identity before caching, and ensure the loader consumes the validated immutable identity or otherwise prevents post-validation replacement.

## Seven-finding closure

| Original finding | Result | Evidence |
| --- | --- | --- |
| 1. Partial decode/encode completion | Closed | Premature EOF and processed/written mismatches fail; FFmpeg nonzero exit fails; finalized video is decoded through expected frames plus one before publication/completion. |
| 2. Unbounded resource workload | Open | I1: combined work bound is ineffective and multi-GPU accumulates complete results despite chunk-based estimate. |
| 3. Mutable publishing action | Closed | Both workflow actions use full 40-character SHAs with version comments. |
| 4. JSONL contamination/forgery | Closed | Real CLI pre-routing reserves original stdout for validated events; human/debug/traceback output uses stderr; control characters are escaped. Human default remains stdout-compatible. |
| 5. Multi-GPU deadlock | Open | Missing-result polling and termination are bounded, but I2 adds false failure and an unbounded error-channel put; legitimate long jobs conflict with fixed deadlines. |
| 6. Symlink-following writes | Open | Final-entry symlinks are replaced safely, but I3 shows directory components are deliberately resolved and followed. |
| 7. Digest validation-cache bypass | Open | Expected digest and metadata are stored, but I4 allows hash/identity substitution between separate pathname operations. |

## Compatibility assessment

- Normal CLI human output remains default and stdout-based.
- JSONL event schema and completion ordering remain compatible with the intended machine consumer.
- Default `--chunk_size 25` matches current WebUI adapter profiles.
- CLI source/target limits match current WebUI defaults (`3840`, `3840x2160`, `216000`, `4320`), and current adapter does not require JSONL mode.
- ComfyUI admission occurs before model dictionary access and leaves node schema/output shape contract unchanged.
- I2 is a public multi-GPU compatibility regression. I1 remains a public CLI security/resource issue. Current single-MPS WebUI route does not exercise I2, but that does not close the fork's public multi-GPU contract.

## Verification

- `30/30` focused cases passed: `tests.test_security_remediations` plus `tests.test_cli_progress` under the existing SeedVR2 runtime Python.
- `git diff --check 6f547f5..47d9a93`: passed.
- `python -m compileall -q inference_cli.py src tests/test_security_remediations.py`: passed.
- Directory-symlink focused reproduction: bypass confirmed.
- Default system Python lacked `torch`; it was not used for security-suite conclusions.

No live GPU/multi-GPU inference, full encode, model download, network lookup, deploy, push, or stress validation was performed.
