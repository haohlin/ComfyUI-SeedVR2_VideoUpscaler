# Security Fix Follow-up

Review target: `47d9a930836ddf259972a8d0772e9829d720521a`

Outcome: four Important review findings remediated.

## Closures

1. Resource admission now uses an independent aggregate pixel-frame budget. Multi-GPU full-result/shared-memory/copy materialization is estimated and rejected before source NumPy copies or worker launch.
2. Multi-GPU workers publish one bounded success or failure record. Per-worker acknowledgement replaced all-worker barrier. Successful handoff cannot become a second failure. Overall liveness deadline scales with admitted megapixel-frames.
3. Secure writes walk requested directory components without `Path.resolve()`. POSIX uses descriptor-relative no-follow operations through atomic publication; Windows-compatible fallback rejects symlink/reparse components and uses private random staging.
4. Registered model loading hashes from one no-follow source descriptor into a private staged copy, then loads that exact verified copy. This removes pathname hash/stat/cache/load identity races and remains portable without `/dev/fd`.

## TDD evidence

Initial focused RED (`30` selected tests): 3 failures and 3 errors covering ineffective pixel-frame admission, multi-GPU materialization, fixed deadline/barrier false failure, directory-symlink bypass, and model hash/path swap.

Additional loader-consumption RED proved replacement after validation loaded `evil-model` before stable-copy routing.

Final focused GREEN:

`'/Users/haohanl/Library/Application Support/VideoUpscaleWebUI/runtime/ComfyUI/.venv/bin/python' -m unittest tests.test_security_remediations`

Result: `Ran 30 tests in 0.117s`, `OK`.

## Other verification

- Runtime Python `-m compileall -q inference_cli.py src tests/test_security_remediations.py`: pass.
- `git diff --check`: pass.
- `graphify update .`: pass; `1388 nodes, 3572 edges, 32 communities`.
- No GPU, model download, network, live encode, push, deploy, or stress test.

## Remaining uncertainty

- No live Windows or multi-GPU execution. Windows-compatible fallback behavior is covered through forced fallback tests, including stable-copy model loading.
- Full original test collection was not rerun because user capped selected tests below 50; focused security selection is exactly 30.
