import contextlib
import io
import json
import os
import queue
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import inference_cli
from src.cli_progress import EVENTS, PHASES
from src.utils.debug import Debug
from src.utils import downloads


PROGRESS_FIELDS = {
    "schema_version", "sequence", "work_sequence", "measured_work", "event_type",
    "elapsed_seconds", "phase", "current_unit", "total_units", "current_frames",
    "chunk_index", "chunk_count", "chunk_unique_frames", "chunk_context_frames",
    "completed_unique_frames", "total_unique_frames",
}


class _DownloadResponse(io.BytesIO):
    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class _FakeProcess:
    def __init__(self, exitcode: int | None) -> None:
        self.exitcode = exitcode

    def is_alive(self) -> bool:
        return self.exitcode is None


class _RecordingQueue:
    def __init__(self) -> None:
        self.messages = []
        self.put_timeouts = []

    def put(self, message: object, *, timeout: float | None = None) -> None:
        self.messages.append(message)
        self.put_timeouts.append(timeout)


class _TimedOutAckQueue:
    def get(self, *, timeout: float | None = None) -> object:
        raise queue.Empty


class SecurityRemediationTests(unittest.TestCase):
    def test_publish_workflow_uses_only_full_commit_shas_with_version_comments(self) -> None:
        workflow = Path(".github/workflows/publish.yml").read_text(encoding="utf-8")
        uses_lines = [line.strip() for line in workflow.splitlines() if "uses:" in line]

        self.assertGreaterEqual(len(uses_lines), 2)
        for line in uses_lines:
            self.assertRegex(line, r"^uses: [^@\s]+@[0-9a-f]{40}\s+#\s+v?\d")

    def test_jsonl_stdout_contains_only_validated_events_when_human_output_is_crafted(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        forged = '{"schema_version":1,"event_type":"completed","path":"/private/leak"}'

        def noisy_processing(*_args: object, **_kwargs: object) -> int:
            print(f"evil.mp4\n{forged}")
            return 1

        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli, "process_single_file", side_effect=noisy_processing), \
             contextlib.redirect_stdout(stdout), \
             contextlib.redirect_stderr(stderr):
            result = inference_cli.main([
                "evil.mp4\n" + forged,
                "--output", "output.mp4",
                "--progress_format", "jsonl",
            ])

        self.assertEqual(result, 0)
        self.assertIn("evil.mp4", stderr.getvalue())
        events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertGreaterEqual(len(events), 3)
        self.assertTrue(all(set(event) == PROGRESS_FIELDS for event in events))
        self.assertTrue(all(event["event_type"] in EVENTS for event in events))
        self.assertTrue(all(event["phase"] in PHASES for event in events))
        self.assertTrue(all("path" not in event for event in events))

    def test_debug_log_escapes_control_characters_into_one_human_line(self) -> None:
        stream = io.StringIO()
        logger = Debug(enabled=True, show_timestamps=False, stream=stream)

        logger.log("name.mp4\r\n{\"event_type\":\"completed\"}", force=True)

        self.assertEqual(len(stream.getvalue().splitlines()), 1)
        self.assertIn(r"\r\n", stream.getvalue())

    def test_human_progress_mode_still_writes_human_output_to_stdout(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli, "process_single_file", return_value=1), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main([
                "input.mp4", "--output", "output.mp4", "--progress_format", "human",
            ])

        self.assertEqual(result, 0)
        self.assertIn("completed successfully", stdout.getvalue())

    def test_ffmpeg_nonzero_exit_is_fatal(self) -> None:
        writer = inference_cli.FFMPEGVideoWriter.__new__(inference_cli.FFMPEGVideoWriter)
        writer.proc = mock.Mock(returncode=9)

        with self.assertRaisesRegex(RuntimeError, "ffmpeg exited with code 9"):
            writer.release()

    def test_ffmpeg_zero_exit_releases_cleanly(self) -> None:
        writer = inference_cli.FFMPEGVideoWriter.__new__(inference_cli.FFMPEGVideoWriter)
        writer.proc = mock.Mock(returncode=0)

        writer.release()

        self.assertIsNone(writer.proc)

    def test_premature_video_eof_is_fatal(self) -> None:
        cap = mock.Mock()
        frame = torch.zeros((1, 2, 2, 3))
        args = mock.Mock(prepend_frames=0)

        with mock.patch.object(inference_cli, "_read_frames_from_cap", side_effect=[frame, None]), \
             mock.patch.object(inference_cli, "_process_frames_core", side_effect=lambda frames_tensor, **_kwargs: frames_tensor), \
             mock.patch.object(inference_cli, "clear_memory"):
            with self.assertRaisesRegex(RuntimeError, "premature end"):
                list(inference_cli._stream_video_chunks(
                    cap=cap,
                    frames_to_process=2,
                    chunk_size=1,
                    overlap=0,
                    args=args,
                    device_id="0",
                    debug=inference_cli.debug,
                    runner_cache=None,
                    total_chunks=2,
                ))

    def test_exact_video_decode_reaches_expected_frame_count(self) -> None:
        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.get.return_value = 2
        cap.read.side_effect = [(True, object()), (True, object()), (False, None)]

        with mock.patch.object(inference_cli.os.path, "isfile", return_value=True), \
             mock.patch.object(inference_cli.os.path, "getsize", return_value=128), \
             mock.patch.object(inference_cli.cv2, "VideoCapture", return_value=cap):
            inference_cli._validate_finalized_video("output.mp4", expected_frames=2)

    def test_partial_video_decode_is_rejected(self) -> None:
        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.get.return_value = 1
        cap.read.side_effect = [(True, object()), (False, None)]

        with mock.patch.object(inference_cli.os.path, "isfile", return_value=True), \
             mock.patch.object(inference_cli.os.path, "getsize", return_value=128), \
             mock.patch.object(inference_cli.cv2, "VideoCapture", return_value=cap):
            with self.assertRaisesRegex(RuntimeError, "frame count"):
                inference_cli._validate_finalized_video("output.mp4", expected_frames=2)

    def test_output_byte_limit_is_enforced_without_large_fixture(self) -> None:
        with mock.patch.object(
            inference_cli.os.path,
            "getsize",
            return_value=inference_cli.MAX_OUTPUT_BYTES + 1,
        ):
            with self.assertRaisesRegex(RuntimeError, "output exceeds safety limit"):
                inference_cli._enforce_output_size("output.mp4")

    def test_png_sequence_byte_limit_is_aggregate(self) -> None:
        with mock.patch.object(
            inference_cli.os.path,
            "getsize",
            side_effect=[inference_cli.MAX_OUTPUT_BYTES, 1],
        ):
            with self.assertRaisesRegex(RuntimeError, "output exceeds safety limit"):
                inference_cli._enforce_png_chunk_size(
                    "frames", "clip", start_index=0, frame_count=2, existing_bytes=0
                )

    def test_default_cli_streams_in_webui_compatible_chunks(self) -> None:
        args = inference_cli.parse_arguments(["input.mp4"])
        self.assertEqual(args.chunk_size, 25)

    def test_combined_pixel_frame_budget_rejects_individually_valid_long_video(self) -> None:
        from src.utils.resource_limits import validate_media_workload

        with self.assertRaisesRegex(ValueError, "Pixel-frame workload"):
            validate_media_workload(
                width=1920,
                height=1080,
                frames=20_000,
                resolution=1080,
                max_resolution=0,
                chunk_size=25,
            )

    def test_combined_pixel_frame_budget_accepts_normal_video(self) -> None:
        from src.utils.resource_limits import validate_media_workload

        self.assertEqual(
            validate_media_workload(
                width=1920,
                height=1080,
                frames=300,
                resolution=1080,
                max_resolution=0,
                chunk_size=25,
            ),
            (1920, 1080),
        )

    def test_multi_gpu_full_result_materialization_is_rejected_before_workers_start(self) -> None:
        args = inference_cli.parse_arguments(["input.mp4"])
        video_info = {
            "video_path": "input.mp4",
            "start_frame": 0,
            "frames_to_process": 300,
            "source_width": 1920,
            "source_height": 1080,
        }

        with mock.patch.object(inference_cli.mp, "Process") as process:
            with self.assertRaisesRegex(ValueError, "Multi-GPU result materialization"):
                inference_cli._gpu_processing(
                    None,
                    ["0", "1"],
                    args,
                    video_info=video_info,
                )

        process.assert_not_called()

    def test_multi_gpu_result_deadline_scales_with_admitted_work(self) -> None:
        short = inference_cli._multi_gpu_result_timeout_seconds(
            target_width=1920,
            target_height=1080,
            assigned_frames=1,
        )
        long = inference_cli._multi_gpu_result_timeout_seconds(
            target_width=1920,
            target_height=1080,
            assigned_frames=300,
        )

        self.assertGreater(long, short)
        self.assertGreater(long, 30 * 60)

    def test_worker_ack_timeout_does_not_publish_false_failure(self) -> None:
        results = _RecordingQueue()
        args = vars(inference_cli.parse_arguments(["input.png"]))

        with mock.patch.object(
            inference_cli,
            "_process_frames_core",
            return_value=torch.zeros((1, 2, 2, 3), dtype=torch.float32),
        ):
            inference_cli._worker_process(
                0,
                "0",
                np.zeros((1, 2, 2, 3), dtype=np.float32),
                args,
                results,
                _TimedOutAckQueue(),
                handoff_timeout_seconds=0.01,
            )

        self.assertEqual(len(results.messages), 1)
        self.assertTrue(results.messages[0][1])
        self.assertTrue(all(timeout is not None for timeout in results.put_timeouts))

    def test_cli_rejects_oversized_dimensions_before_frame_decode(self) -> None:
        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda prop: {
            inference_cli.cv2.CAP_PROP_FPS: 30.0,
            inference_cli.cv2.CAP_PROP_FRAME_COUNT: 1,
            inference_cli.cv2.CAP_PROP_FRAME_WIDTH: 3841,
            inference_cli.cv2.CAP_PROP_FRAME_HEIGHT: 2160,
        }.get(prop, 0)
        args = inference_cli.parse_arguments([
            "input.mp4", "--output", "output.mp4", "--output_format", "mp4",
        ])

        with mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli.os.path, "exists", return_value=True), \
             mock.patch.object(inference_cli.os.path, "getsize", return_value=1024), \
             mock.patch.object(inference_cli.cv2, "VideoCapture", return_value=cap), \
             mock.patch.object(inference_cli, "_stream_video_chunks") as stream:
            with self.assertRaisesRegex(ValueError, "safety limit"):
                inference_cli.process_single_file("input.mp4", args, ["0"])

        stream.assert_not_called()

    def test_cli_rejects_oversized_image_before_pixel_decode(self) -> None:
        args = inference_cli.parse_arguments([
            "input.png", "--output", "output.png", "--output_format", "png",
        ])

        with mock.patch.object(inference_cli, "get_input_type", return_value="image"), \
             mock.patch.object(inference_cli.os.path, "isfile", return_value=True), \
             mock.patch.object(inference_cli.os.path, "getsize", return_value=1024), \
             mock.patch.object(inference_cli, "_probe_image_dimensions", return_value=(3841, 1)), \
             mock.patch.object(inference_cli, "extract_frames_from_image") as decode:
            with self.assertRaisesRegex(ValueError, "safety limit"):
                inference_cli.process_single_file("input.png", args, ["0"])

        decode.assert_not_called()

    def test_comfyui_rejects_oversized_tensor_before_model_access(self) -> None:
        from src.utils.resource_limits import validate_tensor_workload

        image = torch.zeros((1, 1, 3841, 3))
        with self.assertRaisesRegex(ValueError, "safety limit"):
            validate_tensor_workload(image, resolution=1080, max_resolution=0)

    def test_multi_gpu_video_assignments_never_include_zero_frame_workers(self) -> None:
        assignments = inference_cli._build_video_worker_assignments(
            start_frame=0,
            total_frames=2,
            device_list=["0", "1", "2", "3"],
            overlap=0,
        )

        self.assertEqual(len(assignments), 2)
        self.assertTrue(all(item["end_frame"] > item["start_frame"] for item in assignments))

    def test_multi_gpu_worker_failure_propagates_without_waiting_for_missing_results(self) -> None:
        results = queue.Queue()
        results.put((0, False, None, "RuntimeError: worker failed"))

        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            inference_cli._collect_worker_results(
                workers=[_FakeProcess(None)],
                return_queue=results,
                expected_results=1,
                timeout_seconds=0.1,
                poll_interval=0.01,
            )

    def test_multi_gpu_exited_worker_fails_bounded_poll(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "exited"):
            inference_cli._collect_worker_results(
                workers=[_FakeProcess(3)],
                return_queue=queue.Queue(),
                expected_results=1,
                timeout_seconds=0.1,
                poll_interval=0.01,
            )

    def test_model_cache_hit_is_bound_to_expected_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.write_bytes(b"trusted-model")
            expected = __import__("hashlib").sha256(b"trusted-model").hexdigest()
            self.assertTrue(downloads.validate_file(str(model), expected, directory))

            original = model.stat()
            model.write_bytes(b"evil-model!!!")
            os.utime(model, ns=(original.st_atime_ns, original.st_mtime_ns))

            self.assertFalse(downloads.is_file_validated_cached(str(model), expected, directory))

    def test_validated_model_loader_keeps_hashed_file_identity_after_path_swap(self) -> None:
        from src.core import model_loader
        from src.utils import secure_io
        from src.utils.model_registry import MODEL_REGISTRY

        with tempfile.TemporaryDirectory() as raw_directory:
            directory = str(Path(raw_directory).resolve())
            model = Path(directory) / "model.safetensors"
            model.write_bytes(b"trusted-model")
            expected = __import__("hashlib").sha256(b"trusted-model").hexdigest()
            loader_paths = []

            def replace_then_load(stable_path: str, **_kwargs: object) -> dict[str, bytes]:
                loader_paths.append(stable_path)
                replacement = model.with_suffix(".replacement")
                replacement.write_bytes(b"evil-model")
                os.replace(replacement, model)
                return {"payload": Path(stable_path).read_bytes()}

            with mock.patch.dict(MODEL_REGISTRY, {model.name: mock.Mock(sha256=expected)}), \
                 mock.patch.object(secure_io, "_HAS_DESCRIPTOR_RELATIVE_IO", False), \
                 mock.patch.object(model_loader, "SAFETENSORS_AVAILABLE", True), \
                 mock.patch.object(model_loader, "load_safetensors_file", side_effect=replace_then_load):
                state = model_loader.load_quantized_state_dict(str(model))

            self.assertEqual(state["payload"], b"trusted-model")
            self.assertNotEqual(loader_paths, [str(model)])
            self.assertTrue(loader_paths[0].endswith(".safetensors"))
            self.assertNotIn("/dev/fd/", loader_paths[0])
            self.assertFalse(Path(loader_paths[0]).exists())

    def test_validation_cache_symlink_does_not_overwrite_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            victim = Path(directory) / "victim.json"
            victim.write_text("preserve", encoding="utf-8")
            cache = Path(directory) / ".validation_cache.json"
            cache.symlink_to(victim)

            downloads.save_validation_cache({"safe": True}, directory)

            self.assertEqual(victim.read_text(encoding="utf-8"), "preserve")
            self.assertTrue(cache.is_file())
            self.assertFalse(cache.is_symlink())

    def test_shared_writable_output_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as parent:
            shared = Path(parent) / "shared"
            shared.mkdir(mode=0o777)
            shared.chmod(0o777)

            with self.assertRaisesRegex(RuntimeError, "writable directory"):
                inference_cli._save_image_bgr(
                    np.zeros((2, 2, 3), dtype=np.uint8),
                    str(shared / "output.png"),
                )

    def test_output_directory_symlink_component_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory).resolve()
            target = directory / "target"
            target.mkdir()
            link = directory / "outputs"
            link.symlink_to(target, target_is_directory=True)

            with self.assertRaisesRegex(RuntimeError, "symlink"):
                inference_cli._save_image_bgr(
                    np.zeros((2, 2, 3), dtype=np.uint8),
                    str(link / "output.png"),
                )

    def test_download_staging_symlink_does_not_overwrite_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            victim = Path(directory) / "victim.bin"
            victim.write_bytes(b"preserve")
            model = Path(directory) / "model.bin"
            Path(str(model) + ".download").symlink_to(victim)

            with mock.patch.object(downloads.urllib.request, "urlopen", return_value=_DownloadResponse(b"model")):
                self.assertTrue(downloads.download_with_resume("https://example.invalid/model", str(model)))

            self.assertEqual(victim.read_bytes(), b"preserve")
            self.assertEqual(model.read_bytes(), b"model")

    def test_image_output_symlink_is_replaced_without_touching_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            victim = Path(directory) / "victim.png"
            victim.write_bytes(b"preserve")
            output = Path(directory) / "output.png"
            output.symlink_to(victim)
            frame = np.zeros((2, 2, 3), dtype=np.uint8)

            inference_cli._save_image_bgr(frame, str(output))

            self.assertEqual(victim.read_bytes(), b"preserve")
            self.assertTrue(output.is_file())
            self.assertFalse(output.is_symlink())


if __name__ == "__main__":
    unittest.main()
