import contextlib
import io
import json
import unittest
from unittest import mock

import inference_cli


def json_events(output: str) -> list[dict[str, object]]:
    events = []
    for line in output.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if value.get("schema_version") == 1:
            events.append(value)
    return events


class CliProgressLifecycleTests(unittest.TestCase):
    def base_args(self) -> list[str]:
        return ["input.mp4", "--output", "output.mp4"]

    def run_finalized_video_validation(
        self,
        *,
        is_file: bool,
        size: int,
        readable: bool,
    ) -> tuple[int, list[dict[str, object]]]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        input_cap = mock.Mock()
        input_cap.isOpened.return_value = True
        input_cap.get.side_effect = lambda prop: {
            inference_cli.cv2.CAP_PROP_FPS: 30.0,
            inference_cli.cv2.CAP_PROP_FRAME_COUNT: 1,
            inference_cli.cv2.CAP_PROP_FRAME_WIDTH: 2,
            inference_cli.cv2.CAP_PROP_FRAME_HEIGHT: 2,
        }.get(prop, 0)
        output_cap = mock.Mock()
        output_cap.isOpened.return_value = True
        output_cap.read.return_value = (readable, mock.Mock() if readable else None)
        writer = mock.Mock()

        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli.os.path, "exists", return_value=True), \
             mock.patch.object(inference_cli.os.path, "isfile", return_value=is_file), \
             mock.patch.object(inference_cli.os.path, "getsize", return_value=size), \
             mock.patch.object(
                 inference_cli.cv2,
                 "VideoCapture",
                 side_effect=[input_cap, output_cap],
             ), \
             mock.patch.object(
                 inference_cli,
                 "_stream_video_chunks",
                 return_value=[inference_cli.torch.zeros((1, 2, 2, 3))],
             ), \
             mock.patch.object(inference_cli, "save_frames_to_video", return_value=writer), \
             contextlib.redirect_stdout(stdout), \
             contextlib.redirect_stderr(stderr):
            result = inference_cli.main(self.base_args() + [
                "--output_format", "mp4", "--progress_format", "jsonl",
            ])

        return result, json_events(stdout.getvalue())

    def test_default_cli_emits_no_machine_events(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli, "process_single_file", return_value=3), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main(self.base_args())

        self.assertEqual(result, 0)
        self.assertEqual(json_events(stdout.getvalue()), [])

    def test_explicit_human_cli_keeps_human_output_without_machine_events(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli, "process_single_file", return_value=3), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main(self.base_args() + ["--progress_format", "human"])

        self.assertEqual(result, 0)
        self.assertIn("All upscaling processes completed successfully", stdout.getvalue())
        self.assertEqual(json_events(stdout.getvalue()), [])

    def test_jsonl_cli_emits_preparation_then_completed(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli, "process_single_file", return_value=3), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main(self.base_args() + ["--progress_format", "jsonl"])

        self.assertEqual(result, 0)
        events = json_events(stdout.getvalue())
        self.assertEqual(events[0]["event_type"], "model_preparation_started")
        self.assertEqual(events[0]["phase"], "preparing")
        self.assertEqual(events[1]["event_type"], "model_preparation_completed")
        self.assertEqual(events[-1]["event_type"], "completed")
        self.assertEqual(events[-1]["phase"], "completed")
        self.assertEqual([event["sequence"] for event in events], list(range(1, len(events) + 1)))

    def test_event_sequence_restarts_for_each_cli_invocation(self) -> None:
        first_stdout = io.StringIO()
        second_stdout = io.StringIO()
        patches = (
            mock.patch.object(inference_cli, "download_weight", return_value=True),
            mock.patch.object(inference_cli, "get_input_type", return_value="video"),
            mock.patch.object(inference_cli, "process_single_file", return_value=1),
        )
        with patches[0], patches[1], patches[2]:
            with contextlib.redirect_stdout(first_stdout):
                self.assertEqual(inference_cli.main(self.base_args() + ["--progress_format", "jsonl"]), 0)
            with contextlib.redirect_stdout(second_stdout):
                self.assertEqual(inference_cli.main(self.base_args() + ["--progress_format", "jsonl"]), 0)

        self.assertEqual(json_events(first_stdout.getvalue())[0]["sequence"], 1)
        self.assertEqual(json_events(second_stdout.getvalue())[0]["sequence"], 1)
        self.assertEqual(json_events(first_stdout.getvalue())[0]["work_sequence"], 0)
        self.assertEqual(json_events(second_stdout.getvalue())[0]["work_sequence"], 0)

    def test_failed_download_keeps_nonzero_exit_and_no_completed_event(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(inference_cli, "download_weight", return_value=False), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main(self.base_args() + ["--progress_format", "jsonl"])

        self.assertEqual(result, 1)
        self.assertNotIn("completed", [event["event_type"] for event in json_events(stdout.getvalue())])

    def test_output_event_is_once_and_contains_no_paths(self) -> None:
        stream = io.StringIO()
        reporter = inference_cli.ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()

        reporter.mark_output_started(
            chunk_index=1,
            chunk_count=3,
            chunk_unique_frames=3,
            chunk_context_frames=0,
            completed_unique_frames=0,
            total_unique_frames=8,
        )
        reporter.mark_output_started(
            chunk_index=2,
            chunk_count=3,
            chunk_unique_frames=3,
            chunk_context_frames=2,
            completed_unique_frames=3,
            total_unique_frames=8,
        )
        reporter.close()

        events = json_events(stream.getvalue())
        output_events = [event for event in events if event["event_type"] == "output_started"]
        self.assertEqual(len(output_events), 1)
        serialized = json.dumps(output_events[0]).lower()
        self.assertNotIn("input.mp4", serialized)
        self.assertNotIn("output.mp4", serialized)
        self.assertNotIn("model_dir", serialized)

    def test_single_gpu_video_output_event_precedes_first_write(self) -> None:
        stream = io.StringIO()
        reporter = inference_cli.ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()
        args = inference_cli.parse_arguments([
            "input.mp4", "--output", "output.mp4", "--output_format", "mp4",
        ])
        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda prop: {
            inference_cli.cv2.CAP_PROP_FPS: 30.0,
            inference_cli.cv2.CAP_PROP_FRAME_COUNT: 2,
            inference_cli.cv2.CAP_PROP_FRAME_WIDTH: 2,
            inference_cli.cv2.CAP_PROP_FRAME_HEIGHT: 2,
        }.get(prop, 0)
        event_types_at_write = []

        def record_events(*args: object, **kwargs: object) -> None:
            event_types_at_write.append([
                event["event_type"] for event in json_events(stream.getvalue())
            ])

        try:
            with mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
                 mock.patch.object(inference_cli.os.path, "exists", return_value=True), \
                 mock.patch.object(inference_cli.cv2, "VideoCapture", return_value=cap), \
                 mock.patch.object(
                     inference_cli,
                     "_stream_video_chunks",
                     return_value=[inference_cli.torch.zeros((2, 2, 2, 3))],
                 ), \
                 mock.patch.object(inference_cli, "save_frames_to_video", side_effect=record_events), \
                 mock.patch.object(inference_cli, "_validate_finalized_video"):
                frames = inference_cli.process_single_file(
                    "input.mp4",
                    args,
                    ["0"],
                    output_path="output.mp4",
                    progress=reporter,
                )
        finally:
            reporter.close()

        self.assertEqual(frames, 2)
        self.assertEqual(len(event_types_at_write), 1)
        self.assertIn("output_started", event_types_at_write[0])

    def test_multi_gpu_video_output_event_precedes_first_write(self) -> None:
        stream = io.StringIO()
        reporter = inference_cli.ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()
        args = inference_cli.parse_arguments([
            "input.mp4", "--output", "output.mp4", "--output_format", "mp4",
        ])
        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda prop: {
            inference_cli.cv2.CAP_PROP_FPS: 30.0,
            inference_cli.cv2.CAP_PROP_FRAME_COUNT: 2,
            inference_cli.cv2.CAP_PROP_FRAME_WIDTH: 2,
            inference_cli.cv2.CAP_PROP_FRAME_HEIGHT: 2,
        }.get(prop, 0)
        event_types_at_write = []

        def record_events(*args: object, **kwargs: object) -> None:
            event_types_at_write.append([
                event["event_type"] for event in json_events(stream.getvalue())
            ])

        try:
            with mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
                 mock.patch.object(inference_cli.os.path, "exists", return_value=True), \
                 mock.patch.object(inference_cli.cv2, "VideoCapture", return_value=cap), \
                 mock.patch.object(
                     inference_cli,
                     "_gpu_processing",
                     return_value=inference_cli.torch.zeros((2, 2, 2, 3)),
                 ), \
                 mock.patch.object(inference_cli, "save_frames_to_video", side_effect=record_events), \
                 mock.patch.object(inference_cli, "_validate_finalized_video"):
                frames = inference_cli.process_single_file(
                    "input.mp4",
                    args,
                    ["0", "1"],
                    output_path="output.mp4",
                    progress=reporter,
                )
        finally:
            reporter.close()

        self.assertEqual(frames, 2)
        self.assertEqual(len(event_types_at_write), 1)
        self.assertIn("output_started", event_types_at_write[0])

    def test_image_output_event_precedes_write(self) -> None:
        stream = io.StringIO()
        reporter = inference_cli.ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()
        args = inference_cli.parse_arguments([
            "input.png", "--output", "output.png", "--output_format", "png",
        ])
        event_types_at_write = []

        def record_events(*args: object, **kwargs: object) -> None:
            event_types_at_write.append([
                event["event_type"] for event in json_events(stream.getvalue())
            ])

        try:
            with mock.patch.object(inference_cli, "get_input_type", return_value="image"), \
                 mock.patch.object(
                     inference_cli,
                     "extract_frames_from_image",
                     return_value=(inference_cli.torch.zeros((1, 2, 2, 3)), 1),
                 ), \
                 mock.patch.object(
                     inference_cli,
                     "_single_gpu_direct_processing",
                     return_value=inference_cli.torch.zeros((1, 2, 2, 3)),
                 ), \
                 mock.patch.object(inference_cli.os, "makedirs"), \
                 mock.patch.object(inference_cli, "_save_image_bgr", side_effect=record_events):
                frames = inference_cli.process_single_file(
                    "input.png",
                    args,
                    ["0"],
                    output_path="output.png",
                    progress=reporter,
                )
        finally:
            reporter.close()

        self.assertEqual(frames, 1)
        self.assertEqual(len(event_types_at_write), 1)
        self.assertIn("output_started", event_types_at_write[0])

    def test_processing_exception_returns_nonzero_without_completed(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli, "process_single_file", side_effect=RuntimeError("failed")), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main(self.base_args() + ["--progress_format", "jsonl"])

        self.assertEqual(result, 1)
        events = json_events(stdout.getvalue())
        self.assertNotIn("completed", [event["event_type"] for event in events])

    def test_false_image_write_returns_nonzero_without_completed(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        frames = inference_cli.torch.zeros((1, 2, 2, 3))
        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="image"), \
             mock.patch.object(inference_cli, "extract_frames_from_image", return_value=(frames, 1)), \
             mock.patch.object(inference_cli, "_single_gpu_direct_processing", return_value=frames), \
             mock.patch.object(inference_cli.os, "makedirs"), \
             mock.patch.object(inference_cli.cv2, "imwrite", return_value=False), \
             contextlib.redirect_stdout(stdout), \
             contextlib.redirect_stderr(stderr):
            result = inference_cli.main([
                "input.png",
                "--output", "output.png",
                "--output_format", "png",
                "--progress_format", "jsonl",
            ])

        event_types = [event["event_type"] for event in json_events(stdout.getvalue())]
        self.assertEqual(result, 1)
        self.assertIn("output_started", event_types)
        self.assertNotIn("completed", event_types)

    def test_missing_finalized_video_returns_nonzero_without_completed(self) -> None:
        result, events = self.run_finalized_video_validation(
            is_file=False,
            size=128,
            readable=True,
        )

        event_types = [event["event_type"] for event in events]
        self.assertEqual(result, 1)
        self.assertIn("output_started", event_types)
        self.assertNotIn("completed", event_types)

    def test_empty_finalized_video_returns_nonzero_without_completed(self) -> None:
        result, events = self.run_finalized_video_validation(
            is_file=True,
            size=0,
            readable=True,
        )

        event_types = [event["event_type"] for event in events]
        self.assertEqual(result, 1)
        self.assertIn("output_started", event_types)
        self.assertNotIn("completed", event_types)

    def test_unreadable_finalized_video_returns_nonzero_without_completed(self) -> None:
        result, events = self.run_finalized_video_validation(
            is_file=True,
            size=128,
            readable=False,
        )

        event_types = [event["event_type"] for event in events]
        self.assertEqual(result, 1)
        self.assertIn("output_started", event_types)
        self.assertNotIn("completed", event_types)

    def test_keyboard_interrupt_propagates_without_completed_event(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", return_value="video"), \
             mock.patch.object(inference_cli, "process_single_file", side_effect=KeyboardInterrupt), \
             contextlib.redirect_stdout(stdout):
            with self.assertRaises(KeyboardInterrupt):
                inference_cli.main(self.base_args() + ["--progress_format", "jsonl"])

        events = json_events(stdout.getvalue())
        self.assertNotIn("completed", [event["event_type"] for event in events])

    def test_directory_files_share_invocation_reporter(self) -> None:
        reporters = []
        stdout = io.StringIO()

        def record_reporter(*args: object, **kwargs: object) -> int:
            reporters.append(kwargs["progress"])
            return 1

        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", side_effect=["directory", "video", "video", "video", "video"]), \
             mock.patch.object(inference_cli, "get_media_files", return_value=["one.mp4", "two.mp4"]), \
             mock.patch.object(inference_cli, "process_single_file", side_effect=record_reporter), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main(["inputs", "--output", "outputs", "--progress_format", "jsonl"])

        self.assertEqual(result, 0)
        self.assertEqual(len(reporters), 2)
        self.assertIs(reporters[0], reporters[1])
        self.assertIsInstance(reporters[0], inference_cli.ProgressReporter)

    @mock.patch.object(inference_cli, "_validate_finalized_video")
    def test_jsonl_directory_resets_file_work_without_resetting_sequences(
        self,
        _validate_finalized_video: mock.Mock,
    ) -> None:
        stdout = io.StringIO()
        first_cap = mock.Mock()
        second_cap = mock.Mock()
        for cap, frame_count in ((first_cap, 2), (second_cap, 1)):
            cap.isOpened.return_value = True
            cap.get.side_effect = lambda prop, count=frame_count: {
                inference_cli.cv2.CAP_PROP_FPS: 30.0,
                inference_cli.cv2.CAP_PROP_FRAME_COUNT: count,
                inference_cli.cv2.CAP_PROP_FRAME_WIDTH: 2,
                inference_cli.cv2.CAP_PROP_FRAME_HEIGHT: 2,
            }.get(prop, 0)

        def input_type(path: str) -> str:
            return "directory" if path == "inputs" else "video"

        def setup_context(**kwargs: object) -> dict[str, object]:
            return {
                "dit_device": "mps",
                "vae_device": "mps",
                "compute_dtype": mock.Mock(),
            }

        def compute_info(**kwargs: object) -> tuple[object, dict[str, object]]:
            context = kwargs["ctx"]
            frames = kwargs["images"]
            context["final_video"] = frames
            return frames, {}

        def phase(phase_name: str):
            def run(*args: object, **kwargs: object) -> dict[str, object]:
                context = kwargs["ctx"]
                frames = context["final_video"]
                kwargs["progress_callback"](1, 1, int(frames.shape[0]), phase_name)
                return context

            return run

        first_frames = inference_cli.torch.zeros((2, 2, 2, 3))
        second_frames = inference_cli.torch.zeros((1, 2, 2, 3))

        with mock.patch.object(inference_cli, "download_weight", return_value=True), \
             mock.patch.object(inference_cli, "get_input_type", side_effect=input_type), \
             mock.patch.object(inference_cli, "get_media_files", return_value=["one.mp4", "two.mp4"]), \
             mock.patch.object(inference_cli.os.path, "exists", return_value=True), \
             mock.patch.object(inference_cli.cv2, "VideoCapture", side_effect=[first_cap, second_cap]), \
             mock.patch.object(inference_cli, "_read_frames_from_cap", side_effect=[first_frames, second_frames]), \
             mock.patch.object(inference_cli, "get_gpu_backend", return_value="mps"), \
             mock.patch.object(inference_cli, "_device_id_to_name", return_value="mps"), \
             mock.patch.object(inference_cli, "_parse_offload_device", return_value=None), \
             mock.patch.object(inference_cli, "setup_generation_context", side_effect=setup_context), \
             mock.patch.object(inference_cli, "prepare_runner", return_value=(mock.Mock(), {})), \
             mock.patch.object(inference_cli, "load_text_embeddings", return_value=mock.Mock()), \
             mock.patch.object(inference_cli, "compute_generation_info", side_effect=compute_info), \
             mock.patch.object(inference_cli, "log_generation_start"), \
             mock.patch.object(inference_cli, "encode_all_batches", side_effect=phase("Phase 1: Encoding")), \
             mock.patch.object(inference_cli, "upscale_all_batches", side_effect=phase("Phase 2: Upscaling")), \
             mock.patch.object(inference_cli, "decode_all_batches", side_effect=phase("Phase 3: Decoding")), \
             mock.patch.object(inference_cli, "postprocess_all_batches", side_effect=phase("Phase 4: Post-processing")), \
             mock.patch.object(inference_cli, "save_frames_to_video", return_value=None), \
             contextlib.redirect_stdout(stdout):
            result = inference_cli.main([
                "inputs",
                "--output",
                "outputs",
                "--progress_format",
                "jsonl",
            ])

        self.assertEqual(result, 0)
        events = json_events(stdout.getvalue())
        self.assertEqual([event["sequence"] for event in events], list(range(1, len(events) + 1)))
        measured = [event for event in events if event["measured_work"]]
        self.assertEqual([event["work_sequence"] for event in measured], list(range(1, 11)))
        started = [event for event in events if event["event_type"] == "chunk_started"]
        completed = [event for event in events if event["event_type"] == "chunk_completed"]
        self.assertEqual([event["total_unique_frames"] for event in started], [2, 1])
        self.assertEqual([event["completed_unique_frames"] for event in completed], [2, 1])
        self.assertEqual(
            [event["phase"] for event in events if event["event_type"] == "phase_progress"],
            ["encoding", "upscaling", "decoding", "postprocessing"] * 2,
        )
        self.assertEqual(events[-1]["event_type"], "completed")

    def test_invalid_progress_format_is_rejected_by_argparse(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                inference_cli.main(self.base_args() + ["--progress_format", "xml"])

        self.assertEqual(raised.exception.code, 2)

    def test_legacy_none_progress_format_is_rejected_by_argparse(self) -> None:
        with mock.patch.object(inference_cli, "download_weight", return_value=False), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                inference_cli.main(self.base_args() + ["--progress_format", "none"])

        self.assertEqual(raised.exception.code, 2)

    def test_single_gpu_core_passes_same_phase_callback_to_four_phases(self) -> None:
        reporter = mock.Mock()
        phase_callback = mock.Mock()
        reporter.enabled = True
        reporter.phase_callback.return_value = phase_callback
        runner = mock.Mock()
        context = {
            "dit_device": "mps",
            "vae_device": "mps",
            "compute_dtype": mock.Mock(),
        }
        args = mock.Mock(
            cache_dit=False,
            cache_vae=False,
            dit_offload_device="none",
            vae_offload_device="none",
            tensor_offload_device="cpu",
            compile_dit=False,
            compile_vae=False,
            model_dir=None,
            dit_model="seedvr2_ema_3b_fp8_e4m3fn.safetensors",
            blocks_to_swap=0,
            swap_io_components=False,
            vae_encode_tiled=False,
            vae_encode_tile_size=1024,
            vae_encode_tile_overlap=128,
            vae_decode_tiled=False,
            vae_decode_tile_size=1024,
            vae_decode_tile_overlap=128,
            tile_debug="false",
            attention_mode="sdpa",
            resolution=1080,
            max_resolution=0,
            batch_size=5,
            uniform_batch_size=False,
            seed=42,
            prepend_frames=0,
            temporal_overlap=0,
            input_noise_scale=0.0,
            color_correction="lab",
            latent_noise_scale=0.0,
        )
        frames = mock.Mock()
        frames.is_cuda = False
        frames.is_mps = False
        frames.dtype = None
        phase_result = {"final_video": frames}

        with mock.patch.object(inference_cli, "get_gpu_backend", return_value="mps"), \
             mock.patch.object(inference_cli, "_device_id_to_name", return_value="mps"), \
             mock.patch.object(inference_cli, "_parse_offload_device", return_value=None), \
             mock.patch.object(inference_cli, "setup_generation_context", return_value=context), \
             mock.patch.object(inference_cli, "prepare_runner", return_value=(runner, {})), \
             mock.patch.object(inference_cli, "load_text_embeddings", return_value=mock.Mock()), \
             mock.patch.object(inference_cli, "compute_generation_info", return_value=(frames, {})), \
             mock.patch.object(inference_cli, "log_generation_start"), \
             mock.patch.object(inference_cli, "encode_all_batches", return_value=context) as encode, \
             mock.patch.object(inference_cli, "upscale_all_batches", return_value=context) as upscale, \
             mock.patch.object(inference_cli, "decode_all_batches", return_value=context) as decode, \
             mock.patch.object(inference_cli, "postprocess_all_batches", return_value=phase_result) as postprocess:
            inference_cli._process_frames_core(
                frames,
                args,
                "0",
                inference_cli.debug,
                progress=reporter,
                chunk_index=2,
                chunk_count=5,
                chunk_unique_frames=20,
                chunk_context_frames=3,
                completed_unique_frames=20,
                total_unique_frames=100,
            )
            inference_cli._process_frames_core(
                frames,
                args,
                "0",
                inference_cli.debug,
                progress=reporter,
                chunk_index=3,
                chunk_count=5,
                chunk_unique_frames=20,
                chunk_context_frames=3,
                completed_unique_frames=40,
                total_unique_frames=100,
            )

        reporter.phase_callback.assert_has_calls([
            mock.call(
                chunk_index=2,
                chunk_count=5,
                chunk_unique_frames=20,
                chunk_context_frames=3,
                completed_unique_frames=20,
                total_unique_frames=100,
            ),
            mock.call(
                chunk_index=3,
                chunk_count=5,
                chunk_unique_frames=20,
                chunk_context_frames=3,
                completed_unique_frames=40,
                total_unique_frames=100,
            ),
        ])
        preparation_calls = [
            call for call in reporter.emit.call_args_list
            if call.args and call.args[0] in {
                "model_preparation_started",
                "model_preparation_completed",
            }
        ]
        self.assertEqual(
            [call.args[0] for call in preparation_calls],
            [
                "model_preparation_started",
                "model_preparation_completed",
                "model_preparation_started",
                "model_preparation_completed",
            ],
        )
        self.assertEqual([call.kwargs["chunk_index"] for call in preparation_calls], [2, 2, 3, 3])
        self.assertTrue(all(call.kwargs["chunk_context_frames"] == 3 for call in preparation_calls))
        self.assertIs(encode.call_args.kwargs["progress_callback"], phase_callback)
        self.assertIs(upscale.call_args.kwargs["progress_callback"], phase_callback)
        self.assertIs(decode.call_args.kwargs["progress_callback"], phase_callback)
        self.assertIs(postprocess.call_args.kwargs["progress_callback"], phase_callback)

    def test_streaming_chunks_exclude_overlap_from_completed_work(self) -> None:
        reporter = mock.Mock()
        reporter.enabled = True
        cap = mock.Mock()
        first = inference_cli.torch.zeros((3, 2, 2, 3))
        second = inference_cli.torch.zeros((2, 2, 2, 3))
        results = [
            inference_cli.torch.zeros((3, 2, 2, 3)),
            inference_cli.torch.zeros((4, 2, 2, 3)),
        ]

        with mock.patch.object(inference_cli, "_read_frames_from_cap", side_effect=[first, second]), \
             mock.patch.object(inference_cli, "_process_frames_core", side_effect=results), \
             mock.patch.object(inference_cli, "clear_memory"):
            produced = list(inference_cli._stream_video_chunks(
                cap=cap,
                frames_to_process=5,
                chunk_size=3,
                overlap=2,
                args=mock.Mock(prepend_frames=0),
                device_id="0",
                debug=inference_cli.debug,
                runner_cache=None,
                total_chunks=2,
                progress=reporter,
            ))

        self.assertEqual([result.shape[0] for result in produced], [3, 2])
        started = [
            call for call in reporter.emit.call_args_list
            if call.args == ("chunk_started",)
        ]
        completed = [
            call for call in reporter.emit.call_args_list
            if call.args == ("chunk_completed",)
        ]
        self.assertEqual([call.kwargs["chunk_unique_frames"] for call in started], [3, 2])
        self.assertEqual([call.kwargs["chunk_context_frames"] for call in started], [0, 2])
        self.assertEqual([call.kwargs["completed_unique_frames"] for call in started], [0, 3])
        self.assertEqual([call.kwargs["completed_unique_frames"] for call in completed], [3, 5])
        self.assertTrue(all(call.kwargs["total_unique_frames"] == 5 for call in started + completed))


if __name__ == "__main__":
    unittest.main()
