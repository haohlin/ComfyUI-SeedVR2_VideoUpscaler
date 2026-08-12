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


if __name__ == "__main__":
    unittest.main()
