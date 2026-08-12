import io
import json
import time
import unittest

from src.cli_progress import MAX_COUNTER, MAX_EVENT_BYTES, ProgressReporter


class FlushCountingStream(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1
        super().flush()


def parsed_lines(stream: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


class ProgressReporterTests(unittest.TestCase):
    def test_disabled_reporter_writes_nothing(self) -> None:
        stream = FlushCountingStream()
        reporter = ProgressReporter(progress_format="human", stream=stream)

        reporter.start()
        reporter.emit("model_preparation_started", phase="preparing")
        reporter.close()

        self.assertEqual(stream.getvalue(), "")
        self.assertEqual(stream.flush_count, 0)

    def test_jsonl_event_has_stable_schema_sequence_and_flush(self) -> None:
        stream = FlushCountingStream()
        ticks = iter((100.0, 101.25))
        reporter = ProgressReporter(
            progress_format="jsonl",
            stream=stream,
            clock=lambda: next(ticks),
        )

        reporter.start()
        reporter.emit(
            "phase_progress",
            phase="encoding",
            current_unit=2,
            total_units=5,
            current_frames=9,
            chunk_index=1,
            chunk_count=3,
            chunk_unique_frames=40,
            chunk_context_frames=0,
            completed_unique_frames=0,
            total_unique_frames=100,
        )
        reporter.close()

        self.assertEqual(parsed_lines(stream), [{
            "schema_version": 1,
            "sequence": 1,
            "work_sequence": 1,
            "measured_work": True,
            "event_type": "phase_progress",
            "elapsed_seconds": 1.25,
            "phase": "encoding",
            "current_unit": 2,
            "total_units": 5,
            "current_frames": 9,
            "chunk_index": 1,
            "chunk_count": 3,
            "chunk_unique_frames": 40,
            "chunk_context_frames": 0,
            "completed_unique_frames": 0,
            "total_unique_frames": 100,
        }])
        self.assertEqual(stream.flush_count, 1)

    def test_phase_callback_normalizes_all_four_upstream_names(self) -> None:
        stream = FlushCountingStream()
        reporter = ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()
        callback = reporter.phase_callback(
            chunk_index=1,
            chunk_count=4,
            chunk_unique_frames=25,
            chunk_context_frames=3,
            completed_unique_frames=0,
            total_unique_frames=100,
        )

        callback(1, 8, 5, "Phase 1: Encoding (batch 1)")
        callback(2, 8, 1, "Phase 2: Upscaling")
        callback(3, 8, 1, "Phase 3: Decoding")
        callback(4, 8, 1, "Phase 4: Post-processing")
        reporter.close()

        events = parsed_lines(stream)
        self.assertEqual(
            [event["phase"] for event in events],
            ["encoding", "upscaling", "decoding", "postprocessing"],
        )
        self.assertEqual([event["sequence"] for event in events], [1, 2, 3, 4])
        self.assertEqual([event["work_sequence"] for event in events], [1, 2, 3, 4])
        self.assertTrue(all(event["chunk_index"] == 1 for event in events))
        self.assertTrue(all(event["chunk_count"] == 4 for event in events))

    def test_invalid_or_decreasing_phase_counters_are_rejected(self) -> None:
        stream = FlushCountingStream()
        reporter = ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()
        callback = reporter.phase_callback(
            chunk_index=1,
            chunk_count=1,
            chunk_unique_frames=5,
            chunk_context_frames=0,
            completed_unique_frames=0,
            total_unique_frames=5,
        )

        callback(2, 4, 5, "Phase 1: Encoding")
        callback(2, 4, 5, "Phase 1: Encoding")

        with self.assertRaises(ValueError):
            callback(2, 5, 5, "Phase 1: Encoding")
        with self.assertRaises(ValueError):
            callback(1, 4, 5, "Phase 1: Encoding")
        with self.assertRaises(ValueError):
            callback(5, 4, 5, "Phase 1: Encoding")
        with self.assertRaises(ValueError):
            callback(1, 1, 1, "untrusted/path/to/input.mp4")

        reporter.close()
        self.assertEqual(len(parsed_lines(stream)), 1)

    def test_event_is_bounded_and_has_no_user_text_fields(self) -> None:
        stream = FlushCountingStream()
        reporter = ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()
        reporter.emit(
            "chunk_started",
            phase="encoding",
            chunk_index=1,
            chunk_count=2,
            chunk_unique_frames=3,
            chunk_context_frames=0,
            completed_unique_frames=0,
            total_unique_frames=5,
        )
        reporter.emit(
            "chunk_completed",
            phase="postprocessing",
            chunk_index=1,
            chunk_count=2,
            chunk_unique_frames=3,
            chunk_context_frames=0,
            completed_unique_frames=3,
            total_unique_frames=5,
        )
        with self.assertRaises(ValueError):
            reporter.emit(
                "chunk_started",
                phase="encoding",
                chunk_index=1,
                chunk_count=2,
                chunk_unique_frames=3,
                chunk_context_frames=0,
                completed_unique_frames=0,
                total_unique_frames=5,
            )
        reporter.close()

        line = stream.getvalue().encode("utf-8")
        event = parsed_lines(stream)[0]
        self.assertLessEqual(len(line.rstrip(b"\n")), MAX_EVENT_BYTES)
        self.assertEqual(set(event), {
            "schema_version", "sequence", "work_sequence", "measured_work", "event_type",
            "elapsed_seconds", "phase", "current_unit", "total_units", "current_frames",
            "chunk_index", "chunk_count", "chunk_unique_frames", "chunk_context_frames",
            "completed_unique_frames", "total_unique_frames",
        })
        self.assertNotIn("path", json.dumps(event).lower())
        self.assertNotIn("filename", json.dumps(event).lower())

        with self.assertRaises(ValueError):
            reporter.emit(
                "phase_progress",
                phase="encoding",
                current_unit=MAX_COUNTER + 1,
                total_units=MAX_COUNTER + 1,
            )

    def test_heartbeat_repeats_last_bounded_state(self) -> None:
        stream = FlushCountingStream()
        reporter = ProgressReporter(
            progress_format="jsonl",
            stream=stream,
            heartbeat_interval=0.01,
        )
        reporter.start()
        reporter.emit(
            "phase_progress",
            phase="upscaling",
            current_unit=3,
            total_units=9,
            current_frames=1,
            chunk_index=1,
            chunk_count=2,
            chunk_unique_frames=5,
            chunk_context_frames=0,
            completed_unique_frames=0,
            total_unique_frames=10,
        )
        time.sleep(0.035)
        reporter.close()

        heartbeats = [event for event in parsed_lines(stream) if event["event_type"] == "heartbeat"]
        self.assertGreaterEqual(len(heartbeats), 2)
        self.assertTrue(all(event["phase"] == "upscaling" for event in heartbeats))
        self.assertTrue(all(event["current_unit"] == 3 for event in heartbeats))
        self.assertTrue(all(event["measured_work"] is False for event in heartbeats))
        self.assertTrue(all(event["work_sequence"] == 1 for event in heartbeats))
        sequences = [int(event["sequence"]) for event in parsed_lines(stream)]
        self.assertEqual(sequences, sorted(set(sequences)))

    def test_chunk_completion_excludes_overlap_and_advances_work_once(self) -> None:
        stream = FlushCountingStream()
        reporter = ProgressReporter(progress_format="jsonl", stream=stream)
        reporter.start()
        reporter.emit(
            "chunk_started",
            phase="encoding",
            chunk_index=1,
            chunk_count=2,
            chunk_unique_frames=3,
            chunk_context_frames=0,
            completed_unique_frames=0,
            total_unique_frames=5,
        )
        reporter.emit(
            "chunk_completed",
            phase="postprocessing",
            chunk_index=1,
            chunk_count=2,
            chunk_unique_frames=3,
            chunk_context_frames=0,
            completed_unique_frames=3,
            total_unique_frames=5,
        )
        reporter.emit(
            "chunk_started",
            phase="encoding",
            chunk_index=2,
            chunk_count=2,
            chunk_unique_frames=2,
            chunk_context_frames=2,
            completed_unique_frames=3,
            total_unique_frames=5,
        )
        reporter.emit(
            "chunk_completed",
            phase="postprocessing",
            chunk_index=2,
            chunk_count=2,
            chunk_unique_frames=2,
            chunk_context_frames=2,
            completed_unique_frames=5,
            total_unique_frames=5,
        )
        reporter.close()

        _, _, started, completed = parsed_lines(stream)
        self.assertFalse(started["measured_work"])
        self.assertEqual(started["work_sequence"], 1)
        self.assertTrue(completed["measured_work"])
        self.assertEqual(completed["work_sequence"], 2)
        self.assertEqual(completed["completed_unique_frames"], 5)
        self.assertEqual(completed["chunk_context_frames"], 2)


if __name__ == "__main__":
    unittest.main()
