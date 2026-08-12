import os
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import inference_cli
from src.core import generation_phases
from src.utils import downloads, secure_io


class SecurityFinalFixTests(unittest.TestCase):
    def test_safe_generated_output_path_is_lexical_absolute_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            expected = os.path.abspath(os.path.join(directory, "clip.mp4"))

            actual = inference_cli.generate_output_path(
                "clip.mp4", "mp4", output_dir=directory, input_type="video"
            )

        self.assertEqual(actual, expected)

    def test_generated_image_output_rejects_linked_directory_without_target_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "outputs"
            link.symlink_to(target, target_is_directory=True)
            output = inference_cli.generate_output_path(
                "image.png", "png", output_dir=str(link), input_type="image"
            )

            with self.assertRaisesRegex(RuntimeError, "symlink"):
                inference_cli._save_image_bgr(
                    np.zeros((2, 2, 3), dtype=np.uint8), output
                )

            self.assertEqual(list(target.iterdir()), [])

    def test_generated_png_sequence_rejects_linked_directory_without_target_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "outputs"
            link.symlink_to(target, target_is_directory=True)
            output = inference_cli.generate_output_path(
                "clip.mp4", "png", output_dir=str(link), input_type="video"
            )

            with self.assertRaisesRegex(RuntimeError, "symlink"):
                inference_cli.save_frames_to_image(
                    torch.zeros((1, 2, 2, 3)), output, "clip"
                )

            self.assertEqual(list(target.iterdir()), [])

    def test_generated_video_output_rejects_linked_directory_before_codec_open(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "outputs"
            link.symlink_to(target, target_is_directory=True)
            output = inference_cli.generate_output_path(
                "clip.mp4", "mp4", output_dir=str(link), input_type="video"
            )

            with mock.patch.object(inference_cli.cv2, "VideoWriter") as writer:
                with self.assertRaisesRegex(RuntimeError, "symlink"):
                    inference_cli.save_frames_to_video(
                        torch.zeros((1, 2, 2, 3)), output
                    )

            writer.assert_not_called()
            self.assertEqual(list(target.iterdir()), [])

    def test_rejected_registered_linked_model_is_never_deleted(self) -> None:
        filename = "seedvr2_ema_3b-Q4_K_M.gguf"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            target = root / "external"
            target.mkdir()
            victim = target / filename
            victim.write_bytes(b"external-model")
            link = root / "registered"
            link.symlink_to(target, target_is_directory=True)

            with mock.patch.object(
                downloads, "find_model_file", return_value=str(link / filename)
            ), mock.patch.object(
                downloads, "download_with_resume", return_value=False
            ) as download, mock.patch.object(downloads.time, "sleep"):
                result = downloads.download_weight(
                    filename, filename, model_dir=str(cache)
                )

            self.assertFalse(result)
            self.assertTrue(victim.exists(), "unsafe-path rejection deleted target model")
            self.assertEqual(victim.read_bytes(), b"external-model")
            download.assert_not_called()

    def test_post_download_unsafe_path_is_never_deleted(self) -> None:
        filename = "seedvr2_ema_3b-Q4_K_M.gguf"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            external = root / "external"
            external.mkdir()
            victim = external / filename
            victim.write_bytes(b"external-model")
            moved_cache = root / "original-cache"

            def replace_parent_with_link(*_args: object, **_kwargs: object) -> bool:
                if cache.exists() and not cache.is_symlink():
                    cache.rename(moved_cache)
                    cache.symlink_to(external, target_is_directory=True)
                return True

            with mock.patch.object(
                downloads, "find_model_file", return_value=str(cache / filename)
            ), mock.patch.object(
                downloads, "download_with_resume", side_effect=replace_parent_with_link
            ), mock.patch.object(downloads.time, "sleep"):
                result = downloads.download_weight(
                    filename, filename, model_dir=str(cache)
                )

            self.assertFalse(result)
            self.assertTrue(victim.exists(), "post-download rejection deleted target model")
            self.assertEqual(victim.read_bytes(), b"external-model")

    def test_corrupt_regular_model_remains_eligible_for_safe_cleanup(self) -> None:
        filename = "seedvr2_ema_3b-Q4_K_M.gguf"
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            corrupt = cache / filename
            corrupt.write_bytes(b"corrupt")

            with mock.patch.object(
                downloads, "find_model_file", return_value=str(corrupt)
            ), mock.patch.object(
                downloads, "download_with_resume", return_value=False
            ), mock.patch.object(downloads.time, "sleep"), mock.patch.object(
                secure_io, "_HAS_DESCRIPTOR_RELATIVE_IO", False
            ):
                result = downloads.download_weight(
                    filename, filename, model_dir=str(cache)
                )

            self.assertFalse(result)
            self.assertFalse(corrupt.exists())

    def test_comfyui_rejects_uniform_batch_expansion_before_model_access(self) -> None:
        latest = types.ModuleType("comfy_api.latest")
        latest.io = types.SimpleNamespace(
            ComfyNode=object,
            Schema=object,
            NodeOutput=object,
        )
        comfy_api = types.ModuleType("comfy_api")
        comfy_api.latest = latest
        package = types.ModuleType("src.interfaces")
        package.__path__ = [str(Path("src/interfaces").resolve())]
        module_name = "src.interfaces.video_upscaler"
        spec = importlib.util.spec_from_file_location(
            module_name, Path("src/interfaces/video_upscaler.py")
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        video_upscaler = importlib.util.module_from_spec(spec)
        with mock.patch.dict(
            sys.modules,
            {
                "comfy_api": comfy_api,
                "comfy_api.latest": latest,
                "src.interfaces": package,
                module_name: video_upscaler,
            },
        ):
            spec.loader.exec_module(video_upscaler)

            image = torch.empty((1, 1080, 1920, 3), device="meta")
            model_accessed = False

            def record_model_access(*_args: object, **_kwargs: object) -> bool:
                nonlocal model_accessed
                model_accessed = True
                raise RuntimeError("model access")

            config = {"model": "model", "device": "cpu", "node_id": "node"}
            with mock.patch.object(
                video_upscaler, "download_weight", side_effect=record_model_access
            ):
                try:
                    video_upscaler.SeedVR2VideoUpscaler.execute(
                        image,
                        config,
                        config,
                        seed=1,
                        batch_size=16384,
                        uniform_batch_size=True,
                        prepend_frames=32,
                    )
                except Exception as exc:
                    caught = exc
                else:
                    caught = None

        self.assertIsInstance(caught, ValueError)
        self.assertRegex(str(caught), "safety limit")
        self.assertFalse(model_accessed)

    def test_encode_boundary_revalidates_uniform_batch_before_model_materialization(self) -> None:
        image = torch.empty((1, 1080, 1920, 3), device="meta")
        ctx = {"vae_device": torch.device("cpu")}

        try:
            generation_phases.encode_all_batches(
                mock.Mock(),
                ctx=ctx,
                images=image,
                debug=mock.Mock(),
                batch_size=16384,
                uniform_batch_size=True,
            )
        except Exception as exc:
            caught = exc
        else:
            caught = None

        self.assertIsInstance(caught, ValueError)
        self.assertRegex(str(caught), "safety limit")
        self.assertNotIn("input_images", ctx)

    def test_normal_comfyui_batch_workload_remains_admitted(self) -> None:
        from src.utils.resource_limits import validate_tensor_workload

        image = torch.empty((25, 1080, 1920, 3), device="meta")
        try:
            actual = validate_tensor_workload(
                image,
                resolution=1080,
                max_resolution=0,
                batch_size=25,
                uniform_batch_size=True,
                prepend_frames=4,
            )
        except Exception as exc:
            self.fail(f"normal workload rejected: {exc}")
        self.assertEqual(actual, (1920, 1080))


if __name__ == "__main__":
    unittest.main()
