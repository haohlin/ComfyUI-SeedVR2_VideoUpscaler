"""Mandatory workload admission limits shared by CLI and ComfyUI entry points."""

from __future__ import annotations

from typing import Any


MAX_INPUT_BYTES = 2 * 1024 * 1024 * 1024
MAX_SOURCE_DIMENSION = 3840
MAX_SOURCE_PIXELS = 3840 * 2160
MAX_SOURCE_FRAMES = 216_000
MAX_TARGET_SHORT_SIDE = 4320
MAX_TARGET_DIMENSION = 7680
MAX_TARGET_PIXELS = 7680 * 4320
MAX_IN_MEMORY_BYTES = 16 * 1024 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024 * 1024
# Aggregate decoded RGB output is bounded independently of dimension and frame
# maxima. This makes long, high-resolution jobs finite even when streamed.
MAX_PIXEL_FRAMES = MAX_OUTPUT_BYTES // 3
MULTI_GPU_OUTPUT_COPY_FACTOR = 5
DEFAULT_CHUNK_SIZE = 25


def validate_input_size(input_bytes: int | None) -> None:
    if input_bytes is not None and (input_bytes < 0 or input_bytes > MAX_INPUT_BYTES):
        raise ValueError("Input bytes exceed safety limit")


def target_dimensions(
    width: int,
    height: int,
    resolution: int,
    max_resolution: int,
) -> tuple[int, int]:
    if min(width, height, resolution) <= 0:
        raise ValueError("Media dimensions and resolution must be positive")
    scale = resolution / min(width, height)
    target_width = max(1, round(width * scale))
    target_height = max(1, round(height * scale))
    if max_resolution > 0 and max(target_width, target_height) > max_resolution:
        scale = max_resolution / max(target_width, target_height)
        target_width = max(1, round(target_width * scale))
        target_height = max(1, round(target_height * scale))
    return target_width, target_height


def validate_media_workload(
    *,
    width: int,
    height: int,
    frames: int,
    resolution: int,
    max_resolution: int,
    chunk_size: int,
    input_bytes: int | None = None,
    channels: int = 4,
    bytes_per_channel: int = 4,
) -> tuple[int, int]:
    values = (width, height, frames, resolution, chunk_size, channels, bytes_per_channel)
    if any(not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("Media workload values must be positive integers")
    if max_resolution < 0:
        raise ValueError("max_resolution must be non-negative")
    validate_input_size(input_bytes)
    if channels not in (3, 4):
        raise ValueError("Media channels exceed safety limit")
    if max(width, height) > MAX_SOURCE_DIMENSION or width * height > MAX_SOURCE_PIXELS:
        raise ValueError("Source dimensions exceed safety limit")
    if frames > MAX_SOURCE_FRAMES:
        raise ValueError("Source frame count exceeds safety limit")
    if resolution > MAX_TARGET_SHORT_SIDE:
        raise ValueError("Target resolution exceeds safety limit")
    if max_resolution > MAX_TARGET_DIMENSION:
        raise ValueError("Maximum target dimension exceeds safety limit")

    target_width, target_height = target_dimensions(
        width, height, resolution, max_resolution
    )
    target_pixels = target_width * target_height
    if max(target_width, target_height) > MAX_TARGET_DIMENSION or target_pixels > MAX_TARGET_PIXELS:
        raise ValueError("Target dimensions exceed safety limit")
    if target_pixels * frames > MAX_PIXEL_FRAMES:
        raise ValueError("Pixel-frame workload exceeds safety limit")
    allocation_frames = min(frames, chunk_size)
    if target_pixels * allocation_frames * channels * bytes_per_channel > MAX_IN_MEMORY_BYTES:
        raise ValueError("Estimated tensor allocation exceeds safety limit")
    return target_width, target_height


def validate_tensor_workload(
    image: Any,
    *,
    resolution: int,
    max_resolution: int,
) -> tuple[int, int]:
    if not hasattr(image, "shape") or len(image.shape) != 4:
        raise ValueError("Input image tensor must have shape [frames, height, width, channels]")
    frames, height, width, channels = (int(value) for value in image.shape)
    element_size = int(image.element_size()) if hasattr(image, "element_size") else 4
    input_bytes = frames * height * width * channels * element_size
    if input_bytes > MAX_IN_MEMORY_BYTES:
        raise ValueError("Input tensor bytes exceed safety limit")
    return validate_media_workload(
        width=width,
        height=height,
        frames=frames,
        resolution=resolution,
        max_resolution=max_resolution,
        chunk_size=frames,
        input_bytes=None,
        channels=channels,
        bytes_per_channel=4,
    )


def validate_multi_gpu_materialization(
    *,
    target_width: int,
    target_height: int,
    assigned_frames: int,
    source_width: int,
    source_height: int,
    source_frames: int,
) -> None:
    """Reject full-result handoff jobs whose simultaneous copies exceed RAM budget."""
    values = (
        target_width,
        target_height,
        assigned_frames,
        source_width,
        source_height,
        source_frames,
    )
    if any(not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("Multi-GPU workload values must be positive integers")

    output_bytes = target_width * target_height * assigned_frames * 3 * 4
    source_bytes = source_width * source_height * source_frames * 3 * 4
    peak_bytes = output_bytes * MULTI_GPU_OUTPUT_COPY_FACTOR + source_bytes * 2
    if peak_bytes > MAX_IN_MEMORY_BYTES:
        raise ValueError("Multi-GPU result materialization exceeds safety limit")
