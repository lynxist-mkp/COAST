from __future__ import annotations

from collections.abc import Sequence


def evenly_spaced_indices(start: int, end: int, count: int) -> list[int]:
    if count <= 1 or start == end:
        return [start] * max(1, count)
    step = (end - start) / (count - 1)
    return [max(start, min(end, int(round(start + step * idx)))) for idx in range(count)]


def pad_positions(positions: Sequence[int], target_len: int) -> list[int]:
    if not positions:
        return []
    if len(positions) >= target_len:
        return [int(pos) for pos in positions]
    missing = target_len - len(positions)
    left = missing // 2
    right = missing - left
    return [int(positions[0])] * left + [int(pos) for pos in positions] + [int(positions[-1])] * right


def select_sampled_positions(frame_count: int, stride: int, max_frames: int) -> list[int]:
    if frame_count <= 0:
        return []
    effective_stride = max(1, int(stride))
    positions = list(range(0, frame_count, effective_stride))
    if max_frames > 0 and len(positions) > max_frames:
        step = len(positions) / max_frames
        positions = [positions[int(i * step)] for i in range(max_frames)]
    return positions


def build_mosaic_groups(
    sampled_positions: Sequence[int],
    mosaic_size: int,
    mode: str,
    total_frames: int,
    mosaic_radius: int,
) -> list[tuple[int, list[int]]]:
    positions = [int(pos) for pos in sampled_positions]
    if mosaic_size <= 1:
        return [(pos, [pos]) for pos in positions]
    if not positions:
        return []
    if mode == "center":
        groups: list[tuple[int, list[int]]] = []
        for pos in positions:
            start = max(0, pos - mosaic_radius)
            end = min(total_frames - 1, pos + mosaic_radius)
            groups.append((pos, evenly_spaced_indices(start, end, mosaic_size)))
        return groups
    if len(positions) < mosaic_size:
        window = pad_positions(positions, mosaic_size)
        return [(window[(mosaic_size - 1) // 2], window)]
    center_offset = (mosaic_size - 1) // 2
    return [
        (positions[start + center_offset], positions[start : start + mosaic_size])
        for start in range(0, len(positions) - mosaic_size + 1)
    ]


__all__ = ["build_mosaic_groups", "evenly_spaced_indices", "pad_positions", "select_sampled_positions"]
