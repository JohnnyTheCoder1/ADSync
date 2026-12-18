"""Stitch retimed segments with crossfades and silence fills."""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from adsync.models import SegmentMap
from adsync.rebuild.retime import retime_segment
from adsync.utils.mathx import EDGE_FADE_MS, fade_edges

log = logging.getLogger("adsync")


def stitch_segments(
    y: NDArray[np.floating],
    sr: int,
    segments: list[SegmentMap],
    video_duration: float,
    *,
    crossfade_ms: int = 80,
) -> NDArray[np.float32]:
    """Build the final synced AD waveform from segments with crossfades.

    Inserts silence for gaps, crossfades joins, and clamps the peak.  Accepts
    1-D (mono) or 2-D (channels, samples) input and returns the same layout.
    An empty map yields silence for the video duration. Render into the final
    track, saving only the previous audio needed for each crossfade.
    """
    crossfade_samples = int(crossfade_ms * sr / 1000)
    output_len = int(video_duration * sr)
    output_shape = (y.shape[0], output_len) if y.ndim == 2 else (output_len,)
    output = np.zeros(output_shape, dtype=np.float32)
    if not segments or output_len == 0:
        return output

    # Keep the furthest occupied endpoint, including the tail of a longer
    # segment that surrounds a shorter one. Tracking only the last segment
    # can otherwise mix an older tail at full volume beneath a later segment.
    placed_end = 0
    for seg in sorted(segments, key=lambda s: s.dst_start):
        # Round both ends from absolute times so touching segments share a sample boundary.
        mapped_end = seg.dst_start + (seg.src_end - seg.src_start) * seg.stretch
        dst_start = max(0, round(seg.dst_start * sr))
        end = min(output_len, round(mapped_end * sr))
        if end <= dst_start:
            continue

        overlap = placed_end - dst_start
        xf_len = min(crossfade_samples, max(0, overlap), end - dst_start)
        chunk = output[..., dst_start:end]
        previous = chunk[..., :xf_len].copy() if xf_len else None
        retime_segment(y, sr, seg, out_start=dst_start, length=end - dst_start, out=chunk)
        chunk -= chunk.mean(axis=-1, keepdims=True).astype(np.float32)

        if previous is not None:
            chunk[..., :xf_len] *= np.linspace(0.0, 1.0, xf_len, dtype=np.float32)
            chunk[..., :xf_len] += previous * np.linspace(1.0, 0.0, xf_len, dtype=np.float32)
        elif overlap < 0:
            # Silence before this segment: fade out what precedes it and fade this one in.
            fade = int(EDGE_FADE_MS * sr / 1000)
            fade_edges(output, max(0, placed_end - fade), placed_end, sr, head=False, tail=True)
            fade_edges(chunk, 0, chunk.shape[-1], sr, head=True, tail=False)

        placed_end = max(placed_end, end)

    if 0 < placed_end < output_len:
        fade = int(EDGE_FADE_MS * sr / 1000)
        fade_edges(output, max(0, placed_end - fade), placed_end, sr, head=False, tail=True)

    peak = max(float(output.max()), -float(output.min()))
    if peak > 0.99:
        output *= np.float32(0.99 / peak)
        log.debug("Normalized output peak from %.3f to 0.99", peak)

    return output
