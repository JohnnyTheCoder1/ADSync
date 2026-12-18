"""Refine uncertain edit boundaries with independent short waveform windows."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from adsync.align.fingerprint import _terminal_waveform_support
from adsync.models import WarpPoint

log = logging.getLogger("adsync")


@dataclass(frozen=True)
class Insertion:
    ad_start: float
    ad_end: float
    video_time: float
    score: float


def locate_insertions(path: list[WarpPoint], y_vid, y_ad, sr, *, threshold=2.0) -> list[Insertion]:
    """Confirm AD-only spans before overlapping match windows can disqualify an entire scene."""
    from adsync.align.warp_fit import _SYNTH_CONF

    measured = [p for p in path if p.confidence > _SYNTH_CONF]
    found = []
    for i, left in enumerate(measured[:-1]):
        if found and left.source_time < found[-1].ad_end:
            continue
        right = measured[i + 1]
        before = left.target_time - left.source_time
        if before - (right.target_time - right.source_time) <= threshold:
            continue
        # 3 AM. Previously on ADSync, the recap matched the scene it was recapping.
        j = i + 1
        while j < len(measured) and measured[j].target_time < left.target_time - 8:
            j += 1
        if j == len(measured):
            continue
        right = measured[j]
        after = right.target_time - right.source_time
        if before - after <= threshold or right.target_time - left.target_time > 20:
            continue
        match = _insertion_boundary(y_vid, y_ad, sr, left, right, before, after)
        if (match and match.ad_end - match.ad_start > threshold
                and (not found or match.ad_start > found[-1].ad_end)):
            found.append(match)
    return found


def _insertion_boundary(video, ad, sr, left, right, before, after) -> Insertion | None:
    from adsync.quality import waveform_correlation

    lo = round((min(left.target_time, right.target_time) - 2) * sr)
    hi = round((max(left.target_time, right.target_time) + 2) * sr)
    guard = round(.1 * sr)
    if lo < 2 * sr + guard or hi + 2 * sr + guard > len(video):
        return None

    aligned = [video[lo:hi]]
    shifts = []
    for offset, start in ((before, lo - 2 * sr), (after, hi)):
        shift = round(offset * sr)
        a, b = start - guard, start + 2 * sr + guard
        if a - shift < 0 or b - shift > len(ad):
            return None
        evidence = waveform_correlation(video[a:b], ad[a - shift:b - shift], sr, guard_sec=.1)
        if evidence["status"] != "strong" or evidence["score"] < .5:
            return None
        shift += round(evidence["lag_sec"] * sr)
        if lo - shift < 0 or hi - shift > len(ad):
            return None
        aligned.append(ad[lo - shift:hi - shift])
        shifts.append(shift)

    # Find the switch between the two placements using normalized 10 ms blocks.
    block = max(1, round(sr * .01))
    frames = np.asarray(aligned, dtype=np.float64)[:, :(hi - lo) // block * block].reshape(3, -1, block)
    frames -= frames.mean(axis=2, keepdims=True)
    frames /= np.maximum(np.linalg.norm(frames, axis=2, keepdims=True), 1e-6)
    a, b = np.einsum("ij,kij->ki", frames[0], frames[1:])
    split = int(np.argmax(np.cumsum(a - b))) + 1
    if split < 50 or split + 50 > len(a):
        return None
    pre, post = slice(split - 50, split), slice(split, split + 50)
    score = float(min(a[pre].mean(), b[post].mean()))
    if score < .5 or max(b[pre].mean(), a[post].mean()) > score - .3:
        return None
    cut = lo + split * block
    if score > .8:
        # A partial block of recap audio can click at the join. Compare the two fits sample by sample.
        center = split * block
        x, first, second = (part[center - block:center + block].astype(np.float64) for part in aligned)
        errors = []
        for signal, side in ((first, slice(None, block)), (second, slice(block, None))):
            gain = np.dot(x[side], signal[side]) / max(np.dot(signal[side], signal[side]), 1e-12)
            errors.append((x - gain * signal) ** 2)
        cut += int(np.argmin(np.r_[0., np.cumsum(errors[0] - errors[1])])) - block
    return Insertion((cut - shifts[0]) / sr, (cut - shifts[1]) / sr, cut / sr, score)


def refine_warp_boundaries(warp_fns, segment_ranges, warp_path, y_vid, y_ad, sr) -> list[dict]:
    """Measure both sides of each cut; mutate ranges and report points together.

    Windowed correlation and ten-second fingerprint votes can put a jump too
    early inside a quiet gap. A bounded local search compares both fitted
    hypotheses using two disjoint waveform subwindows. The midpoint between
    last-left and first-right support is explicit uncertainty, not a claimed
    sample-exact cut. Unsupported boundaries remain unchanged and reviewable.
    """
    diagnostics = []
    for index in range(len(segment_ranges) - 1):
        left_fn, right_fn = warp_fns[index:index + 2]
        left_start, boundary = segment_ranges[index]
        right_start, right_end = segment_ranges[index + 1]
        if abs(right_start - boundary) > 1e-5:
            continue
        jump = float(right_fn(boundary) - left_fn(boundary))
        if abs(jump) < .25:
            continue
        low = max(left_start, boundary - 30)
        high = min(right_end - 1, boundary + 30)
        left_support, right_support = [], []
        for start in np.arange(np.ceil(low), np.floor(high) + .1, 1):
            scores = []
            for fn in (left_fn, right_fn):
                offset = float(fn(start + .5) - start - .5)
                scores.append(_terminal_waveform_support(y_vid, y_ad, sr, start, start + 1, offset))
            a, b = scores
            # Ambiguous repeated music cannot pick a boundary. One hypothesis
            # must be clearly supported and beat the other at the same time.
            if a is not None and (b is None or a > b + .15):
                left_support.append((float(start), float(a)))
            if b is not None and (a is None or b > a + .15):
                right_support.append((float(start), float(b)))
        record = {"original_boundary_sec": boundary, "jump_sec": jump,
                  "left_support": left_support, "right_support": right_support,
                  "status": "unresolved"}
        diagnostics.append(record)
        if len(left_support) < 2 or len(right_support) < 2:
            continue
        last_left = max(t for t, _ in left_support) + 1
        first_right = min(t for t, _ in right_support)
        if first_right < last_left - .01 or first_right - last_left > 30:
            continue
        refined = (last_left + first_right) / 2
        if not left_start < refined < right_end:
            continue
        # PCHIP extrapolation is not trustworthy far outside its last knot.
        # Extend with the measured local slope, preserving every existing knot.
        updated_functions = {}
        for slot, endpoint, after in ((index, refined, True), (index + 1, refined, False)):
            fn = warp_fns[slot]
            if (after and endpoint > fn.x[-1]) or (not after and endpoint < fn.x[0]):
                edge = fn.x[-1] if after else fn.x[0]
                slope = float(fn.derivative()(edge))
                if not .5 <= slope <= 2:
                    break
                target = float(fn(edge)) + (endpoint - edge) * slope
                xs, ys = fn.x.copy(), fn(fn.x)
                xs = np.r_[xs, endpoint] if after else np.r_[endpoint, xs]
                ys = np.r_[ys, target] if after else np.r_[target, ys]
                updated_functions[slot] = PchipInterpolator(xs, ys)
        else:
            for slot, fn in updated_functions.items():
                warp_fns[slot] = fn
            segment_ranges[index] = (left_start, refined)
            segment_ranges[index + 1] = (refined, right_end)
            for attr in ("points", "anchor_points"):
                revised = []
                for point in getattr(warp_path, attr):
                    if min(boundary, refined) <= point.source_time <= max(boundary, refined):
                        fn = warp_fns[index if point.source_time < refined else index + 1]
                        point = point.model_copy(update={"target_time": float(fn(point.source_time))})
                    revised.append(point)
                setattr(warp_path, attr, revised)
            record.update(status="refined", boundary_sec=refined,
                          bracket_sec=[last_left, first_right], uncertainty_sec=first_right - last_left)
            log.info("Refined edit boundary %.2f -> %.2f s (independent bracket %.2f–%.2f s)",
                     boundary, refined, last_left, first_right)
    return diagnostics
