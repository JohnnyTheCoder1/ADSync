"""ADSync CLI — Typer-based entry point."""

from __future__ import annotations

import sys
import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from adsync import __version__
from adsync.config import SyncConfig
from adsync.compute import CudaBackendError
from adsync.logging import setup_logging
from adsync.media.output import OutputPublicationError, resolve_output_path, validate_output_path
from adsync.utils.subprocesses import FFmpegError

# Plain help and plain tracebacks: box-drawn panels are noise to a screen reader.
app = typer.Typer(
    name="adsync",
    help="Synchronize audio description tracks with video files.",
    add_completion=False,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
)
console = Console(emoji=False, highlight=False)

# Failures a user can act on; anything else is a bug and keeps its traceback.
_USER_ERRORS = (OutputPublicationError, CudaBackendError, FFmpegError, ValueError, OSError)


class Device(str, Enum):
    auto = "auto"
    cpu = "cpu"
    cuda = "cuda"


# ── Shared options ───────────────────────────────────────────────────────────


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"adsync {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", "-V", callback=_version_callback, is_eager=True),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """ADSync — Audio Description Synchronization."""
    from adsync.utils.subprocesses import check_dependencies

    try:
        check_dependencies()
    except FileNotFoundError as exc:
        console.print(f"Error: {exc}", markup=False)
        raise typer.Exit(2)

    setup_logging(verbose=verbose)


# ── sync ─────────────────────────────────────────────────────────────────────


@app.command()
def sync(
    video: Path = typer.Argument(..., help="Video file (e.g. episode.mkv)"),
    ad_audio: Path = typer.Argument(..., help="Audio description file (e.g. ad_track.m4a)"),
    output: Path = typer.Option(None, "-o", "--output", help="Output MKV path"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", envvar="ADSYNC_OUTPUT_DIR", help="Destination folder, including a shared/UNC folder; -o takes precedence"),
    report: Optional[Path] = typer.Option(None, "--report", help="Write JSON report"),
    keep_temp: bool = typer.Option(False, "--keep-temp"),
    debug_dir: Optional[Path] = typer.Option(None, "--debug-dir"),
    language: str = typer.Option("eng", "--language"),
    ad_title: str = typer.Option("Audio Description", "--ad-title"),
    ad_stream: Optional[int] = typer.Option(None, "--ad-stream", help="Audio stream index of the description when the AD file has several"),
    confidence_threshold: float = typer.Option(0.70, "--confidence-threshold"),
    max_stretch: float = typer.Option(0.01, "--max-stretch"),
    crossfade_ms: int = typer.Option(80, "--crossfade-ms"),
    analysis_sr: int = typer.Option(16000, "--analysis-sr"),
    mode: str = typer.Option("auto", "--mode", help="auto|offset|drift|piecewise|warp"),
    device: Device = typer.Option(Device.auto, "--device", envvar="ADSYNC_DEVICE", help="Correlation device: auto, cpu, cuda"),
    threads: Optional[int] = typer.Option(None, "--threads", min=1, envvar="ADSYNC_THREADS", help="CPU thread budget for this run"),
    offset_adjust: float = typer.Option(0.0, "--offset-adjust", help="Manual offset tweak in seconds (positive = push AD later)"),
    codec: str = typer.Option("libopus", "--codec", help="Audio codec for AD track (libopus, aac, etc.)"),
    bitrate: str = typer.Option("96k", "--bitrate", help="Bitrate for AD track (e.g. 96k, 128k)"),
    warp_lambda_jump: float = typer.Option(2.0, "--warp-lambda-jump", help="Warp DP jump penalty weight"),
    warp_lambda_curve: float = typer.Option(5.0, "--warp-lambda-curve", help="Warp DP curvature penalty weight"),
    warp_lambda_speech: float = typer.Option(0.3, "--warp-lambda-speech", help="Warp speech bonus weight"),
    warp_candidates: int = typer.Option(5, "--warp-candidates", help="Max offset candidates per analysis window"),
    warp_search_radius: Optional[float] = typer.Option(None, "--warp-search-radius", help="Per-window search radius in seconds around the detected offset (default: auto from fingerprint spans, duration gap + offset scatter)"),
    no_fingerprint: bool = typer.Option(False, "--no-fingerprint", help="Skip landmark fingerprinting (global offset-span detection)"),
    no_speed_detect: bool = typer.Option(False, "--no-speed-detect", help="Skip automatic PAL-style speed detection/correction"),
    no_fp_anchor: bool = typer.Option(False, "--no-fp-anchor", help="Never anchor alignment windows on fingerprint matches"),
    no_multiband: bool = typer.Option(False, "--no-multiband", help="Correlate full-band only (skip per-band scoring)"),
) -> None:
    """Full sync pipeline — produces synced MKV output."""
    _validate_inputs(video, ad_audio)

    output = resolve_output_path(video, output, output_dir)
    _validate_output(output, video, ad_audio)

    from adsync._pipeline import run_pipeline

    try:
        config = SyncConfig(
            device=device.value,
            threads=threads,
            analysis_sr=analysis_sr,
            confidence_threshold=confidence_threshold,
            max_stretch=max_stretch,
            crossfade_ms=crossfade_ms,
            ad_language=language,
            ad_title=ad_title,
            ad_stream=ad_stream,
            mode=mode,
            offset_adjust=offset_adjust,
            output_codec=codec,
            output_bitrate=bitrate,
            warp_lambda_jump=warp_lambda_jump,
            warp_lambda_curve=warp_lambda_curve,
            warp_lambda_speech=warp_lambda_speech,
            warp_max_candidates=warp_candidates,
            warp_search_radius=warp_search_radius,
            fingerprint=not no_fingerprint,
            speed_detect=not no_speed_detect,
            fp_anchor=not no_fp_anchor,
            multiband=not no_multiband,
        )
        result = run_pipeline(
            video_path=video,
            ad_path=ad_audio,
            output_path=output,
            config=config,
            report_path=report,
            debug_dir=debug_dir,
            keep_temp=keep_temp,
            mux=True,
        )
    except _USER_ERRORS as exc:
        console.print(f"Error: {exc}", markup=False)
        raise typer.Exit(2)

    if result.output_path is None:
        reasons = "; ".join(result.identity_check.get("reasons", []))
        console.print(f"No output written{': ' + reasons if reasons else '.'}", markup=False)
        raise typer.Exit(1)
    raise typer.Exit(0 if result.confidence >= config.confidence_threshold else 1)


# ── prep ─────────────────────────────────────────────────────────────────────


@app.command()
def prep(
    video: Path = typer.Argument(..., help="Source video (e.g. movie.mkv)"),
    output: Path = typer.Option(None, "-o", "--output", help="Output path (default: <name>.prepped.mkv)"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", envvar="ADSYNC_OUTPUT_DIR", help="Destination folder, including a shared/UNC folder; -o takes precedence"),
    language: str = typer.Option("eng", "--language", "-l", help="Audio language to keep"),
    audio_index: Optional[int] = typer.Option(None, "--audio-index", help="Keep this exact audio stream index (overrides --language)"),
    codec: str = typer.Option("libopus", "--codec", help="Encoder when downmixing (libopus ~4x faster than aac)"),
    bitrate: Optional[str] = typer.Option(None, "--bitrate", help="Bitrate when downmixing (default: 192k opus / 256k aac)"),
    no_limiter: bool = typer.Option(False, "--no-limiter", help="Skip the true-peak limiter after downmixing"),
) -> None:
    """Prep a video for syncing: keep one language's audio (stereo), drop the rest.

    Video and subtitles are always stream-copied. The kept audio is
    stream-copied too when it is already stereo/mono; multichannel tracks are
    downmixed with a dialog-forward formula and a true-peak limiter.
    """
    _validate_inputs(video)
    output = resolve_output_path(video, output, output_dir, suffix=".prepped.mkv")
    _validate_output(output, video)

    from adsync.media.prep import prep_video

    state = {"last": 0.0}

    def _print_progress(done: float, total: float, speed: float) -> None:
        # Plain, newline-terminated updates (~every 10 s) instead of a live
        # bar — legible in logs and pleasant with screen readers.
        import time as _time
        now = _time.monotonic()
        if now - state["last"] < 10.0 or not total or done <= 0:
            return
        state["last"] = now
        pct = min(100.0, 100.0 * done / total)
        eta = (total - done) / speed if speed > 0 else 0.0
        logging.getLogger("adsync").info(
            f"  prep {pct:3.0f}%  ({_mmss(done)} / {_mmss(total)})  "
            f"{speed:.0f}x realtime  eta {_mmss(eta)}"
        )

    try:
        result = prep_video(
            video, output,
            language=language,
            audio_index=audio_index,
            codec=codec,
            bitrate=bitrate,
            limiter=not no_limiter,
            on_progress=_print_progress,
        )
    except _USER_ERRORS as exc:
        console.print(f"Error: {exc}", markup=False)
        raise typer.Exit(2)

    console.print(
        f"Prepped: {result.output_path} ({result.elapsed_sec:.0f} s, audio={result.audio_codec})", markup=False,
    )


def _mmss(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# ── analyze ──────────────────────────────────────────────────────────────────


@app.command()
def analyze(
    video: Path = typer.Argument(..., help="Video file"),
    ad_audio: Path = typer.Argument(..., help="Audio description file"),
    report: Path = typer.Option("report.json", "--report"),
    mode: str = typer.Option("auto", "--mode"),
    device: Device = typer.Option(Device.auto, "--device", envvar="ADSYNC_DEVICE", help="Correlation device: auto, cpu, cuda"),
    threads: Optional[int] = typer.Option(None, "--threads", min=1, envvar="ADSYNC_THREADS", help="CPU thread budget for this run"),
    analysis_sr: int = typer.Option(16000, "--analysis-sr"),
    ad_stream: Optional[int] = typer.Option(None, "--ad-stream", help="Audio stream index of the description when the AD file has several"),
) -> None:
    """Run analysis only — no final mux."""
    _validate_inputs(video, ad_audio)

    _run_analysis(
        video_path=video,
        ad_path=ad_audio,
        output_path=None,
        settings=dict(analysis_sr=analysis_sr, mode=mode, device=device.value, threads=threads, ad_stream=ad_stream),
        report_path=report,
        debug_dir=None,
        keep_temp=False,
        mux=False,
    )


# ── debug ────────────────────────────────────────────────────────────────────


@app.command()
def debug(
    video: Path = typer.Argument(..., help="Video file"),
    ad_audio: Path = typer.Argument(..., help="Audio description file"),
    workdir: Path = typer.Option("debug_out", "--workdir"),
    mode: str = typer.Option("auto", "--mode"),
    device: Device = typer.Option(Device.auto, "--device", envvar="ADSYNC_DEVICE", help="Correlation device: auto, cpu, cuda"),
    threads: Optional[int] = typer.Option(None, "--threads", min=1, envvar="ADSYNC_THREADS", help="CPU thread budget for this run"),
    analysis_sr: int = typer.Option(16000, "--analysis-sr"),
    ad_stream: Optional[int] = typer.Option(None, "--ad-stream", help="Audio stream index of the description when the AD file has several"),
) -> None:
    """Analysis + dump intermediates (WAVs, plots, anchors, segment maps)."""
    _validate_inputs(video, ad_audio)

    _run_analysis(
        video_path=video,
        ad_path=ad_audio,
        output_path=None,
        settings=dict(analysis_sr=analysis_sr, mode=mode, device=device.value, threads=threads, ad_stream=ad_stream),
        report_path=workdir / "report.json",
        debug_dir=workdir,
        keep_temp=True,
        mux=False,
    )


# ── mux ──────────────────────────────────────────────────────────────────────


@app.command()
def mux(
    video: Path = typer.Argument(..., help="Video file"),
    ad_audio: Path = typer.Argument(..., help="Already-synced AD audio file"),
    output: Path = typer.Option(None, "-o", "--output"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", envvar="ADSYNC_OUTPUT_DIR", help="Destination folder, including a shared/UNC folder; -o takes precedence"),
    language: str = typer.Option("eng", "--language"),
    ad_title: str = typer.Option("Audio Description", "--ad-title"),
) -> None:
    """Mux a pre-synced AD track into the video container."""
    _validate_inputs(video, ad_audio)

    output = resolve_output_path(video, output, output_dir)
    _validate_output(output, video, ad_audio)

    from adsync.media.mux import mux_ad_file

    try:
        mux_ad_file(video, ad_audio, output, language=language, title=ad_title)
    except _USER_ERRORS as exc:
        console.print(f"Error: {exc}", markup=False)
        raise typer.Exit(2)
    console.print(f"Muxed: {output}", markup=False)


# ── helpers ──────────────────────────────────────────────────────────────────


@app.command()
def devices() -> None:
    """Inspect CPU/RAM and verify CUDA with an actual FFT and normalization."""
    from adsync import _native
    from adsync.hardware import detect_hardware
    profile = detect_hardware()
    gib = 1024 ** 3
    console.print(f"CPU: {profile.physical_cpus} physical cores, {profile.usable_cpus} usable logical CPUs", markup=False)
    console.print("Rust CPU acceleration: " + ("enabled" if _native.kernels else "off"))
    console.print(f"RAM: {profile.available_memory_bytes / gib:.1f} GiB available / {profile.total_memory_bytes / gib:.1f} GiB total", markup=False)
    if profile.cuda_available:
        console.print(f"GPU: {profile.gpu_name}", markup=False)
        if profile.gpu_free_bytes is not None:
            console.print(f"VRAM: {profile.gpu_free_bytes / gib:.1f} GiB free", markup=False)
        console.print("CUDA float64 FFT and normalization check passed.")
    else:
        console.print(f"CUDA unavailable: {profile.cuda_error}", markup=False)
        console.print("CPU processing is available.")


def _run_analysis(*, settings, **kwargs):
    from adsync._pipeline import run_pipeline
    try:
        config = SyncConfig(**settings)
        result = run_pipeline(config=config, **kwargs)
    except _USER_ERRORS as exc:
        console.print(f"Error: {exc}", markup=False)
        raise typer.Exit(2)
    if result.identity_check.get("status") == "fail":
        raise typer.Exit(1)
    raise typer.Exit(0 if result.confidence >= config.confidence_threshold else 1)


def _validate_output(output: Path, *inputs: Path) -> None:
    try:
        validate_output_path(output, inputs)
    except ValueError as exc:
        console.print(f"Error: {exc}", markup=False)
        raise typer.Exit(2)


def _validate_inputs(*paths: Path) -> None:
    for p in paths:
        if not p.exists():
            console.print(f"Error: File not found: {p}", markup=False)
            raise typer.Exit(2)


from adsync.batch.cli import season
app.command()(season)


if __name__ == "__main__":
    app()
