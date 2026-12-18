"""Compare CPU rendering or fingerprinting in fresh Python processes using generated audio."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def measure(args):
    import numpy as np
    import psutil
    from scipy.interpolate import PchipInterpolator

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from adsync import _native
    from adsync.align.fingerprint import _landmarks
    from adsync.hardware import thread_budget
    from adsync.rebuild.warp_render import render_from_warp

    if args.worker == "rust" and _native.kernels is None:
        raise SystemExit("Install the extension with python -m pip install ./native first.")

    rng = np.random.default_rng(42)
    if args.operation == "fingerprint":
        audio = rng.standard_normal(args.seconds * 16000, dtype=np.float32)
        _landmarks(audio[:16000], 16000)

        def run():
            return _landmarks(audio, 16000)
    else:
        audio = rng.standard_normal((args.seconds * 48000, args.channels), dtype=np.float32).T
        audio *= .1
        x = np.linspace(0, args.seconds, 101)
        warp = PchipInterpolator(x, x + .012 * np.sin(.1 * x))

        def run():
            return (render_from_warp(audio, 48000, [warp], [(0., args.seconds)], args.seconds),)

    timings = []
    with thread_budget(args.threads):
        for _ in range(args.runs):
            start = time.perf_counter()
            result = run()
            timings.append(time.perf_counter() - start)
            digest = hashlib.sha256()
            for array in result:
                digest.update(memoryview(array).cast("B"))
            del array, result
    if sys.platform == "win32":
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"median": statistics.median(timings), "peak_mib": peak / 2**20, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=("render", "fingerprint"), default="render")
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--channels", type=int, default=2, help="Render channels, ignored for fingerprinting")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--worker", choices=("numpy", "rust"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.runs, args.seconds, args.channels, args.threads) < 1:
        parser.error("Counts and duration must be positive")
    if args.worker:
        print(json.dumps(measure(args)))
        return

    results = []
    for backend in ("numpy", "rust"):
        env = dict(os.environ, ADSYNC_NATIVE="1" if backend == "rust" else "0")
        command = [sys.executable, __file__, *sys.argv[1:], "--worker", backend]
        child = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True)
        if child.returncode:
            raise SystemExit(child.returncode)
        row = json.loads(child.stdout)
        results.append(row)
        print(f"{time.strftime('%H:%M:%S')} {backend} {args.operation}, median {row['median']:.3f} s, "
              f"peak process memory {row['peak_mib']:.0f} MiB", flush=True)
    before, after = results
    if before["sha256"] != after["sha256"]:
        raise SystemExit("Output hashes differ. Check the numerical tests before comparing speed.")
    print(f"{time.strftime('%H:%M:%S')} Identical output, {before['median'] / after['median']:.2f}x speedup")


if __name__ == "__main__":
    main()
