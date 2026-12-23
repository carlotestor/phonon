#!/usr/bin/env python3
"""Time Metal Parakeet's last pass of a dictation, replayed through `pa serve` in real time as stream_asr.py drives it.

Usage: python3 bench/asr_release.py [--reps N]   (macOS, after ./scripts/build-engine.sh; quit Phonon first)
"""

from __future__ import annotations

import argparse
import array
import glob
import json
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PA = ROOT / "target/engine/pa"
TRIM, PREWARM, FOLLOW = 0xFFFFFFFD, 0xFFFFFFFC, 0xFFFFFFFB
ROUND = 6400  # a pass every 0.4 s
SPEECH = (
    "Phonon is testing how quickly it can finish a dictation after the key is released. While you speak, it "
    "transcribes the whole recording again every four tenths of a second, so most of the work is already done by "
    "the time you let go. This clip is long enough to cover short notes, ordinary messages, and a longer paragraph "
    "that goes past the ten second mark. Past that point the last pass starts in the middle of the recording, so it "
    "used to decode ten seconds of speech again just to keep the final two. Now it carries on from where it was."
)


def find_model() -> str:
    if os.environ.get("PA_MODEL"):
        return os.environ["PA_MODEL"]
    pat = "~/Library/Application Support/Phonon/converted-models/*parakeet*/model.safetensors"
    hits = sorted(glob.glob(os.path.expanduser(pat)), key=os.path.getmtime)
    if not hits:
        sys.exit("No converted Parakeet model found; launch Phonon once, or set PA_MODEL.")
    return hits[-1]


def speech() -> array.array:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["say", "-o", f"{d}/s.aiff", SPEECH], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", f"{d}/s.aiff", f"{d}/s.wav"], check=True)
        with wave.open(f"{d}/s.wav") as w:
            return array.array("f", (v / 32768.0 for v in array.array("h", w.readframes(w.getnframes()))))


class Helper:
    def __init__(self, model: str, decode: str | None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("PA_")}
        env["PA_DIR"] = str(ROOT / "target/engine/asr")
        if decode:
            env["PA_DECODE"] = decode
        self.p = subprocess.Popen([PA, model, "serve", "8200"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)

    def read(self, n: int) -> bytes:
        b = self.p.stdout.read(n)
        if len(b) != n:
            sys.exit("pa stopped unexpectedly")
        return b

    def op(self, code: int) -> None:
        self.p.stdin.write(struct.pack("<I", code))
        self.p.stdin.flush()
        self.read(4)

    def follow(self, last: int, shift: int) -> None:
        self.p.stdin.write(struct.pack("<2Ii", FOLLOW, last, shift))

    def run(self, x: array.array) -> tuple[float, float, list[int]]:
        """Milliseconds seen by the caller, decode milliseconds, tokens."""
        msg = struct.pack("<I", len(x) | 0x80000000) + x.tobytes()
        t = time.perf_counter()
        self.p.stdin.write(msg)
        self.p.stdin.flush()
        hdr = struct.unpack("<I", self.read(4))[0]
        if hdr == 0xFFFFFFFF:
            sys.exit("pa could not decode a window")
        n = hdr & 0x3FFFFFFF
        rows = struct.unpack(f"<{6 * n}I", self.read(24 * n))
        _enc, dec, _wall = struct.unpack("<3f", self.read(12))
        self.read(16 * struct.unpack("<I", self.read(4))[0] + 8)
        return (time.perf_counter() - t) * 1e3, dec, [r[0] for r in zip(*[iter(rows)] * 6)]

    def close(self) -> None:
        self.p.stdin.write(struct.pack("<I", 0))
        self.p.stdin.flush()
        self.p.wait(10)


def dictate(h: Helper, x: array.array) -> tuple[float, float, list[list[int]]]:
    """One dictation: a pass every 0.4 s, then the key release 0.2 s after the last one."""
    h.op(TRIM)  # nothing carried over from the previous repetition
    h.op(PREWARM)
    toks, end, start = [], 2 * ROUND, time.perf_counter()
    while end + ROUND // 2 <= len(x):
        time.sleep(max(0.0, start + end / 16000 - time.perf_counter()))
        toks.append(h.run(x[:end])[2])
        end += ROUND
    last = end - ROUND
    a = max(0, last - 10 * 16000)  # 2 s of overlap and 8 s of context before it
    time.sleep(max(0.0, start + (last + ROUND // 2) / 16000 - time.perf_counter()))
    if a:
        h.follow(last, a)
    ms, dec, t = h.run(x[a : last + ROUND // 2])
    return ms, dec, [*toks, t]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    reps = ap.parse_args().reps
    if not PA.exists():
        sys.exit("Run ./scripts/build-engine.sh first.")
    model, x = find_model(), speech()
    vocab = json.loads(Path(model).with_name("config.json").read_text())["joint"]["vocabulary"]
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=False, capture_output=True, text=True).stdout.strip()
    print(f"{chip}: median of {reps} dictations, last pass after the key is released")
    print(f"{'dictation':>10s} {'GPU decode':>12s} {'automatic':>12s} {'change':>8s}   decode only      text")
    for s in (3, 5, 8, 10, 12, 15, 20):
        if len(x) < s * 16000:
            break
        clip = x[: s * 16000]
        got = {}
        for mode in ("gpu", None):
            h = Helper(model, mode)
            dictate(h, clip[: 3 * 16000])  # warm up
            got[mode] = [dictate(h, clip) for _ in range(reps)]
            h.close()
        g, c = (statistics.median(r[0] for r in got[m]) for m in ("gpu", None))
        gd, cd = (statistics.median(r[1] for r in got[m]) for m in ("gpu", None))
        same = "same" if got["gpu"][0][2] == got[None][0][2] else "DIFFERS"
        print(f"{s:8d} s {g:9.2f} ms {c:9.2f} ms {100 * (c / g - 1):+7.0f}%   {gd:5.2f} -> {cd:5.2f} ms  {same}", flush=True)
        if same != "same":
            for name, m in (("GPU", "gpu"), ("automatic", None)):
                print(f"{'':12s}{name}: ...{''.join(vocab[i] for i in got[m][0][2][-1]).replace(chr(0x2581), ' ')[-90:]}")


if __name__ == "__main__":
    main()
