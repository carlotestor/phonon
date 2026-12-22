#!/usr/bin/env python3
"""Find the fastest Neural Engine encoder graph on this Mac and compare it with Metal (stdlib only).

Usage: python3 bench/ane_sweep.py [--smoke]   (after ./scripts/build-engine.sh; the report is also in /tmp/ane_sweep.txt)
"""

from __future__ import annotations

import array
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PA = ROOT / "target/engine/pa"
WORK = Path("/tmp/ane_sweep")
SMOKE = "--smoke" in sys.argv
REPS = 2 if SMOKE else 25
SPEECH = (
    "Phonon is testing its Apple Neural Engine speech recognition pipeline on a fifteen second sample clip. "
    "Comparing the custom Metal GPU encoder against Core ML on the Neural Engine lets us measure real world latency, "
    "throughput, and output parity across a full bucket without padding overhead. After this run finishes we can "
    "compare both the encoder tensors and the decoded tokens side by side."
)
log_file = None


def say(s: str = "") -> None:
    print(s, flush=True)
    log_file.write(s + "\n")
    log_file.flush()


def find_model() -> str:
    if os.environ.get("PA_MODEL"):
        return os.environ["PA_MODEL"]
    pat = "~/Library/Application Support/Phonon/converted-models/*parakeet*/model.safetensors"
    hits = sorted(glob.glob(os.path.expanduser(pat)), key=os.path.getmtime)
    if not hits:
        sys.exit("No converted Parakeet model found; launch Phonon once, or set PA_MODEL.")
    return hits[-1]


def save_npy(path: Path, x: array.array) -> None:
    h = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({len(x)},), }}"
    h += " " * ((64 - (10 + len(h) + 1) % 64) % 64) + "\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(h)) + h.encode() + x.tobytes())


def read_wav(path: Path) -> array.array:
    with wave.open(str(path)) as w:
        return array.array("f", (v / 32768.0 for v in array.array("h", w.readframes(w.getnframes()))))


def make_clips() -> dict[str, Path]:
    short = read_wav(ROOT / "assets/startup.wav")
    out = {"1.2": WORK / "c1.npy"}
    save_npy(out["1.2"], short)
    if SMOKE:
        return out
    subprocess.run(["say", "-o", WORK / "s.aiff", SPEECH], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", WORK / "s.aiff", WORK / "s.wav"], check=True)
    x = read_wav(WORK / "s.wav")
    x.extend([0.0] * max(0, 240000 - len(x)))
    for name, n in (("3.0", 48000), ("5.0", 80000), ("8.0", 128000), ("10.4", 166400), ("15.0", 240000)):
        out[name] = WORK / f"c{name}.npy"
        save_npy(out[name], x[:n])
    return out


class Bench:
    def __init__(self, model: str):
        self.model = model
        self.before = set(glob.glob(glob.escape(model) + ".ane.*"))
        cfg = json.loads((Path(model).parent / "config.json").read_text())
        self.vocab = cfg["joint"]["vocabulary"]
        self.failed: dict[str, str] = {}

    def clean(self) -> None:
        """Remove only the compiled models this run created."""
        for p in set(glob.glob(glob.escape(self.model) + ".ane.*")) - self.before:
            shutil.rmtree(p, ignore_errors=True)

    def run(self, clip: Path, reps: int = REPS, keep: bool = False, **env: str) -> dict | None:
        out = WORK / "out.npy"
        e = {k: v for k, v in os.environ.items() if not k.startswith("PA_")}
        e.update(PA_DIR=str(ROOT / "target/engine/asr"), **env)
        p = subprocess.run([PA, self.model, clip, out, str(reps)], env=e, capture_output=True, text=True)
        if not keep:
            self.clean()
        m = re.search(r"encoder (\w+) min ([\d.]+) ms, decode (\w+) min ([\d.]+) ms.*wall min ([\d.]+) ms", p.stdout)
        want = "ANE" if env.get("PA_ANE") == "1" else "GPU"
        if p.returncode or not m or m[1] != want:
            why = (p.stderr.strip().splitlines() or ["no output"])[-1]
            return {"error": why[:160]}
        tok = json.loads((WORK / "out.tok.json").read_text())["tokens"]
        return {"enc": float(m[2]), "dec": float(m[4]), "wall": float(m[5]), "tok": tok, "out": p.stdout,
                "text": "".join(self.vocab[i] for i in tok).replace("\u2581", " ").strip()}

    def ane(self, clip: Path, opts: str, bucket: int, **kw) -> dict:
        return self.run(clip, PA_ANE="1", PA_ANE_WEIGHTS="a8w8", PA_ANE_X=opts, PA_ANE_BUCKETS=str(bucket), **kw)


def row(name: str, r: dict, ref: dict | None = None) -> None:
    if "error" in r:
        say(f"  {name:34s} FAILED: {r['error']}")
        return
    same = "" if ref is None or "error" in ref else ("  same text" if r["tok"] == ref["tok"] else "  TEXT DIFFERS")
    say(f"  {name:34s} encoder {r['enc']:7.2f}  decode {r['dec']:6.2f}  total {r['wall']:7.2f} ms{same}")


def main() -> None:
    global log_file
    WORK.mkdir(exist_ok=True)
    log_file = open("/tmp/ane_sweep.txt", "w")
    if not PA.exists():
        sys.exit("Run ./scripts/build-engine.sh first.")
    t0 = time.time()
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    osv = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
    say(f"{chip}, macOS {osv}")
    b, clips = Bench(find_model()), make_clips()
    main_len, main_b = ("1.2", 32) if SMOKE else ("10.4", 136)
    c = clips[main_len]

    say(f"\n1. Decoder on the {main_len} s clip, encoder on the GPU")
    gpu = b.run(c, PA_ANE="0", PA_DECODE="gpu")
    row("GPU decode (today)", gpu)
    row("CPU decode, nothing cached", b.run(c, PA_ANE="0", PA_DECODE="cpu"), gpu)
    row("CPU decode, all states cached", b.run(c, PA_ANE="0", PA_DECODE="cpu", PA_DECODE_WARM="1"), gpu)

    say(f"\n2. Encoder options on the {main_len} s clip, bucket {main_b}, CPU decode")
    results: dict[str, dict] = {}

    def trial(opts: str) -> float:
        if opts not in results:
            results[opts] = b.ane(c, opts, main_b)
            row(opts or "a8w8 (PR #90 now)", results[opts], gpu)
        return results[opts].get("enc", float("inf"))

    best = ""
    stages = [["res16", "w4,res16"], ["wavecat"], ["nomask"]] if SMOKE else [
        ["res16", "out16", "w4", "w4,res16", "w4,out16"], ["wave", "wavecat"], ["nomask"], ["fold4"]]
    trial(best)
    for stage in stages:
        cand = {",".join(x for x in (best, o) if x): o for o in stage}
        for k in cand:
            trial(k)
        k = min(cand, key=trial)
        if trial(k) < 0.99 * trial(best):
            best = k
    say(f"  best: {best or 'a8w8 unchanged'}")

    if not SMOKE:
        say("\n3. Best graph against the GPU by clip length (both with CPU decode, nothing cached)")
        for name, buckets in (("1.2", (32,)), ("5.0", (64, 72)), ("8.0", (104, 128)), ("10.4", (136, 144, 160)), ("15.0", (192,))):
            g = b.run(clips[name], PA_ANE="0", PA_DECODE="cpu")
            row(f"{name:>4s} s GPU", g)
            for k in buckets:
                row(f"{name:>4s} s ANE bucket {k}", b.ane(clips[name], best, k), g)

        say("\n4. The same 10.4 s clip while another process keeps the GPU busy")
        e = dict(os.environ, PA_DIR=str(ROOT / "target/engine/asr"), PA_ANE="0")
        for name, fn in (("GPU, GPU decode (today)", lambda: b.run(c, PA_ANE="0", PA_DECODE="gpu")),
                         ("GPU, CPU decode", lambda: b.run(c, PA_ANE="0", PA_DECODE="cpu")),
                         ("ANE, CPU decode", lambda: b.ane(c, best, 136, keep=True))):
            if name.startswith("ANE"):
                b.ane(c, best, 136, reps=1, keep=True)  # compile before the load starts
            load = subprocess.Popen([PA, b.model, clips["15.0"], WORK / "load.npy", "100000"], env=e,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(3)
            try:
                row(name, fn(), gpu)
            finally:
                load.kill()
                load.wait()

        plan = b.ane(c, best, 136, reps=2, PA_ANE_PLAN="1").get("out", "")
        off = [ln for ln in plan.splitlines() if "plan:" in ln and "plan: ANE" not in ln]
        say("\n5. Steps not on the Neural Engine: " + ("; ".join(off) if off else "none"))
    b.clean()
    say("\nText heard")
    say(f"  GPU: {gpu.get('text')}")
    for k in dict.fromkeys(["", best]):
        say(f"  ANE {k or 'a8w8'}: {results[k].get('text', results[k].get('error'))}")
    say(f"\nDone in {time.time() - t0:.0f} s. Report: /tmp/ane_sweep.txt")


if __name__ == "__main__":
    main()
