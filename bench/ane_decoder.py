#!/usr/bin/env python3
"""Time the block TDT decoder on the Neural Engine against the GPU and CPU decoders (stdlib only).

Usage: python3 bench/ane_decoder.py   (after ./scripts/build-engine.sh; the report is also in /tmp/ane_decoder.txt)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import ane_sweep as sw

GRAPH = "wave,res16"


def line(name: str, r: dict, ref: dict | None = None) -> None:
    sw.row(name, r, ref)
    m = re.search(r"(\d+) calls, last pass ([\d.]+) ms in calls, (\d+) proposals used, (\d+) corrected", r.get("out", ""))
    if m:
        calls, ms = int(m[1]), float(m[2])
        sw.say(f"  {'':34s} {calls} calls, {ms / max(calls, 1):.2f} ms each, {m[3]} guesses used, {m[4]} corrected")


def main() -> None:
    sw.WORK.mkdir(exist_ok=True)
    sw.log_file = open("/tmp/ane_decoder.txt", "w")
    if not sw.PA.exists():
        sys.exit("Run ./scripts/build-engine.sh first.")
    t0 = time.time()
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    osv = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
    sw.say(f"{chip}, macOS {osv}")
    b, clips = sw.Bench(sw.find_model()), sw.make_clips()
    c = clips["10.4"]

    def gpu_enc(clip, dec: str, cfg: str = "", **kw) -> dict:
        return b.run(clip, PA_ANE="0", PA_DECODE=dec, **({"PA_ANE_DEC": cfg} if cfg else {}), **kw)

    def ane_enc(clip, bucket: int, dec: str, cfg: str = "", **kw) -> dict:
        return b.ane(clip, GRAPH, bucket, PA_DECODE=dec, **({"PA_ANE_DEC": cfg} if cfg else {}), **kw)

    sw.say("\n1. Decoders on the 10.4 s clip, encoder on the GPU")
    gpu = gpu_enc(c, "gpu")
    line("GPU decoder (today)", gpu)
    line("CPU decoder, nothing cached", gpu_enc(c, "cpu"), gpu)
    best, best_ms = "", float("inf")
    for cfg in ("8,32,fp16", "16,32,fp16", "32,64,fp16", "64,96,fp16", "32,64,int8", "32,64,w4"):
        r = gpu_enc(c, "ane", cfg)
        line(f"ANE decoder {cfg}", r, gpu)
        if r.get("dec", best_ms) < best_ms and r["tok"] == gpu.get("tok"):
            best, best_ms = cfg, r["dec"]
    if not best:
        sw.say("  No Neural Engine decoder ran with the right text; stopping here.")
    else:
        sw.say(f"  best: {best}")
        sw.say("\n2. Whole pass by clip length")
        for name, bucket in (("1.2", 32), ("5.0", 64), ("8.0", 104), ("10.4", 136), ("15.0", 192)):
            g = gpu_enc(clips[name], "gpu")
            line(f"{name:>4s} s GPU + GPU decoder (today)", g)
            line(f"{name:>4s} s GPU + ANE decoder", gpu_enc(clips[name], "ane", best), g)
            line(f"{name:>4s} s ANE + CPU decoder", ane_enc(clips[name], bucket, "cpu"), g)
            line(f"{name:>4s} s ANE + ANE decoder", ane_enc(clips[name], bucket, "ane", best), g)

        sw.say("\n3. The 10.4 s clip while another process keeps the GPU busy")
        runs = (("GPU + GPU decoder (today)", lambda **k: gpu_enc(c, "gpu", **k)),
                ("ANE + CPU decoder", lambda **k: ane_enc(c, 136, "cpu", keep=True, **k)),
                ("ANE + ANE decoder", lambda **k: ane_enc(c, 136, "ane", best, keep=True, **k)))
        env = dict(os.environ, PA_DIR=str(sw.ROOT / "target/engine/asr"), PA_ANE="0")
        for name, fn in runs:
            fn(reps=1)  # compile before the load starts
            load = subprocess.Popen([sw.PA, b.model, clips["15.0"], sw.WORK / "load.npy", "100000"], env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(3)
            try:
                line(name, fn(), gpu)
            finally:
                load.kill()
                load.wait()

        sw.say("\n4. Where Core ML runs the decoder's steps")
        for ln in gpu_enc(c, "ane", best, reps=2, PA_ANE_PLAN="1").get("out", "").splitlines():
            if "plan:" in ln:
                sw.say("  " + ln)
    b.clean()
    sw.say(f"\nDone in {time.time() - t0:.0f} s. Report: /tmp/ane_decoder.txt")


if __name__ == "__main__":
    main()
