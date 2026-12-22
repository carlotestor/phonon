#!/usr/bin/env python3
"""Time the drafted Neural Engine TDT decoder against the GPU and CPU decoders (stdlib only).

Usage: python3 bench/ane_decoder.py [--smoke]   (after ./scripts/build-engine.sh; report also in /tmp/ane_decoder2.txt)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import ane_sweep as sw

REPORT = "/tmp/ane_decoder2.txt"
SENTENCES = (
    "Can you move the meeting to three fifteen on Thursday and tell Priya I will be ten minutes late?",
    "The invoice total is four thousand two hundred and eighteen dollars and sixty cents.",
    "Open the file named polish server dot py and rename the function to load tokenizer.",
    "I think we should ship it, but only after someone double checks the migration script.",
    "Um, so basically the build failed again because the cache was stale, I guess.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen.",
    "Yes. No. Maybe later. Let us talk about it after lunch.",
    "Doctor Nakamura prescribed two hundred milligrams of ibuprofen every six hours.",
    "The quarterly numbers look strong, although churn in Europe went up by one point three percent.",
    "Please book a flight from Zurich to San Francisco for the second week of February.",
)


def line(name: str, r: dict, ref: dict | None = None) -> None:
    sw.row(name, r, ref)
    m = re.search(r"draft ([\d.]+) ms, (\d+) calls ([\d.]+) ms, check ([\d.]+) ms; (\d+) tokens drafted, (\d+) exact steps", r.get("out", ""))
    if m:
        sw.say(f"  {'':34s} draft {m[1]} + {m[2]} Neural Engine call(s) {m[3]} + check {m[4]} ms; {m[5]} drafted, {m[6]} exact steps")


def main() -> None:
    sw.WORK.mkdir(exist_ok=True)
    sw.log_file = open(REPORT, "w")  # noqa: SIM115
    if not sw.PA.exists():
        sys.exit("Run ./scripts/build-engine.sh first.")
    t0 = time.time()
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False).stdout.strip()
    osv = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True, check=False).stdout.strip()
    sw.say(f"{chip}, macOS {osv}")
    b, clips = sw.Bench(sw.find_model()), sw.make_clips()
    main_len = "1.2" if sw.SMOKE else "10.4"
    c = clips[main_len]

    def run(clip, dec: str, cfg: str = "", **kw) -> dict:
        return b.run(clip, PA_ANE="0", PA_DECODE=dec, **({"PA_ANE_DEC": cfg} if cfg else {}), **kw)

    sw.say(f"\n1. Decoders on the {main_len} s clip, encoder on the GPU")
    gpu = run(c, "gpu")
    line("GPU decoder (today)", gpu)
    line("CPU decoder, nothing cached", run(c, "cpu"), gpu)
    done: dict[str, dict] = {}

    def trial(cfg: str) -> float:
        if cfg not in done:
            done[cfg] = run(c, "ane", cfg)
            line(f"ANE {cfg}", done[cfg], gpu)
        r = done[cfg]
        return r["dec"] if "dec" in r and r["tok"] == gpu.get("tok") else float("inf")

    # block size, iterations, levels, weights, column shift, drafter rank: improve one at a time
    best = ["128", "6", "3", "fp16", "conv", "64"]
    options = [(4, ("slice",)), (3, ("int8",)), (5, ("96", "128")), (1, ("5", "8")), (0, ("96",))]
    trial(",".join(best))
    for i, values in options[:2] if sw.SMOKE else options:
        cand = [best[:i] + [v] + best[i + 1:] for v in values]
        for x in cand:
            trial(",".join(x))
        x = min(cand, key=lambda x: trial(",".join(x)))
        if trial(",".join(x)) < 0.98 * trial(",".join(best)):
            best = x
    if trial(",".join(best)) == float("inf"):
        sw.say("  No Neural Engine decoder ran with the right text; stopping here.")
    else:
        sw.say("  best: " + ",".join(best))
        line("best, without the wake-up call", run(c, "ane", ",".join(best), PA_ANE_DEC_WAKE="0"), gpu)
        cfg = ",".join(["32+64+128", *best[1:]])

        if not sw.SMOKE:
            sw.say(f"\n2. By clip length ({cfg})")
            for name in ("1.2", "5.0", "8.0", "10.4", "15.0"):
                g = run(clips[name], "gpu")
                line(f"{name:>4s} s GPU decoder (today)", g)
                line(f"{name:>4s} s ANE decoder", run(clips[name], "ane", cfg), g)

            sw.say("\n3. The 10.4 s clip while another process keeps the GPU busy")
            env = dict(os.environ, PA_DIR=str(sw.ROOT / "target/engine/asr"), PA_ANE="0")
            for name, dec in (("GPU decoder (today)", "gpu"), ("ANE decoder", "ane")):
                run(c, dec, cfg, reps=1, keep=True)  # compile before the load starts
                load = subprocess.Popen([sw.PA, b.model, clips["15.0"], sw.WORK / "load.npy", "100000"], env=env,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(3)
                try:
                    line(name, run(c, dec, cfg, keep=True), gpu)
                finally:
                    load.kill()
                    load.wait()

            sw.say("\n4. Text on ten other sentences")
            same = n = 0
            g_ms = a_ms = 0.0
            for i, text in enumerate(SENTENCES):
                aiff, wav, npy = (sw.WORK / f"t{i}.{x}" for x in ("aiff", "wav", "npy"))
                subprocess.run(["say", "-o", aiff, text], check=True)
                subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
                sw.save_npy(npy, sw.read_wav(wav))
                g, a = run(npy, "gpu", reps=10), run(npy, "ane", cfg, reps=10, keep=True)
                if "error" in g or "error" in a:
                    sw.say(f"  FAILED: {g.get('error') or a.get('error')}")
                    continue
                n += 1
                same += g["tok"] == a["tok"]
                g_ms += g["dec"]
                a_ms += a["dec"]
                if g["tok"] != a["tok"]:
                    sw.say(f"  GPU: {g['text']}\n  ANE: {a['text']}")
            if n:
                sw.say(f"  same text on {same} of {n}; mean decode GPU {g_ms / n:.2f} ms, ANE {a_ms / n:.2f} ms")

        plan = [ln for ln in run(c, "ane", ",".join(best), reps=2, PA_ANE_PLAN="1").get("out", "").splitlines() if "plan:" in ln]
        off = [ln.strip() for ln in plan if "plan: ANE" not in ln]
        sw.say(f"\n5. Steps not on the Neural Engine: {'; '.join(off) if off else 'none' if plan else 'no report'}")
    b.clean()
    sw.say(f"\nDone in {time.time() - t0:.0f} s. Report: {REPORT}")


if __name__ == "__main__":
    main()
