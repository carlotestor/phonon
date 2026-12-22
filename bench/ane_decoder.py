#!/usr/bin/env python3
"""Time the drafted Neural Engine TDT decoder against the GPU and CPU decoders (stdlib only).

Usage: python3 bench/ane_decoder.py [--smoke]   (after ./scripts/build-engine.sh; report also in /tmp/ane_decoder3.txt)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import ane_sweep as sw

REPORT = "/tmp/ane_decoder3.txt"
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
    out = r.get("out", "")
    m = re.search(r"draft ([\d.]+) ms, (\d+) calls ([\d.]+) ms, check ([\d.]+) ms; (\d+) tokens drafted, (\d+) exact steps, \d+ close, scoring ([\d.]+)", out)
    if m:
        sw.say(f"  {'':34s} draft {m[1]} (scoring {m[7]}) + {m[2]} Neural Engine call(s) {m[3]} + check {m[4]} ms; {m[5]} drafted, {m[6]} exact steps")
    m = re.search(r"medians: decode ([\d.]+) ms, wall ([\d.]+) ms", out)
    if m:
        r["med"], r["wall_med"] = float(m[1]), float(m[2])
        sw.say(f"  {'':34s} typical (median): decode {m[1]}, total {m[2]} ms")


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
    sizes = "32+64+96+128"

    def run(clip, dec: str, cfg: str = "", hot: str = "0", **kw) -> dict:
        return b.run(clip, PA_ANE="0", PA_DECODE=dec, PA_DEC_HOT=hot, **({"PA_ANE_DEC": cfg} if cfg else {}), **kw)

    sw.say(f"\n1. Decoders on the {main_len} s clip, encoder on the GPU")
    gpu = run(c, "gpu", reps=2 if sw.SMOKE else 50)
    line("GPU decoder (today)", gpu)
    done: dict[tuple[str, str], dict] = {}

    def trial(cfg: str, hot: str = "0") -> float:
        """Median decode time; infinite when it failed or the text changed."""
        if (cfg, hot) not in done:
            r = done[cfg, hot] = run(c, "ane", cfg, hot, reps=2 if sw.SMOKE else 50)
            line(f"ANE {cfg}{' ready' if hot == '1' else ''}", r, gpu)
        r = done[cfg, hot]
        return r.get("med", r["dec"]) if "wall" in r and r["tok"] == gpu.get("tok") else float("inf")

    # block sizes, iterations, levels, weights, column shift, drafter rank: keep each change that helps
    best, hot = [sizes, "6", "3", "fp16", "conv", "96"], "0"
    trial(",".join(best))
    for i, v in ((1, "5"),) if sw.SMOKE else ((5, "64"), (5, "128"), (1, "5"), (1, "8")):
        x = best[:i] + [v] + best[i + 1:]
        if trial(",".join(x)) < trial(",".join(best)):
            best = x
    cfg = ",".join(best)
    trial(cfg, "1")  # wait for the encoder with the drafter's weights kept in cache; judged by what follows the encoder
    after = [r["wall_med"] - r["enc"] if "wall_med" in r else float("inf") for r in (done[cfg, "0"], done[cfg, "1"])]
    if after[1] < after[0] - 0.05:
        hot = "1"
    if trial(cfg, hot) == float("inf"):
        sw.say("  No Neural Engine decoder ran with the right text; stopping here.")
    else:
        sw.say(f"  best: {cfg}{', ready' if hot == '1' else ''}")
        if not sw.SMOKE:
            sw.say("\n2. By clip length")
            for name in ("1.2", "3.0", "5.0", "8.0", "10.4", "15.0"):
                g = run(clips[name], "gpu", reps=40)
                line(f"{name:>4s} s GPU decoder (today)", g)
                line(f"{name:>4s} s ANE decoder", run(clips[name], "ane", cfg, hot, reps=40, keep=True), g)

            sw.say("\n3. The 10.4 s clip while another process keeps the GPU busy")
            env = dict(os.environ, PA_DIR=str(sw.ROOT / "target/engine/asr"), PA_ANE="0")
            for name, dec in (("GPU decoder (today)", "gpu"), ("ANE decoder", "ane")):
                run(c, dec, cfg, reps=1, keep=True)  # compile before the load starts
                load = subprocess.Popen([sw.PA, b.model, clips["15.0"], sw.WORK / "load.npy", "100000"], env=env,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(3)
                try:
                    line(name, run(c, dec, cfg, hot, keep=True), gpu)
                finally:
                    load.kill()
                    load.wait()

            sw.say("\n4. Text on ten other sentences")
            same = n = 0
            g_ms = a_ms = g_all = a_all = 0.0
            wins = 0
            for i, text in enumerate(SENTENCES):
                aiff, wav, npy = (sw.WORK / f"t{i}.{x}" for x in ("aiff", "wav", "npy"))
                subprocess.run(["say", "-o", aiff, text], check=True)
                subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
                sw.save_npy(npy, sw.read_wav(wav))
                g, a = run(npy, "gpu", reps=20), run(npy, "ane", cfg, hot, reps=20, keep=True)
                if "error" in g or "error" in a:
                    sw.say(f"  FAILED: {g.get('error') or a.get('error')}")
                    continue
                n += 1
                same += g["tok"] == a["tok"]
                g_ms += g["dec"]
                a_ms += a["dec"]
                g_all += g["wall"]
                a_all += a["wall"]
                wins += a["wall"] < g["wall"]
                if g["tok"] != a["tok"]:
                    sw.say(f"  GPU: {g['text']}\n  ANE: {a['text']}")
            if n:
                sw.say(f"  same text on {same} of {n}; mean decode GPU {g_ms / n:.2f} ms, ANE {a_ms / n:.2f} ms;"
                       f" mean total GPU {g_all / n:.2f} ms, ANE {a_all / n:.2f} ms; ANE faster in total on {wins}")

        plan = [ln for ln in run(c, "ane", cfg, reps=2, PA_ANE_PLAN="1").get("out", "").splitlines() if "plan:" in ln]
        off = [ln.strip() for ln in plan if "plan: ANE" not in ln]
        sw.say(f"\n5. Steps not on the Neural Engine: {'; '.join(off) if off else 'none' if plan else 'no report'}")
    b.clean()
    sw.say(f"\nDone in {time.time() - t0:.0f} s. Report: {REPORT}")


if __name__ == "__main__":
    main()
