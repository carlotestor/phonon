#!/usr/bin/env python3
"""Time the Neural Engine TDT decoder, drafting several guesses and several parts at once, against the GPU (stdlib only).

Usage: python3 bench/ane_decoder.py [--smoke]   (after ./scripts/build-engine.sh; report also in /tmp/ane_decoder4.txt)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import ane_sweep as sw

REPORT = "/tmp/ane_decoder4.txt"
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
    m = re.search(r"draft ([\d.]+) ms, (\d+) calls ([\d.]+) ms, check ([\d.]+) ms; (\d+) tokens drafted, (\d+) exact steps, \d+ close, "
                  r"forks ([\d.]+) ms; (\d+) in a row, (\d+) forks, (\d+) taken, (\d+) columns", out)
    if m:
        sw.say(f"  {'':34s} draft {m[1]} (guesses {m[7]}) + {m[2]} Neural Engine call(s) {m[3]} + check {m[4]} ms;"
               f" {m[8]} of {m[5]} drafted in a row, {m[9]} extra guesses, {m[10]} right, {m[11]} columns, {m[6]} exact steps")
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
    lens = ("1.2",) if sw.SMOKE else ("8.0", "10.4", "15.0")
    reps = 2 if sw.SMOKE else 40
    inf = float("inf")

    def gpu(clip, **kw) -> dict:
        return b.run(clip, PA_ANE="0", PA_DECODE="gpu", **kw)

    def ane(clip, seg: int, forks: int, own: int, **kw) -> dict:
        sizes = "32+64+96+128" + ("+192+256" if forks else "")
        return b.run(clip, PA_ANE="0", PA_DECODE="ane", PA_ANE_DEC=f"{sizes},6,3,fp16,conv,128", PA_DEC_SEGMENTS=str(seg),
                     PA_DEC_FORKS=str(forks), PA_DEC_OWN=str(own), keep=True, **kw)

    def label(cfg: tuple[int, int, int]) -> str:
        seg, forks, own = cfg
        parts = [f"{seg} parts"] if seg > 1 else []
        parts += [f"{forks} guesses"] if forks else []
        return " + ".join(parts or ["one draft"]) + (", own maths" if own else "")

    sw.say("\n1. GPU decoder (today)")
    ref = {}
    for n in lens:
        ref[n] = gpu(clips[n], reps=reps)
        line(f"{n:>4s} s", ref[n])
    done: dict[tuple[int, int, int], float] = {}

    def trial(cfg: tuple[int, int, int]) -> float:
        """Mean over the clips of the median time after the encoder; infinite when a run failed or a text changed."""
        if cfg not in done:
            total = 0.0
            for n in lens:
                r = ane(clips[n], *cfg, reps=reps)
                line(f"{n:>4s} s {label(cfg)}", r, ref[n])
                total += r["wall_med"] - r["enc"] if "wall_med" in r and r["tok"] == ref[n].get("tok") else inf
            done[cfg] = total / len(lens)
        return done[cfg]

    sw.say("\n2. Neural Engine decoder, one draft (last round's method)")
    trial((1, 0, 0))
    trial((1, 0, 1))
    sw.say("\n3. Idea 1: several guesses for the same words in one call")
    for f in (2,) if sw.SMOKE else (2, 4):
        trial((1, f, 0))
    sw.say("\n4. Idea 2: parts of the recording drafted at once")
    for g in (2,) if sw.SMOKE else (2, 3, 4):
        for own in (0, 1):
            trial((g, 0, own))
    sw.say("\n5. Both")
    split = min((c for c in done if c[0] > 1), key=done.get)
    for f in (2,) if sw.SMOKE else (2, 4):
        trial((split[0], f, split[2]))
    want = sum(ref[n]["wall_med"] - ref[n]["enc"] for n in lens) / len(lens) if all("wall_med" in ref[n] for n in lens) else inf
    sw.say("\n6. Typical time after the encoder, mean of these clips")
    sw.say(f"  {'GPU decoder (today)':34s} {want:6.2f} ms")
    for c in sorted(done, key=done.get):
        sw.say(f"  {label(c):34s} " + (f"{done[c]:6.2f} ms" if done[c] < inf else "text differs or failed"))

    def kind(guesses: bool, parts: bool) -> tuple[int, int, int]:
        return min((c for c in done if bool(c[1]) == guesses and (c[0] > 1) == parts), key=done.get)

    if not sw.SMOKE:
        picks = [kind(True, False), kind(False, True), kind(True, True)]
        sw.say("\n7. Ten other sentences, 20 runs each (typical times)")
        rows = {c: [0, 0.0, 0.0, 0] for c in picks}  # same text, decode, total, wins
        g_dec = g_all = 0.0
        n = 0
        for i, text in enumerate(SENTENCES):
            aiff, wav, npy = (sw.WORK / f"t{i}.{x}" for x in ("aiff", "wav", "npy"))
            subprocess.run(["say", "-o", aiff, text], check=True)
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
            sw.save_npy(npy, sw.read_wav(wav))
            g = gpu(npy, reps=20)
            rs = {c: ane(npy, *c, reps=20) for c in picks}
            bad = next((r["error"] for r in (g, *rs.values()) if "error" in r), None)
            if bad:
                sw.say(f"  FAILED: {bad}")
                continue
            for r in (g, *rs.values()):
                m = re.search(r"medians: decode ([\d.]+) ms, wall ([\d.]+) ms", r["out"])
                r["med"], r["wall_med"] = float(m[1]), float(m[2])
            n += 1
            g_dec += g["med"]
            g_all += g["wall_med"]
            for c, r in rs.items():
                rows[c][0] += r["tok"] == g["tok"]
                rows[c][1] += r["med"]
                rows[c][2] += r["wall_med"]
                rows[c][3] += r["wall_med"] < g["wall_med"]
                if r["tok"] != g["tok"]:
                    sw.say(f"  GPU: {g['text']}\n  {label(c)}: {r['text']}")
        if n:
            sw.say(f"  {'GPU decoder (today)':34s} decode {g_dec / n:5.2f}  total {g_all / n:6.2f} ms")
            for c, (same, dec, tot, wins) in rows.items():
                sw.say(f"  {label(c):34s} decode {dec / n:5.2f}  total {tot / n:6.2f} ms  same text {same} of {n}, faster in total on {wins}")

        best = min(picks, key=done.get)
        sw.say("\n8. The 10.4 s clip while another process keeps the GPU busy")
        env = dict(os.environ, PA_DIR=str(sw.ROOT / "target/engine/asr"), PA_ANE="0")
        for name, fn in (("GPU decoder (today)", lambda: gpu(clips["10.4"], reps=25)), (label(best), lambda: ane(clips["10.4"], *best, reps=25))):
            load = subprocess.Popen([sw.PA, b.model, clips["15.0"], sw.WORK / "load.npy", "100000"], env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(3)
            try:
                line(name, fn(), ref["10.4"])
            finally:
                load.kill()
                load.wait()

    for forks in (0, 2):
        plan = [ln for ln in ane(clips[lens[-1]], 1, forks, 0, reps=2, PA_ANE_PLAN="1").get("out", "").splitlines() if "plan:" in ln]
        off = [ln.strip() for ln in plan if "plan: ANE" not in ln]
        sw.say(f"\n{'With' if forks else 'Without'} extra guesses, steps not on the Neural Engine: {'; '.join(off) if off else 'none' if plan else 'no report'}")
    b.clean()
    sw.say(f"\nDone in {time.time() - t0:.0f} s. Report: {REPORT}")


if __name__ == "__main__":
    main()
