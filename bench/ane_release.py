#!/usr/bin/env python3
"""Neural Engine encoder plus cached CPU decoder against today's Metal pass, on dictations replayed in real time.

Usage: python3 bench/ane_release.py [--smoke]   (after ./scripts/build-engine.sh; quit Phonon first)
The report is also in /tmp/ane_release.txt.
"""

from __future__ import annotations

import array
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import asr_release as ar
from ane_sweep import read_wav, save_npy

SMOKE = "--smoke" in sys.argv
REPS = 1 if SMOKE else 5
BUCKET, MIN_FRAMES = 136, 88  # up to 10.9 s, which covers every release window; shorter than 7 s stays on Metal
GAP = 0.4
GRAPHS = (("a8w8", ""), ("a8w8", "wave"), ("a8w8", "wave,res16"), ("a8w8", "wave,out16"), ("fp16", ""))
VOICES = ("Samantha", "Daniel", "Karen", "Moira")
SENTENCES = (
    "Phonon is testing its speech recognition on the Neural Engine this afternoon.",
    "Phonon should write down exactly what I said, including the name of the app.",
    "Could you ask Phonon to transcribe the meeting and send the notes to Priya?",
    "The new release of Phonon uses less memory when it is sitting idle.",
    "Please move the design review to Thursday and let Marcus know about the change.",
    "I think the invoice from the Copenhagen office was paid twice last month.",
    "Remind me to pick up the prescription before the pharmacy closes tonight.",
    "We should cache the decoder states instead of computing them again every time.",
    "Her flight from Lisbon lands early, so someone needs to meet her at the station.",
    "The quarterly numbers look better than expected, mostly because of the renewals.",
    "Can you check whether the backup finished before you restart the server?",
    "Nobody told the contractor that the kitchen measurements had changed.",
    "Open the pull request, add a short summary, and ask Eleanor for a review.",
    "The thermostat upstairs keeps resetting itself whenever the power flickers.",
    "Kubernetes restarted the container because the health check timed out.",
    "He apologised for the delay and offered to refund the shipping charge.",
    "Let us keep the introduction brief and spend more time on the questions.",
    "The orchestra rehearses on Wednesday evenings in the old library building.",
    "Try holding the key a little longer, because the last word was cut off.",
    "Yesterday the encoder ran faster, but it misheard the first word of the clip.",
)
out_file = None


def say(s: str = "") -> None:
    print(s, flush=True)
    out_file.write(s + "\n")
    out_file.flush()


def words(s: str) -> list[str]:
    return re.sub(r"[^a-z' ]+", " ", s.lower()).split()


def edits(a: list, b: list) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def spoken(text: str, voice: str | None, d: str) -> array.array:
    v = ["-v", voice] if voice else []
    subprocess.run(["say", *v, "-o", f"{d}/s.aiff", text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", f"{d}/s.aiff", f"{d}/s.wav"], check=True)
    return read_wav(Path(d) / "s.wav")


def ane_env(graph: tuple[str, str], **extra: str) -> dict[str, str]:
    return {"PA_ANE": "1", "PA_ANE_SYNC": "1", "PA_ANE_WEIGHTS": graph[0], "PA_ANE_X": graph[1], "PA_ANE_BUCKETS": str(BUCKET), **extra}


def label(graph: tuple[str, str]) -> str:
    return graph[0] + (f" {graph[1]}" if graph[1] else "")


class Caches:
    """The compiled models next to the weights: remove only those this run created."""

    def __init__(self, model: str):
        self.pat = glob.escape(model) + ".ane.*"
        self.before = set(glob.glob(self.pat))

    def clean(self) -> None:
        for p in set(glob.glob(self.pat)) - self.before:
            shutil.rmtree(p, ignore_errors=True)


def pick_graph(model: str, detok, caches: Caches) -> tuple[str, str] | None:
    clips = []
    with tempfile.TemporaryDirectory() as d:
        if SMOKE:
            clips.append(("", read_wav(ar.ROOT / "assets/startup.wav")))
        else:
            have = subprocess.run(["say", "-v", "?"], check=False, capture_output=True, text=True).stdout
            voices = [v for v in VOICES if re.search(rf"^{v}\s", have, re.MULTILINE)] or [None]
            for i, t in enumerate(SENTENCES):
                for k in range(min(2, len(voices))):
                    x = spoken(t, voices[(i + k) % len(voices)], d)
                    if len(x) <= 10.8 * 16000:
                        clips.append((t, x))
    total = sum(len(words(t)) for t, _ in clips)
    say(f"\n1. Accuracy and encoder time by Neural Engine graph: {len(clips)} spoken clips, {total} words")
    ref, best, best_key = None, None, None
    for g in (None, *(GRAPHS[1:2] if SMOKE else GRAPHS)):
        h = ar.Helper(model, None if g else "gpu", PA_VERBOSE="1", **(ane_env(g) if g else {"PA_ANE": "0"}))
        h.op(ar.PREWARM)
        for _ in range(3):
            h.run(clips[0][1])
        toks, busy, idle = [], [], []
        for _t, x in clips:
            toks.append(h.run(x)[2])
            busy.append(h.enc)
        for _t, x in clips[:10]:
            time.sleep(GAP)
            h.run(x)
            idle.append(h.enc)
        off = sum(w.startswith("GPU") for w in h.ran_on()) if g else 0
        h.close()
        caches.clean()
        if off:
            say(f"  {label(g):18s} skipped: {off} passes fell back to the GPU")
            continue
        texts = [detok(t) for t in toks]
        err = sum(edits(words(t), words(y)) for (t, _), y in zip(clips, texts))
        name = label(g) if g else "GPU (today)"
        ref = texts if g is None else ref
        diff = [(a, b) for a, b in zip(ref, texts) if words(a) != words(b)]
        say(f"  {name:18s} {err:3d} words wrong   encoder {statistics.median(busy):6.2f} ms back to back, "
            f"{statistics.median(idle):6.2f} ms after a {GAP} s pause   {len(diff)} clips differ from the GPU")
        for a, b in diff[:4]:
            say(f"      GPU: {a}\n      ANE: {b}")
        if g:
            key = (err, statistics.median(idle))
            if best_key is None or key < best_key:
                best, best_key = g, key
    say(f"  chosen: {label(best) if best else 'none, so the Neural Engine is left out below'}")
    return best


def main() -> None:
    global out_file
    out_file = open("/tmp/ane_release.txt", "w")
    if not ar.PA.exists():
        sys.exit("Run ./scripts/build-engine.sh first.")
    t0 = time.time()
    model = ar.find_model()
    vocab = json.loads((Path(model).parent / "config.json").read_text())["joint"]["vocabulary"]

    def detok(t: list[int]) -> str:
        return "".join(vocab[i] for i in t).replace("\u2581", " ").strip()

    chip, osv = (subprocess.run(c, check=False, capture_output=True, text=True).stdout.strip()
                 for c in (["sysctl", "-n", "machdep.cpu.brand_string"], ["sw_vers", "-productVersion"]))
    say(f"{chip}, macOS {osv}")
    caches = Caches(model)
    g = pick_graph(model, detok, caches)

    x = read_wav(ar.ROOT / "assets/startup.wav") if SMOKE else ar.speech()
    while len(x) < (3 if SMOKE else 21) * 16000:
        x = x + x
    ane = ane_env(g or GRAPHS[0], PA_ANE_MIN_FRAMES="0" if SMOKE else str(MIN_FRAMES))
    today = ("today: GPU encoder, GPU decoder", "gpu", {"PA_ANE": "0"})
    cached = ("GPU encoder, cached CPU decoder", None, {"PA_ANE": "0"})
    both = ("ANE encoder, cached CPU decoder", None, ane)
    ping = ("  the same, ANE kept awake", None, {**ane, "PA_ANE_PING": "1"})
    plan = ((2, (today, cached, both)),) if SMOKE else (
        (5, (today, cached)), (8, (today, cached, both)), (10, (today, cached, both)), (20, (today, cached, both, ping)))

    def replay(sec: int, modes, reps: int) -> None:
        clip, base, text = x[: sec * 16000], None, None
        for name, dec, env in modes:
            if env["PA_ANE"] == "1" and not g:
                continue
            h = ar.Helper(model, dec, PA_VERBOSE="1", **env)
            ar.dictate(h, clip[: min(sec, 3) * 16000])
            got, enc, ran = [], [], []
            for _ in range(reps):
                got.append(ar.dictate(h, clip))
                enc.append(h.enc)
                ran += h.ran_on()[-1:]
            h.close()
            ms, final = statistics.median(r[0] for r in got), detok(got[0][2][-1])
            base, text = base or ms, text or final
            same = "same text" if words(final) == words(text) else f"TEXT DIFFERS: {final}"
            say(f"  {sec:3d} s  {name:33s} {ms:7.2f} ms ({100 * (ms / base - 1):+4.0f}%)  worst {max(r[0] for r in got):7.2f}   "
                f"encoder {statistics.median(enc):6.2f}  decode {statistics.median(r[1] for r in got):5.2f}   "
                f"ran on {', '.join(sorted(set(ran)))}   {same}")

    say(f"\n2. Last pass after the key is released, median of {REPS} dictations in real time")
    for sec, modes in plan:
        replay(sec, modes, REPS)

    if not SMOKE:
        say("\n3. The 10 s dictation while another process keeps the GPU busy")
        clip = Path("/tmp/ane_release_load.npy")
        save_npy(clip, x[: 15 * 16000])
        env = {k: v for k, v in os.environ.items() if not k.startswith("PA_")}
        env.update(PA_DIR=str(ar.ROOT / "target/engine/asr"), PA_ANE="0")
        load = subprocess.Popen([ar.PA, model, clip, "/tmp/ane_release_load_out.npy", "1000000"], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(3)
            replay(10, (today, cached, both), 4)
        finally:
            load.kill()
            load.wait()
    caches.clean()
    say(f"\nDone in {time.time() - t0:.0f} s. Report: /tmp/ane_release.txt")


if __name__ == "__main__":
    main()
