#!/usr/bin/env python3
"""Procedural Ogg Vorbis audio generator for examples/sandbox/assets/audio/.

Synthesizes all 9 `.ogg` sound effects and ambient/music loops referenced by
`.kratu` scripts in `examples/sandbox/assets/scripts/`.
"""

import io
import math
import os
import random
import struct
import subprocess
import tempfile
import wave

SAMPLE_RATE = 44100
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def encode_ogg(samples: list[float], out_path: str) -> None:
    """Encodes mono [-1.0, 1.0] float samples to Ogg Vorbis via ffmpeg."""
    pcm = bytearray()
    for s in samples:
        clamped = max(-1.0, min(1.0, s))
        pcm.extend(struct.pack("<h", int(clamped * 32767.0)))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(bytes(pcm))

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                tmp_path,
                "-ac",
                "2",
                "-c:a",
                "vorbis",
                "-strict",
                "-2",
                "-q:a",
                "4",
                out_path,
            ],
            check=True,
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def env_ad(t: float, attack: float, duration: float) -> float:
    if t < attack:
        return t / max(attack, 1e-6)
    rem = max(0.0, duration - t)
    return min(1.0, rem / max(duration - attack, 1e-6))


def synth_click() -> list[float]:
    dur = 0.08
    n = int(SAMPLE_RATE * dur)
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        freq = 1200.0 * math.exp(-t * 45.0) + 320.0
        amp = math.exp(-t * 55.0) * 0.55
        out.append(math.sin(2.0 * math.pi * freq * t) * amp)
    return out


def synth_laser() -> list[float]:
    dur = 0.28
    n = int(SAMPLE_RATE * dur)
    out = []
    phase = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        freq = 1600.0 * math.exp(-t * 10.0) + 180.0
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        amp = env_ad(t, 0.005, dur) * math.exp(-t * 6.0) * 0.45
        val = (0.7 * math.sin(phase) + 0.3 * math.sin(2.0 * phase)) * amp
        out.append(val)
    return out


def synth_pulse() -> list[float]:
    dur = 0.35
    n = int(SAMPLE_RATE * dur)
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        amp = env_ad(t, 0.01, dur) * 0.45
        val = (
            0.6 * math.sin(2.0 * math.pi * 440.0 * t)
            + 0.4 * math.sin(2.0 * math.pi * 660.0 * t)
        ) * amp
        out.append(val)
    return out


def synth_start() -> list[float]:
    dur = 0.55
    n = int(SAMPLE_RATE * dur)
    notes = [523.25, 659.25, 783.99, 1046.50]
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        idx = min(len(notes) - 1, int(t / (dur / len(notes))))
        local_t = t - idx * (dur / len(notes))
        freq = notes[idx]
        amp = math.exp(-local_t * 6.0) * env_ad(t, 0.008, dur) * 0.42
        out.append(math.sin(2.0 * math.pi * freq * t) * amp)
    return out


def synth_deploy() -> list[float]:
    dur = 0.42
    n = int(SAMPLE_RATE * dur)
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        freq = 330.0 if t < 0.16 else 495.0
        amp = env_ad(t, 0.01, dur) * 0.40
        val = (
            0.65 * math.sin(2.0 * math.pi * freq * t)
            + 0.35 * math.sin(2.0 * math.pi * (freq * 1.5) * t)
        ) * amp
        out.append(val)
    return out


def synth_shield_break() -> list[float]:
    dur = 0.45
    n = int(SAMPLE_RATE * dur)
    rng = random.Random(42)
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        amp = math.exp(-t * 8.0) * env_ad(t, 0.004, dur) * 0.50
        noise = rng.uniform(-1.0, 1.0) * 0.45
        tone = math.sin(2.0 * math.pi * (900.0 * math.exp(-t * 5.0) + 110.0) * t) * 0.55
        out.append((noise + tone) * amp)
    return out


def synth_loop(freqs: list[float], dur: float = 2.0, lfo_hz: float = 0.5) -> list[float]:
    n = int(SAMPLE_RATE * dur)
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        lfo = 0.75 + 0.25 * math.sin(2.0 * math.pi * lfo_hz * t)
        # Smooth loop boundary fade (15ms)
        fade = min(1.0, t / 0.015, (dur - t) / 0.015)
        sig = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / len(freqs)
        out.append(sig * lfo * fade * 0.30)
    return out


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    assets = {
        "click.ogg": synth_click(),
        "laser.ogg": synth_laser(),
        "pulse.ogg": synth_pulse(),
        "start.ogg": synth_start(),
        "deploy.ogg": synth_deploy(),
        "shield_break.ogg": synth_shield_break(),
        "ambient_loop.ogg": synth_loop([110.0, 164.81, 220.0, 277.18], dur=2.0, lfo_hz=0.5),
        "arcade_synth.ogg": synth_loop([130.81, 196.00, 261.63, 329.63], dur=2.0, lfo_hz=2.0),
        "tactical_bed.ogg": synth_loop([98.00, 146.83, 196.00, 233.08], dur=2.0, lfo_hz=0.5),
    }
    for name, samples in assets.items():
        path = os.path.join(OUT_DIR, name)
        encode_ogg(samples, path)
        print(f"wrote {name} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
