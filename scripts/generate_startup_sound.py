"""Synthesise the MitoDAM startup sound identity (original, programmatic).

Design: soft neon chime arpeggio tracing the logo loop — A4 -> C#5 -> E5
rising cyan-to-violet, resolving into a warm A-major shimmer chord as the
camera passes through the central O and the MitoDAM name is revealed.
~1.7 s, 44.1 kHz stereo WAV, gentle attack, no harsh transients.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "sounds" / "mitodam-startup.wav"
SR = 44100
DUR = 1.7


def _tone(freq: float, start: float, dur: float, amp: float, pan: float) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    env = (1 - np.exp(-t * 60)) * np.exp(-t * 3.2)  # soft attack, chime decay
    sig = (np.sin(2 * np.pi * freq * t)
           + 0.35 * np.sin(2 * np.pi * freq * 2 * t)
           + 0.12 * np.sin(2 * np.pi * freq * 3 * t)) * env * amp
    out = np.zeros((int(SR * DUR), 2))
    i0 = int(SR * start)
    seg = sig[: out.shape[0] - i0]
    out[i0:i0 + len(seg), 0] += seg * (1 - pan) * 0.5 + seg * 0.5
    out[i0:i0 + len(seg), 1] += seg * pan * 0.5 + seg * 0.5
    return out


def generate() -> Path:
    mix = np.zeros((int(SR * DUR), 2))
    # Loop trace: rising arpeggio panning left (cyan R) to right (violet R)
    for freq, start, pan in [(440.00, 0.05, 0.15), (554.37, 0.32, 0.38),
                             (659.25, 0.59, 0.62), (880.00, 0.86, 0.85)]:
        mix += _tone(freq, start, 0.9, 0.30, pan)
    # Resolve: A-major shimmer chord at name reveal (~1.15 s)
    for freq in (440.00, 554.37, 659.25, 1108.73):
        mix += _tone(freq, 1.15, 0.55, 0.16, 0.5)
    # Gentle overall fade-out, peak-normalise to -3 dBFS
    fade = np.linspace(1.0, 0.0, int(SR * 0.25)) ** 2
    mix[-len(fade):] *= fade[:, None]
    peak = np.abs(mix).max()
    if peak > 0:
        mix *= 0.71 / peak
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(str(OUT), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return OUT


if __name__ == "__main__":
    p = generate()
    print(f"{p} ({p.stat().st_size:,} bytes)")
