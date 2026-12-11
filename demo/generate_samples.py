#!/usr/bin/env python3
# Copyright (c) 2024 WeSpeaker Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Generate realistic multi-speaker 16 kHz WAV demo clips for WeSpeaker Studio.

Uses macOS ``say`` (when available) to synthesize distinct natural-sounding
voices (English & Mandarin), with a pure-NumPy harmonic voice fallback on
non-macOS systems so the demo always works out of the box.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_audio"

# 4 distinct speakers x 2 utterances each (for Verification & 1:N Gallery)
SPEAKER_CLIPS = [
    {
        "id": "daniel_1",
        "speaker": "Daniel (EN-GB)",
        "voice": "Daniel",
        "label": "Daniel · Utterance 1 (Tech intro)",
        "text": (
            "Hello everyone, my name is Daniel. Today we are evaluating "
            "speaker verification accuracy with WeSpeaker embeddings."
        ),
        "fallback_f0": 118.0,
    },
    {
        "id": "daniel_2",
        "speaker": "Daniel (EN-GB)",
        "voice": "Daniel",
        "label": "Daniel · Utterance 2 (Weather note)",
        "text": (
            "The weather in London is surprisingly bright this morning, "
            "and I am walking across the bridge toward the research lab."
        ),
        "fallback_f0": 120.0,
    },
    {
        "id": "samantha_1",
        "speaker": "Samantha (EN-US)",
        "voice": "Samantha",
        "label": "Samantha · Utterance 1 (Product pitch)",
        "text": (
            "Hi, this is Samantha speaking from California. Voice biometrics "
            "makes hands-free authentication fast and seamless."
        ),
        "fallback_f0": 215.0,
    },
    {
        "id": "samantha_2",
        "speaker": "Samantha (EN-US)",
        "voice": "Samantha",
        "label": "Samantha · Utterance 2 (Meeting update)",
        "text": (
            "Let us schedule the design review for Thursday afternoon so "
            "every engineer can share their benchmark numbers."
        ),
        "fallback_f0": 212.0,
    },
    {
        "id": "tingting_1",
        "speaker": "Tingting (ZH-CN)",
        "voice": "Tingting",
        "label": "Tingting · 中文语句 1 (系统介绍)",
        "text": "你好，我是婷婷。欢迎体验全新重构的声纹识别与说话人日志演示系统。",
        "fallback_f0": 245.0,
    },
    {
        "id": "tingting_2",
        "speaker": "Tingting (ZH-CN)",
        "voice": "Tingting",
        "label": "Tingting · 中文语句 2 (日常对话)",
        "text": "今天下午三点我们在会议室讨论模型压缩和端侧部署的最新进展。",
        "fallback_f0": 248.0,
    },
    {
        "id": "rishi_1",
        "speaker": "Rishi (EN-IN)",
        "voice": "Rishi",
        "label": "Rishi · Utterance 1 (ML summary)",
        "text": (
            "Greetings, I am Rishi. Large margin fine tuning consistently "
            "improves equal error rate on long duration speaker trials."
        ),
        "fallback_f0": 135.0,
    },
    {
        "id": "rishi_2",
        "speaker": "Rishi (EN-IN)",
        "voice": "Rishi",
        "label": "Rishi · Utterance 2 (Coffee chat)",
        "text": (
            "After the afternoon seminar we should grab some espresso and "
            "compare our diarization error rate curves."
        ),
        "fallback_f0": 137.0,
    },
]

# Multi-speaker conversation for Speaker Diarization demo (~22s, 3 speakers)
CONVERSATION_TURNS = [
    (
        "Daniel",
        118.0,
        "Welcome to the WeSpeaker architecture sync. Let us review our "
        "recent refactoring results and benchmark improvements.",
    ),
    (
        "Samantha",
        215.0,
        "Thanks Daniel. The new lazy registry cut startup latency sharply, "
        "and Apple Silicon GPU inference now passes every compatibility test.",
    ),
    (
        "Rishi",
        135.0,
        "I also verified the diarization pipeline and the score normalization "
        "scripts across VoxCeleb and CNCeleb datasets.",
    ),
    (
        "Daniel",
        118.0,
        "That is fantastic news. Samantha, how does the live acoustic "
        "visualization look for our demo session?",
    ),
    (
        "Samantha",
        215.0,
        "Everything renders smoothly in real time, including spectrograms, "
        "voice activity regions, and speaker cluster projections.",
    ),
    (
        "Rishi",
        135.0,
        "Great, let us ship this release and gather feedback from the "
        "open source community right away.",
    ),
]


def _synth_fallback(f0: float, duration: float = 3.2) -> np.ndarray:
    """Fallback formant-like synthetic speech signal when macOS say is absent."""
    rng = np.random.default_rng(int(f0 * 100))
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    mod = 1.0 + 0.04 * np.sin(2 * np.pi * 2.5 * t)
    sig = np.zeros_like(t)
    for k in range(1, 9):
        sig += (1.0 / k) * np.sin(2 * np.pi * k * f0 * mod * t)
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 3.1 * t - 0.5))
    sig = sig * (0.25 + 0.75 * env) + 0.01 * rng.standard_normal(len(t))
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.7
    return sig.astype(np.float32)


def _say_to_wav(voice: str, text: str, out_wav: Path, fallback_f0: float) -> None:
    if shutil.which("say") is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_wav = Path(tmpdir) / "clip.wav"
            cmd = [
                "say",
                "-v",
                voice,
                "-o",
                str(raw_wav),
                "--file-format=WAVE",
                "--data-format=LEI16@16000",
                text,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and raw_wav.exists():
                audio, sr = sf.read(str(raw_wav), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                # Pad 0.25s light ambient silence on both ends for clean VAD
                pad = np.zeros(int(0.25 * sr), dtype=np.float32)
                audio = np.concatenate([pad, audio, pad])
                sf.write(str(out_wav), audio, sr, subtype="PCM_16")
                return
    audio = _synth_fallback(fallback_f0)
    sf.write(str(out_wav), audio, SAMPLE_RATE, subtype="PCM_16")


def ensure_samples(force: bool = False) -> Path:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    for clip in SPEAKER_CLIPS:
        out_path = SAMPLE_DIR / f"{clip['id']}.wav"
        if force or not out_path.exists():
            _say_to_wav(
                clip["voice"], clip["text"], out_path, clip["fallback_f0"]
            )

    conv_path = SAMPLE_DIR / "conversation_3spk.wav"
    if force or not conv_path.exists():
        segments = []
        pause = np.zeros(int(0.55 * SAMPLE_RATE), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, (voice, f0, text) in enumerate(CONVERSATION_TURNS):
                seg_wav = Path(tmpdir) / f"turn_{idx}.wav"
                _say_to_wav(voice, text, seg_wav, f0)
                audio, sr = sf.read(str(seg_wav), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                segments.append(audio)
                segments.append(pause)
        full_audio = np.concatenate(segments)
        peak = float(np.max(np.abs(full_audio))) + 1e-6
        full_audio = (full_audio / peak * 0.85).astype(np.float32)
        sf.write(str(conv_path), full_audio, SAMPLE_RATE, subtype="PCM_16")

    return SAMPLE_DIR


if __name__ == "__main__":
    ensure_samples(force=True)
    print(f"Generated demo audio clips in {SAMPLE_DIR}")
