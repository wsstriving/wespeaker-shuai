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
"""WeSpeaker Studio — Interactive Local Speaker Recognition & Diarization Demo.

Powered directly by the local refactored ``wespeaker`` package (PyTorch +
Silero VAD + Kaldi Fbank + Spectral/UMAP Diarization).

Usage:
    python demo/app.py --port 8501
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from flask import Flask, jsonify, request, send_file, send_from_directory
import numpy as np
from sklearn.decomposition import PCA
import soundfile as sf
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import wespeaker  # noqa: E402
from wespeaker.cli.hub import Hub  # noqa: E402
from wespeaker.cli.speaker import (  # noqa: E402
    _load_audio,
    _to_mono_float,
    _to_vad_normalized_wav,
)
from demo.generate_samples import (  # noqa: E402
    SAMPLE_DIR,
    SPEAKER_CLIPS,
    ensure_samples,
)

MODEL_CATALOG = [
    {
        "key": "vblinkf",
        "name": "SimAM-ResNet34 (VoxBlink2 + VoxCeleb2)",
        "lang": "Multilingual",
        "desc": "Best all-round EN/ZH accuracy (256-d)",
    },
    {
        "key": "campplus",
        "name": "CAM++ (200k CN/Common)",
        "lang": "ZH / Multilingual",
        "desc": "Ultra-fast lightweight backbone (192-d)",
    },
    {
        "key": "chinese",
        "name": "ResNet34 (CN-Celeb)",
        "lang": "ZH",
        "desc": "Classic Chinese benchmark model (256-d)",
    },
    {
        "key": "english",
        "name": "ResNet221-LM (VoxCeleb)",
        "lang": "EN",
        "desc": "Deep large-margin VoxCeleb model (256-d)",
    },
    {
        "key": "eres2net",
        "name": "ERes2Net (200k CN/Common)",
        "lang": "ZH / Multilingual",
        "desc": "Multi-scale feature fusion (192-d)",
    },
    {
        "key": "vblinkp",
        "name": "SimAM-ResNet34 (VoxBlink2 Pretrain)",
        "lang": "Multilingual",
        "desc": "Pretrained on massive VoxBlink2 (256-d)",
    },
]

UPLOAD_DIR = Path(tempfile.mkdtemp(prefix="wespeaker_studio_"))
AUDIO_REGISTRY = {}  # clip_id -> Path


def _is_model_cached(model_key: str) -> bool:
    wespeaker_home = Path(
        os.environ.get("WESPEAKER_HOME") or (Path.home() / ".wespeaker")
    )
    model_dir = wespeaker_home / model_key
    return (model_dir / "avg_model.pt").is_file() and (
        model_dir / "config.yaml"
    ).is_file()


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.insert(0, "mps")
    return devices


def _ensure_wav_16k(src_path: Path) -> Path:
    """Ensure uploaded audio is readable by soundfile; convert if needed."""
    try:
        sf.info(str(src_path))
        return src_path
    except Exception:
        out_wav = src_path.with_suffix(".converted.wav")
        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(out_wav),
                ],
                check=True,
                capture_output=True,
            )
            return out_wav
        if shutil.which("afconvert"):
            subprocess.run(
                [
                    "afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    str(src_path),
                    str(out_wav),
                ],
                check=True,
                capture_output=True,
            )
            return out_wav
        raise


def _save_upload_file(file_storage) -> tuple[str, Path, str]:
    orig_name = file_storage.filename or "recording.wav"
    ext = Path(orig_name).suffix.lower() or ".wav"
    clip_id = f"up_{uuid.uuid4().hex[:10]}"
    raw_path = UPLOAD_DIR / f"{clip_id}{ext}"
    file_storage.save(str(raw_path))
    wav_path = _ensure_wav_16k(raw_path)
    AUDIO_REGISTRY[clip_id] = wav_path
    return clip_id, wav_path, orig_name


def _resolve_audio_input(
    file_key: str, sample_key: str
) -> tuple[str, Path, str]:
    if file_key in request.files and request.files[file_key].filename:
        return _save_upload_file(request.files[file_key])
    sample_id = request.form.get(sample_key, "").strip()
    if sample_id and sample_id in AUDIO_REGISTRY:
        p = AUDIO_REGISTRY[sample_id]
        label = next(
            (c["label"] for c in SPEAKER_CLIPS if c["id"] == sample_id),
            p.name,
        )
        return sample_id, p, label
    raise ValueError(
        f"Missing audio input for '{file_key}' / '{sample_key}'."
    )


def _compute_waveform_envelope(wav_1d: np.ndarray, n_bins: int = 280):
    if len(wav_1d) == 0:
        return [0.0] * n_bins
    peak = float(np.max(np.abs(wav_1d))) or 1.0
    norm = wav_1d / peak
    edges = np.linspace(0, len(norm), n_bins + 1, dtype=int)
    env = []
    for i in range(n_bins):
        seg = norm[edges[i]:edges[i + 1]]
        if len(seg) == 0:
            env.append(0.0)
        else:
            env.append(round(float(np.max(np.abs(seg))), 4))
    return env


def _compute_fbank_spectrogram(
    pcm_mono: torch.Tensor, sample_rate: int, max_frames: int = 160
):
    """Compute WeSpeaker's exact 80-bin Kaldi Fbank as quantized 2D grid."""
    wav = pcm_mono
    if sample_rate != 16000:
        wav = torchaudio.transforms.Resample(
            orig_freq=sample_rate, new_freq=16000
        )(wav)
    # Normalize amplitude cleanly for consistent spectrogram visualization
    max_abs = float(wav.abs().max().item()) if wav.numel() > 0 else 0.0
    if max_abs > 0:
        wav = (wav / max_abs) * 32768.0
    if wav.size(1) < 400:
        return {"bins": 80, "frames": 0, "data": []}
    fbank = kaldi.fbank(
        wav,
        num_mel_bins=80,
        frame_length=25,
        frame_shift=10,
        dither=0.0,
        sample_frequency=16000,
        window_type="hamming",
    ).numpy()  # (T, 80)
    # Downsample time axis if long so canvas renders instantaneously
    if fbank.shape[0] > max_frames:
        idx = np.linspace(0, fbank.shape[0] - 1, max_frames, dtype=int)
        fbank = fbank[idx]
    # Robust percentile scaling -> uint8 [0, 255]
    lo = float(np.percentile(fbank, 5))
    hi = float(np.percentile(fbank, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((fbank - lo) / (hi - lo), 0.0, 1.0)
    grid = (scaled.T * 255).astype(np.uint8)  # (80, T), low freq at index 0
    return {
        "bins": int(grid.shape[0]),
        "frames": int(grid.shape[1]),
        "data": grid.tolist(),
    }


def _compute_vad_segments(model, pcm_raw: torch.Tensor, sample_rate: int):
    from silero_vad import get_speech_timestamps

    vad_wav = _to_vad_normalized_wav(pcm_raw)
    if sample_rate != 16000:
        vad_wav = torchaudio.transforms.Resample(
            orig_freq=sample_rate, new_freq=16000
        )(vad_wav)
    segs = get_speech_timestamps(vad_wav, model.vad, return_seconds=True)
    return [
        {"start": round(float(s["start"]), 3), "end": round(float(s["end"]), 3)}
        for s in segs
    ]


class EngineManager:
    """Thread-safe controller wrapping local WeSpeaker models & voice gallery."""

    def __init__(self, initial_model: str = "vblinkf"):
        self.lock = threading.RLock()
        self.models = {}
        self.active_model_key = initial_model
        avail = _available_devices()
        self.device = avail[0]  # Prefer mps / cuda if available
        self.apply_vad = True
        self.last_load_ms = 0.0
        # Voiceprint gallery: list of dicts
        # {id, speaker, label, clip_id, path, embedding (L2-norm np.ndarray), duration}
        self.gallery = []
        self._load_model(initial_model)

    def _load_model(self, model_key: str):
        if model_key not in Hub.Assets:
            raise ValueError(f"Unknown model key: {model_key}")
        t0 = time.perf_counter()
        if model_key not in self.models:
            speaker = wespeaker.load_model(model_key)
            self.models[model_key] = speaker
        speaker = self.models[model_key]
        speaker.set_device(self.device)
        speaker.set_vad(self.apply_vad)
        self.active_model_key = model_key
        self.last_load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return speaker

    @property
    def speaker(self):
        return self.models[self.active_model_key]

    def configure(self, model_key=None, device=None, apply_vad=None):
        with self.lock:
            changed_model_or_vad = False
            if device is not None and device != self.device:
                self.device = device
            if apply_vad is not None and bool(apply_vad) != self.apply_vad:
                self.apply_vad = bool(apply_vad)
                changed_model_or_vad = True
            target_key = model_key or self.active_model_key
            if target_key != self.active_model_key:
                changed_model_or_vad = True
            self._load_model(target_key)
            if changed_model_or_vad and self.gallery:
                # Re-extract gallery embeddings so space stays consistent
                new_gallery = []
                for entry in self.gallery:
                    emb = self.speaker.extract_embedding(str(entry["path"]))
                    if emb is not None:
                        vec = emb.numpy().astype(np.float32)
                        vec = vec / (np.linalg.norm(vec) + 1e-8)
                        entry["embedding"] = vec
                        new_gallery.append(entry)
                self.gallery = new_gallery

    def analyze_clip(self, clip_id: str, wav_path: Path, label: str):
        with self.lock:
            model = self.speaker
            pcm_raw, sr = _load_audio(
                str(wav_path), normalize=model.wavform_norm
            )
            pcm_mono = _to_mono_float(pcm_raw)
            duration = float(pcm_mono.size(1)) / float(sr)

            vad_segs = _compute_vad_segments(model, pcm_raw, sr)
            active_speech = sum(s["end"] - s["start"] for s in vad_segs)

            t0 = time.perf_counter()
            emb = model.extract_embedding_from_pcm(pcm_raw, sr)
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            if emb is None:
                raise ValueError(
                    f"No active speech detected in '{label}' (try disabling VAD)."
                )
            vec = emb.detach().cpu().numpy().astype(np.float32)
            l2_norm = float(np.linalg.norm(vec))
            unit_vec = vec / (l2_norm + 1e-8)

            envelope = _compute_waveform_envelope(pcm_mono.squeeze(0).numpy())
            spec = _compute_fbank_spectrogram(pcm_mono, sr)

            return {
                "clip_id": clip_id,
                "label": label,
                "audio_url": f"/api/audio/{clip_id}",
                "sample_rate": int(sr),
                "duration": round(duration, 3),
                "active_speech_sec": round(active_speech, 3),
                "speech_ratio": round(
                    min(1.0, active_speech / max(duration, 1e-6)), 3
                ),
                "vad_segments": vad_segs,
                "waveform": envelope,
                "spectrogram": spec,
                "embed_dim": int(len(unit_vec)),
                "embed_norm": round(l2_norm, 3),
                "embedding_unit": unit_vec,
                "infer_ms": infer_ms,
            }

    def enroll(self, speaker_name: str, clip_id: str, wav_path: Path, label: str):
        with self.lock:
            info = self.analyze_clip(clip_id, wav_path, label)
            entry_id = f"gal_{uuid.uuid4().hex[:8]}"
            entry = {
                "id": entry_id,
                "speaker": speaker_name,
                "label": label,
                "clip_id": clip_id,
                "path": wav_path,
                "duration": info["duration"],
                "embedding": info["embedding_unit"],
                "infer_ms": info["infer_ms"],
            }
            self.gallery.append(entry)
            return entry

    def load_demo_gallery(self):
        with self.lock:
            self.gallery = []
            for clip in SPEAKER_CLIPS:
                p = SAMPLE_DIR / f"{clip['id']}.wav"
                if p.is_file():
                    self.enroll(clip["speaker"], clip["id"], p, clip["label"])

    def gallery_projection(self, query_vec=None, query_label="Query Probe"):
        with self.lock:
            items = [
                {
                    "id": e["id"],
                    "speaker": e["speaker"],
                    "label": e["label"],
                    "clip_id": e["clip_id"],
                    "audio_url": f"/api/audio/{e['clip_id']}",
                    "duration": e["duration"],
                }
                for e in self.gallery
            ]
            if not self.gallery:
                return {
                    "entries": [],
                    "speakers": [],
                    "points": [],
                    "centroids": [],
                    "matrix": {"labels": [], "speakers": [], "values": []},
                }

            mat = np.stack([e["embedding"] for e in self.gallery], axis=0)
            all_vecs = (
                np.vstack([mat, query_vec[None, :]])
                if query_vec is not None
                else mat
            )

            # 2D PCA projection on L2-normalized speaker embeddings
            n_samples = all_vecs.shape[0]
            if n_samples == 1:
                coords = np.zeros((1, 2), dtype=np.float32)
            elif n_samples == 2:
                pca = PCA(n_components=1)
                c1 = pca.fit_transform(all_vecs)
                coords = np.hstack([c1, np.zeros((2, 1), dtype=np.float32)])
            else:
                pca = PCA(n_components=2)
                coords = pca.fit_transform(all_vecs)

            # Normalize coordinates into [-1, 1] for crisp SVG plotting
            max_span = float(np.max(np.abs(coords))) or 1.0
            coords = coords / max_span

            unique_speakers = list(
                dict.fromkeys(e["speaker"] for e in self.gallery)
            )
            points = []
            for idx, e in enumerate(self.gallery):
                sim_to_query = (
                    round(float(np.dot(e["embedding"], query_vec)), 4)
                    if query_vec is not None
                    else None
                )
                points.append(
                    {
                        "id": e["id"],
                        "speaker": e["speaker"],
                        "label": e["label"],
                        "x": round(float(coords[idx, 0]), 4),
                        "y": round(float(coords[idx, 1]), 4),
                        "is_query": False,
                        "sim_to_query": sim_to_query,
                    }
                )
            if query_vec is not None:
                points.append(
                    {
                        "id": "query",
                        "speaker": "Query",
                        "label": query_label,
                        "x": round(float(coords[-1, 0]), 4),
                        "y": round(float(coords[-1, 1]), 4),
                        "is_query": True,
                        "sim_to_query": 1.0,
                    }
                )

            # Per-speaker 2D centroids for cluster halos
            centroids = []
            for spk in unique_speakers:
                pts = [p for p in points if not p["is_query"] and p["speaker"] == spk]
                cx = sum(p["x"] for p in pts) / len(pts)
                cy = sum(p["y"] for p in pts) / len(pts)
                centroids.append(
                    {"speaker": spk, "x": round(cx, 4), "y": round(cy, 4), "count": len(pts)}
                )

            # Pairwise cosine similarity matrix
            sim_mat = np.clip(all_vecs @ all_vecs.T, -1.0, 1.0)
            m_labels = [e["label"].split("·")[0].strip() + f" #{i + 1}" for i, e in enumerate(self.gallery)]
            m_spks = [e["speaker"] for e in self.gallery]
            if query_vec is not None:
                m_labels.append("★ Query")
                m_spks.append("Query")

            return {
                "entries": items,
                "speakers": unique_speakers,
                "points": points,
                "centroids": centroids,
                "matrix": {
                    "labels": m_labels,
                    "speakers": m_spks,
                    "values": np.round(sim_mat, 3).tolist(),
                },
            }

    def identify(self, clip_id: str, wav_path: Path, label: str):
        with self.lock:
            if not self.gallery:
                raise ValueError(
                    "Voiceprint gallery is empty. Enroll speakers or click 'Load Demo Gallery'."
                )
            probe = self.analyze_clip(clip_id, wav_path, label)
            q_vec = probe["embedding_unit"]

            # Score per speaker (both centroid cosine & max-utterance cosine)
            by_spk = {}
            for e in self.gallery:
                by_spk.setdefault(e["speaker"], []).append(e["embedding"])

            rankings = []
            for spk, vecs in by_spk.items():
                centroid = np.mean(np.stack(vecs, axis=0), axis=0)
                centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
                cos_centroid = float(np.dot(q_vec, centroid))
                cos_max = max(float(np.dot(q_vec, v)) for v in vecs)
                rankings.append(
                    {
                        "speaker": spk,
                        "cosine": round(cos_centroid, 4),
                        "cosine_max": round(cos_max, 4),
                        "score_01": round((cos_centroid + 1.0) / 2.0, 4),
                        "num_utterances": len(vecs),
                    }
                )
            rankings.sort(key=lambda r: r["cosine"], reverse=True)
            proj = self.gallery_projection(query_vec=q_vec, query_label=label)

            probe_payload = {
                k: v for k, v in probe.items() if k != "embedding_unit"
            }
            return {
                "probe": probe_payload,
                "rankings": rankings,
                "projection": proj,
            }

    def run_diarization(
        self,
        clip_id: str,
        wav_path: Path,
        label: str,
        window_secs: float = 1.5,
        period_secs: float = 0.75,
        min_duration: float = 0.25,
    ):
        with self.lock:
            model = self.speaker
            model.set_diarization_params(
                min_duration=float(min_duration),
                window_secs=float(window_secs),
                period_secs=float(period_secs),
            )
            pcm_raw, sr = _load_audio(
                str(wav_path), normalize=model.wavform_norm
            )
            pcm_mono = _to_mono_float(pcm_raw)
            duration = float(pcm_mono.size(1)) / float(sr)

            t0 = time.perf_counter()
            raw_segments = model.diarize(str(wav_path), utt=clip_id)
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            segments = []
            spk_totals = {}
            rttm_lines = []
            for utt, begin, end, spk_label in raw_segments:
                b = round(float(begin), 3)
                e = round(float(end), 3)
                dur = round(max(0.0, e - b), 3)
                spk_name = f"Speaker {int(spk_label) + 1}"
                segments.append(
                    {
                        "start": b,
                        "end": e,
                        "duration": dur,
                        "speaker_id": int(spk_label),
                        "speaker": spk_name,
                    }
                )
                spk_totals.setdefault(
                    int(spk_label),
                    {"speaker_id": int(spk_label), "speaker": spk_name, "duration": 0.0, "turns": 0},
                )
                spk_totals[int(spk_label)]["duration"] += dur
                spk_totals[int(spk_label)]["turns"] += 1
                rttm_lines.append(
                    f"SPEAKER {utt} 1 {b:.3f} {dur:.3f} <NA> <NA> {spk_label} <NA> <NA>"
                )

            total_speech = sum(s["duration"] for s in spk_totals.values()) or 1e-6
            speakers_summary = []
            for sid in sorted(spk_totals.keys()):
                item = spk_totals[sid]
                item["duration"] = round(item["duration"], 2)
                item["ratio"] = round(item["duration"] / total_speech, 4)
                speakers_summary.append(item)

            envelope = _compute_waveform_envelope(
                pcm_mono.squeeze(0).numpy(), n_bins=420
            )
            spec = _compute_fbank_spectrogram(pcm_mono, sr, max_frames=220)

            return {
                "clip_id": clip_id,
                "label": label,
                "audio_url": f"/api/audio/{clip_id}",
                "duration": round(duration, 3),
                "total_speech_sec": round(total_speech, 2),
                "num_speakers": len(speakers_summary),
                "num_turns": len(segments),
                "segments": segments,
                "speakers": speakers_summary,
                "rttm": "\n".join(rttm_lines),
                "waveform": envelope,
                "spectrogram": spec,
                "infer_ms": infer_ms,
            }


def create_app(initial_model: str = "vblinkf") -> Flask:
    ensure_samples(force=False)
    for clip in SPEAKER_CLIPS:
        AUDIO_REGISTRY[clip["id"]] = SAMPLE_DIR / f"{clip['id']}.wav"
    AUDIO_REGISTRY["conversation_3spk"] = SAMPLE_DIR / "conversation_3spk.wav"

    engine = EngineManager(initial_model=initial_model)

    app = Flask(__name__, static_folder=str(DEMO_DIR / "static"))
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MiB

    @app.route("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/api/status")
    def api_status():
        models = [
            {**m, "cached": _is_model_cached(m["key"])}
            for m in MODEL_CATALOG
        ]
        samples = [
            {
                "id": c["id"],
                "speaker": c["speaker"],
                "label": c["label"],
                "audio_url": f"/api/audio/{c['id']}",
            }
            for c in SPEAKER_CLIPS
        ]
        return jsonify(
            {
                "active_model": engine.active_model_key,
                "device": engine.device,
                "apply_vad": engine.apply_vad,
                "last_load_ms": engine.last_load_ms,
                "available_devices": _available_devices(),
                "models": models,
                "samples": samples,
                "diarization_sample": {
                    "id": "conversation_3spk",
                    "label": "3-Speaker Architecture Sync (~22s, Daniel + Samantha + Rishi)",
                    "audio_url": "/api/audio/conversation_3spk",
                },
                "gallery_count": len(engine.gallery),
                "wespeaker_version": wespeaker.__version__,
                "wespeaker_path": str(Path(wespeaker.__file__).resolve()),
                "torch_version": torch.__version__,
            }
        )

    @app.route("/api/config", methods=["POST"])
    def api_config():
        data = request.get_json(force=True, silent=True) or {}
        try:
            engine.configure(
                model_key=data.get("model"),
                device=data.get("device"),
                apply_vad=data.get("apply_vad"),
            )
            return jsonify(
                {
                    "ok": True,
                    "active_model": engine.active_model_key,
                    "device": engine.device,
                    "apply_vad": engine.apply_vad,
                    "last_load_ms": engine.last_load_ms,
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/audio/<clip_id>")
    def api_audio(clip_id: str):
        path = AUDIO_REGISTRY.get(clip_id)
        if not path or not path.is_file():
            return jsonify({"error": "Audio clip not found"}), 404
        return send_file(str(path), mimetype="audio/wav")

    @app.route("/api/verify", methods=["POST"])
    def api_verify():
        try:
            cid_a, path_a, label_a = _resolve_audio_input("file_a", "sample_a")
            cid_b, path_b, label_b = _resolve_audio_input("file_b", "sample_b")
            info_a = engine.analyze_clip(cid_a, path_a, label_a)
            info_b = engine.analyze_clip(cid_b, path_b, label_b)

            va = info_a.pop("embedding_unit")
            vb = info_b.pop("embedding_unit")
            raw_cos = float(np.clip(np.dot(va, vb), -1.0, 1.0))
            norm_score = (raw_cos + 1.0) / 2.0
            # Element-wise cosine contribution (sums to raw_cos)
            contrib = (va * vb).tolist()

            return jsonify(
                {
                    "ok": True,
                    "audio_a": info_a,
                    "audio_b": info_b,
                    "cosine": round(raw_cos, 4),
                    "score_01": round(norm_score, 4),
                    "embedding_a": np.round(va, 4).tolist(),
                    "embedding_b": np.round(vb, 4).tolist(),
                    "contribution": [round(float(x), 5) for x in contrib],
                    "device": engine.device,
                    "model": engine.active_model_key,
                    "apply_vad": engine.apply_vad,
                }
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/gallery", methods=["GET"])
    def api_gallery():
        return jsonify({"ok": True, **engine.gallery_projection()})

    @app.route("/api/gallery/load_demo", methods=["POST"])
    def api_gallery_load_demo():
        try:
            t0 = time.perf_counter()
            engine.load_demo_gallery()
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            return jsonify(
                {"ok": True, "elapsed_ms": elapsed, **engine.gallery_projection()}
            )
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/gallery/enroll", methods=["POST"])
    def api_gallery_enroll():
        try:
            speaker_name = request.form.get("speaker", "").strip()
            if not speaker_name:
                raise ValueError("Please provide a speaker name.")
            cid, path, label = _resolve_audio_input("file", "sample")
            custom_label = request.form.get("label", "").strip() or f"{speaker_name} · {label}"
            engine.enroll(speaker_name, cid, path, custom_label)
            return jsonify({"ok": True, **engine.gallery_projection()})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/gallery/<entry_id>", methods=["DELETE"])
    def api_gallery_delete(entry_id: str):
        with engine.lock:
            engine.gallery = [e for e in engine.gallery if e["id"] != entry_id]
        return jsonify({"ok": True, **engine.gallery_projection()})

    @app.route("/api/gallery/clear", methods=["POST"])
    def api_gallery_clear():
        with engine.lock:
            engine.gallery = []
        return jsonify({"ok": True, **engine.gallery_projection()})

    @app.route("/api/gallery/identify", methods=["POST"])
    def api_gallery_identify():
        try:
            cid, path, label = _resolve_audio_input("file", "sample")
            result = engine.identify(cid, path, label)
            return jsonify({"ok": True, **result})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/diarize", methods=["POST"])
    def api_diarize():
        try:
            cid, path, label = _resolve_audio_input("file", "sample")
            window_secs = float(request.form.get("window_secs", 1.5))
            period_secs = float(request.form.get("period_secs", 0.75))
            min_duration = float(request.form.get("min_duration", 0.25))
            result = engine.run_diarization(
                cid,
                path,
                label,
                window_secs=window_secs,
                period_secs=period_secs,
                min_duration=min_duration,
            )
            return jsonify({"ok": True, **result})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    return app


def main():
    parser = argparse.ArgumentParser(
        description="Launch WeSpeaker Studio interactive local demo."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8501, help="Bind port")
    parser.add_argument(
        "--model",
        default="vblinkf",
        choices=sorted(Hub.Assets.keys()),
        help="Initial pretrained WeSpeaker model to load",
    )
    args = parser.parse_args()
    app = create_app(initial_model=args.model)
    print(
        f"\n  WeSpeaker Studio v{wespeaker.__version__} running at "
        f"http://{args.host}:{args.port} (model={args.model})\n"
    )
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
