# Copyright (c) 2023 Binbin Zhang (binbzha@qq.com)
#                    Shuai Wang (wsstriving@gmail.com)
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

import logging
import os
import sys
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from tqdm import tqdm
import yaml

from wespeaker.cli.hub import Hub
from wespeaker.cli.utils import get_args
from wespeaker.diar.make_rttm import merge_segments
from wespeaker.diar.utils import subsegment
from wespeaker.models.speaker_model import (
    build_speaker_model_from_config,
    extract_embedding_from_outputs,
)
from wespeaker.utils.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)

# Pretrained Hub models that expect normalized waveforms and Povey windowing
_HUB_PREPROCESSING_PRESETS: Dict[str, Tuple[bool, str]] = {
    'campplus': (True, 'povey'),
    'eres2net': (True, 'povey'),
}


def _load_audio(audio_path: str,
                normalize: bool = True) -> Tuple[torch.Tensor, int]:
    """Load an audio file into a ``[C, T]`` tensor, falling back to soundfile.

    Handles torchaudio >= 2.9 environments where ``torchaudio.load`` requires
    ``torchcodec`` by transparently falling back to ``soundfile``.
    """
    try:
        return torchaudio.load(audio_path, normalize=normalize)
    except (ImportError, RuntimeError):
        import soundfile as sf

        dtype = 'float32' if normalize else 'int16'
        data, sample_rate = sf.read(audio_path, dtype=dtype, always_2d=True)
        # sf.read returns (T, C); transpose to (C, T) matching torchaudio.load
        pcm = torch.from_numpy(np.ascontiguousarray(data.T))
        return pcm, int(sample_rate)


def _to_mono_float(pcm: torch.Tensor) -> torch.Tensor:
    """Convert waveform tensor to 2D mono float32 ``[1, T]``."""
    if pcm.dim() == 1:
        pcm = pcm.unsqueeze(0)
    wav = pcm.to(torch.float32)
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav


def _to_vad_normalized_wav(pcm: torch.Tensor) -> torch.Tensor:
    """Prepare a float32 ``[1, T]`` waveform in ``[-1, 1]`` for Silero VAD."""
    orig_dtype = pcm.dtype
    wav = _to_mono_float(pcm)
    if orig_dtype == torch.int16:
        wav = wav / 32768.0
    elif orig_dtype == torch.int32:
        wav = wav / 2147483648.0
    elif orig_dtype == torch.uint8:
        wav = (wav - 128.0) / 128.0
    else:
        max_abs = float(wav.abs().max().item()) if wav.numel() > 0 else 0.0
        if max_abs > 1.0:
            wav = wav / max_abs
    return wav


class Speaker:
    """High-level interface for speaker verification, identification, and diarization.

    Wraps a WeSpeaker PyTorch model loaded from a pretrained Hub bundle or a
    local model directory (containing ``config.yaml`` and ``avg_model.pt``).
    Heavy optional components such as Silero VAD are lazily initialized only
    when needed.

    Args:
        model_dir: Path to a local model directory containing ``config.yaml``
            and ``avg_model.pt``.
    """

    def __init__(self, model_dir: str):
        self.model = load_model_pt(model_dir)
        self._vad = None
        self.table: Dict[str, torch.Tensor] = {}
        self.resample_rate: int = 16000
        self.apply_vad: bool = False
        self.device = torch.device('cpu')
        self.wavform_norm: bool = False
        self.window_type: str = 'hamming'

        # diarization params
        self.diar_min_duration: float = 0.255
        self.diar_window_secs: float = 1.5
        self.diar_period_secs: float = 0.75
        self.diar_frame_shift: int = 10
        self.diar_batch_size: int = 32
        self.diar_subseg_cmn: bool = True

    @property
    def vad(self):
        """Lazily load the Silero VAD model on first use."""
        if self._vad is None:
            from silero_vad import load_silero_vad
            self._vad = load_silero_vad()
        return self._vad

    @vad.setter
    def vad(self, value) -> None:
        self._vad = value

    def set_wavform_norm(self, wavform_norm: bool) -> None:
        """Enable or disable waveform normalization in ``torchaudio.load``."""
        self.wavform_norm = wavform_norm

    def set_window_type(self, window_type: str) -> None:
        """Set the Kaldi Fbank analysis window (e.g. ``'hamming'``, ``'povey'``)."""
        self.window_type = window_type

    def set_resample_rate(self, resample_rate: int) -> None:
        """Set the target sampling rate (Hz) used before feature extraction."""
        self.resample_rate = resample_rate

    def set_vad(self, apply_vad: bool) -> None:
        """Enable or disable Silero VAD silence removal before extraction."""
        self.apply_vad = apply_vad

    def set_device(self, device: str) -> None:
        """Move the underlying model and subsequent inference tensors to ``device``.

        Args:
            device: PyTorch device specifier (e.g. ``'cpu'``, ``'cuda:0'``, ``'mps'``).
        """
        self.device = torch.device(device)
        self.model = self.model.to(self.device)

    def set_diarization_params(self,
                               min_duration: float = 0.255,
                               window_secs: float = 1.5,
                               period_secs: float = 0.75,
                               frame_shift: int = 10,
                               batch_size: int = 32,
                               subseg_cmn: bool = True) -> None:
        """Configure sliding-window and batching parameters for diarization.

        Args:
            min_duration: Minimum speech segment duration (seconds) after VAD.
            window_secs: Subsegment sliding window length (seconds).
            period_secs: Subsegment hop / shift length (seconds).
            frame_shift: Fbank frame shift in milliseconds.
            batch_size: Mini-batch size for subsegment embedding extraction.
            subseg_cmn: If ``True``, apply CMN independently per subsegment.
        """
        self.diar_min_duration = min_duration
        self.diar_window_secs = window_secs
        self.diar_period_secs = period_secs
        self.diar_frame_shift = frame_shift
        self.diar_batch_size = batch_size
        self.diar_subseg_cmn = subseg_cmn

    def compute_features(self,
                         wavform: torch.Tensor,
                         sample_rate: int = 16000,
                         cmn: bool = True) -> torch.Tensor:
        """Extract acoustic or neural-frontend features on ``self.device``.

        Args:
            wavform: Mono waveform tensor of shape ``(1, T)``.
            sample_rate: Sampling rate of ``wavform`` in Hz.
            cmn: Whether to apply cepstral mean normalization (fbank only).

        Returns:
            Feature tensor allocated on ``self.device`` ready for ``self.model``.
        """
        if self.model.frontend_type == 'fbank':
            feat = kaldi.fbank(wavform.cpu(),
                               num_mel_bins=80,
                               frame_length=25,
                               frame_shift=10,
                               sample_frequency=sample_rate,
                               window_type=self.window_type)  # [T, D]
            if cmn:
                feat = feat - torch.mean(feat, dim=0)
            feat = feat.unsqueeze(0).to(self.device)  # [1, T, D]
        else:
            wavform_dev = wavform.to(self.device)
            wavform_lens = torch.LongTensor([wavform_dev.shape[1]]).repeat(
                wavform_dev.shape[0]).to(self.device)
            with torch.no_grad():
                feat, _ = self.model.frontend(wavform_dev, wavform_lens)
        return feat

    def extract_embedding_from_feats(self,
                                     fbanks: List[np.ndarray],
                                     batch_size: int,
                                     subseg_cmn: bool) -> np.ndarray:
        if not fbanks:
            return np.empty((0, 0), dtype=np.float32)
        fbanks_array = np.stack(fbanks)
        if subseg_cmn:
            fbanks_array = fbanks_array - np.mean(
                fbanks_array, axis=1, keepdims=True)
        embeddings = []
        fbanks_tensor = torch.from_numpy(fbanks_array).to(self.device)
        for i in tqdm(range(0, fbanks_tensor.shape[0], batch_size)):
            batch_feats = fbanks_tensor[i:i + batch_size]
            with torch.no_grad():
                batch_embs = extract_embedding_from_outputs(
                    self.model(batch_feats))
            embeddings.append(batch_embs.detach().cpu().numpy())
        return np.vstack(embeddings)

    def extract_embedding(self, audio_path: str) -> Optional[torch.Tensor]:
        """Extract a speaker embedding tensor from an audio file.

        Args:
            audio_path: Path to an audio file readable by ``torchaudio.load``.

        Returns:
            1D CPU ``torch.Tensor`` of shape ``(embed_dim,)``, or ``None`` if
            VAD is enabled and no speech segments are detected.
        """
        pcm, sample_rate = _load_audio(audio_path,
                                       normalize=self.wavform_norm)
        return self.extract_embedding_from_pcm(pcm, sample_rate)

    def extract_embedding_from_pcm(
        self, pcm: torch.Tensor, sample_rate: int
    ) -> Optional[torch.Tensor]:
        """Extract a speaker embedding from an in-memory PCM waveform tensor.

        Multi-channel inputs are downmixed to mono, resampled to
        ``self.resample_rate`` when necessary, and optionally trimmed with
        Silero VAD (normalized to ``[-1, 1]`` float32 for VAD while keeping
        the caller's original PCM scaling for Fbank extraction).

        Args:
            pcm: Waveform tensor of shape ``(C, T)`` or ``(T,)``.
            sample_rate: Sampling rate of ``pcm`` in Hz.

        Returns:
            1D CPU ``torch.Tensor`` of shape ``(embed_dim,)``, or ``None`` if
            VAD detects no speech.
        """
        if self.apply_vad:
            from silero_vad import get_speech_timestamps

            vad_sample_rate = 16000
            wav = _to_vad_normalized_wav(pcm)
            if sample_rate != vad_sample_rate:
                wav = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=vad_sample_rate)(wav)
            segments = get_speech_timestamps(wav,
                                             self.vad,
                                             return_seconds=True)
            if not segments:
                return None
            mono_pcm = _to_mono_float(pcm)
            chunks = []
            for segment in segments:
                start = int(segment['start'] * sample_rate)
                end = int(segment['end'] * sample_rate)
                if end > start:
                    chunks.append(mono_pcm[:, start:end])
            if not chunks:
                return None
            pcm = torch.cat(chunks, dim=1)
        else:
            pcm = _to_mono_float(pcm)

        if sample_rate != self.resample_rate:
            pcm = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=self.resample_rate)(pcm)
        feats = self.compute_features(pcm,
                                      sample_rate=self.resample_rate,
                                      cmn=True)
        with torch.no_grad():
            outputs = extract_embedding_from_outputs(self.model(feats))
        embedding = outputs[0].to(torch.device('cpu'))
        return embedding

    def extract_embedding_list(
        self, scp_path: str
    ) -> Tuple[List[str], List[Optional[np.ndarray]]]:
        names = []
        embeddings = []
        with open(scp_path, 'r', encoding='utf-8') as read_scp:
            for line in tqdm(read_scp):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    logger.warning("Skipping malformed scp line: %s", line)
                    continue
                name, wav_path = parts
                embedding = self.extract_embedding(wav_path)
                if embedding is None:
                    logger.warning(
                        "No speech / embedding extracted for '%s' (%s), "
                        "skipping.", name, wav_path
                    )
                    continue
                names.append(name)
                embeddings.append(embedding.detach().cpu().numpy())
        return names, embeddings

    def compute_similarity(self, audio_path1: str, audio_path2: str) -> float:
        """Compute normalized cosine similarity in ``[0, 1]`` for two audio files."""
        e1 = self.extract_embedding(audio_path1)
        e2 = self.extract_embedding(audio_path2)
        if e1 is None or e2 is None:
            return 0.0
        return self.cosine_similarity(e1, e2)

    def cosine_similarity(self, e1: torch.Tensor, e2: torch.Tensor) -> float:
        """Return cosine similarity rescaled from ``[-1, 1]`` to ``[0, 1]``.

        Returns ``0.5`` if either input vector has zero L2 norm.
        """
        e1_flat = e1.reshape(-1).to(torch.float32)
        e2_flat = e2.reshape(-1).to(torch.float32)
        denom = torch.norm(e1_flat) * torch.norm(e2_flat)
        if denom.item() == 0.0:
            return 0.5
        cosine_score = (torch.dot(e1_flat, e2_flat) / denom).item()
        return (cosine_score + 1.0) / 2.0  # normalize: [-1, 1] => [0, 1]

    def register(self, name: str, audio_path: str) -> None:
        """Enroll a speaker embedding under ``name`` in ``self.table``."""
        if name in self.table:
            logger.warning("Speaker '%s' already registered, ignoring.", name)
            return
        embedding = self.extract_embedding(audio_path)
        if embedding is None:
            logger.warning(
                "Failed to extract speech embedding for '%s' (%s); "
                "not registered.", name, audio_path
            )
            return
        self.table[name] = embedding

    def recognize(self, audio_path: str) -> Dict[str, object]:
        """Identify the closest enrolled speaker in ``self.table``.

        Returns:
            Dict with keys ``'name'`` (str) and ``'confidence'`` (float in
            ``[0, 1]``).
        """
        q = self.extract_embedding(audio_path)
        best_score = 0.0
        best_name = ''
        if q is not None:
            for name, e in self.table.items():
                if e is None:
                    continue
                score = self.cosine_similarity(q, e)
                if best_score < score:
                    best_score = score
                    best_name = name
        return {'name': best_name, 'confidence': best_score}

    def diarize(self, audio_path: str, utt: str = "unk"):
        if self.model.frontend_type != 'fbank':
            raise ValueError(
                "Diarization only supports 'fbank' frontend, got "
                f"'{self.model.frontend_type}'."
            )
        from silero_vad import get_speech_timestamps
        try:
            from wespeaker.diar.umap_clusterer import cluster
        except ImportError:
            logger.warning(
                "umap-learn / hdbscan not installed; falling back to "
                "spectral clustering for diarization."
            )
            from wespeaker.diar.spectral_clusterer import cluster

        pcm_raw, sample_rate = _load_audio(audio_path,
                                           normalize=self.wavform_norm)
        vad_wav = _to_vad_normalized_wav(pcm_raw)
        if sample_rate != 16000:
            vad_wav = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=16000)(vad_wav)

        # 1. VAD
        vad_segments = get_speech_timestamps(vad_wav,
                                             self.vad,
                                             return_seconds=True)
        if not vad_segments:
            return []

        pcm = _to_mono_float(pcm_raw)
        if sample_rate != self.resample_rate:
            pcm = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=self.resample_rate)(pcm)
            sample_rate = self.resample_rate

        # 2. Extract fbanks
        subsegs, subseg_fbanks = [], []
        window_fs = int(self.diar_window_secs * 1000) // self.diar_frame_shift
        period_fs = int(self.diar_period_secs * 1000) // self.diar_frame_shift
        for item in vad_segments:
            begin, end = item['start'], item['end']
            if end - begin >= self.diar_min_duration:
                begin_idx = int(begin * sample_rate)
                end_idx = int(end * sample_rate)
                if end_idx <= begin_idx:
                    continue
                tmp_wavform = pcm[:, begin_idx:end_idx]
                fbank = self.compute_features(tmp_wavform,
                                              sample_rate=sample_rate,
                                              cmn=False)
                tmp_subsegs, tmp_subseg_fbanks = subsegment(
                    fbank=fbank.squeeze(0).cpu().numpy(),
                    seg_id="{:08d}-{:08d}".format(int(begin * 1000),
                                                  int(end * 1000)),
                    window_fs=window_fs,
                    period_fs=period_fs,
                    frame_shift=self.diar_frame_shift)
                subsegs.extend(tmp_subsegs)
                subseg_fbanks.extend(tmp_subseg_fbanks)

        if not subseg_fbanks:
            return []

        # 3. Extract embeddings
        embeddings = self.extract_embedding_from_feats(subseg_fbanks,
                                                       self.diar_batch_size,
                                                       self.diar_subseg_cmn)

        # 4. Cluster
        subseg2label = []
        try:
            labels = cluster(embeddings)
        except ImportError as exc:
            logger.warning(
                "UMAP/HDBSCAN clustering unavailable (%s); falling back to "
                "spectral clustering.",
                exc,
            )
            from wespeaker.diar.spectral_clusterer import (
                cluster as spectral_cluster,
            )
            labels = spectral_cluster(embeddings)
        for (_subseg, _label) in zip(subsegs, labels):
            begin_ms, _, begin_frames, end_frames = _subseg.split('-')
            begin = (int(begin_ms) +
                     int(begin_frames) * self.diar_frame_shift) / 1000.0
            end = (int(begin_ms) +
                   int(end_frames) * self.diar_frame_shift) / 1000.0
            subseg2label.append([begin, end, _label])

        # 5. Merge segments
        merged_segment_to_labels = merge_segments({utt: subseg2label})
        return merged_segment_to_labels

    def diarize_list(self, scp_path: str):
        utts = []
        segment2labels = []
        with open(scp_path, 'r', encoding='utf-8') as read_scp:
            for line in tqdm(read_scp):
                line = line.strip()
                if not line:
                    continue
                utt, wav_path = line.split(maxsplit=1)
                utts.append(utt)
                segment2label = self.diarize(wav_path, utt)
                segment2labels.append(segment2label)
        return utts, segment2labels

    def make_rttm(self, merged_segment_to_labels, outfile: str) -> None:
        with open(outfile, 'w', encoding='utf-8') as fout:
            for (utt, begin, end, label) in merged_segment_to_labels:
                fout.write(
                    "SPEAKER {} {} {:.3f} {:.3f} <NA> <NA> {} <NA> <NA>\n".
                    format(utt, 1, float(begin),
                           float(end) - float(begin), label))


def load_or_download(model_name_or_path: str) -> str:
    """Resolve a local model directory or download a pretrained Hub bundle.

    Existing local directories take precedence over Hub asset names.
    """
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    if model_name_or_path in Hub.Assets:
        return Hub.get_model(model_name_or_path)
    return model_name_or_path


def load_model(model_name_or_path: str) -> Speaker:
    """Load a high-level :class:`Speaker` instance from a Hub key or local path.

    Automatically applies known preprocessing presets (e.g. ``wavform_norm``
    and ``window_type='povey'`` for ``'campplus'`` and ``'eres2net'``) so
    Python API behavior matches the ``wespeaker`` CLI.

    Args:
        model_name_or_path: Hub shortcut (``'chinese'``, ``'english'``,
            ``'campplus'``, ``'eres2net'``, ``'vblinkp'``, ``'vblinkf'``,
            ``'w2vbert2_mfa'``) or path to a local model directory.

    Returns:
        Configured :class:`Speaker` instance.
    """
    model_dir = load_or_download(model_name_or_path)
    speaker = Speaker(model_dir)
    if model_name_or_path in _HUB_PREPROCESSING_PRESETS:
        wavform_norm, window_type = _HUB_PREPROCESSING_PRESETS[
            model_name_or_path
        ]
        speaker.set_wavform_norm(wavform_norm)
        speaker.set_window_type(window_type)
    return speaker


def load_model_local(model_dir: str) -> Speaker:
    """Deprecated alias for :func:`load_model` kept for backwards compatibility."""
    warnings.warn(
        "wespeaker.load_model_local() is deprecated; use "
        "wespeaker.load_model(model_dir) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return load_model(model_dir)


# Load the pytorch pt model which contains all the details.
# And we can use the pt model as a third party pytorch nn.Module for training
def load_model_pt(model_name_or_path: str):
    """Load a WeSpeaker PyTorch ``nn.Module`` from a model name or directory.

    The model directory must contain:
      - ``config.yaml``: the model config file
      - ``avg_model.pt``: the pytorch checkpoint file
    """
    model_dir = load_or_download(model_name_or_path)
    required_files = ['config.yaml', 'avg_model.pt']
    for file in required_files:
        if not os.path.exists(os.path.join(model_dir, file)):
            raise FileNotFoundError(f"{file} not found in {model_dir}")
    # Read config file safely
    with open(os.path.join(model_dir, 'config.yaml'), 'r',
              encoding='utf-8') as f:
        config = yaml.safe_load(f)
    logger.debug("Loaded model config from %s: %s", model_dir, config)
    model = build_speaker_model_from_config(config, init_frontend=True)
    load_checkpoint(model, os.path.join(model_dir, 'avg_model.pt'))
    model.eval()
    return model


def _validate_cli_args(args) -> None:
    if args.task == 'embedding':
        if not args.audio_file or not args.output_file:
            raise ValueError(
                "--audio_file and --output_file are required for "
                "--task embedding."
            )
    elif args.task == 'embedding_kaldi':
        if not args.wav_scp or not args.output_file:
            raise ValueError(
                "--wav_scp and --output_file are required for "
                "--task embedding_kaldi."
            )
    elif args.task == 'similarity':
        if not args.audio_file or not args.audio_file2:
            raise ValueError(
                "--audio_file and --audio_file2 are required for "
                "--task similarity."
            )
    elif args.task == 'diarization':
        if not args.audio_file:
            raise ValueError(
                "--audio_file is required for --task diarization."
            )
    elif args.task == 'diarization_list':
        if not args.wav_scp or not args.output_file:
            raise ValueError(
                "--wav_scp and --output_file are required for "
                "--task diarization_list."
            )


def main():
    args = get_args()
    try:
        _validate_cli_args(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.pretrain == "":
        if args.campplus:
            model = load_model("campplus")
        elif args.eres2net:
            model = load_model("eres2net")
        elif args.vblinkp:
            model = load_model("vblinkp")
        elif args.vblinkf:
            model = load_model("vblinkf")
        elif args.w2vbert2_mfa:
            model = load_model("w2vbert2_mfa")
        else:
            model = load_model(args.language)
    else:
        model = load_model(args.pretrain)
    model.set_resample_rate(args.resample_rate)
    model.set_vad(args.vad)
    model.set_device(args.device)
    model.set_diarization_params(min_duration=args.diar_min_duration,
                                 window_secs=args.diar_window_secs,
                                 period_secs=args.diar_period_secs,
                                 frame_shift=args.diar_frame_shift,
                                 batch_size=args.diar_emb_bs,
                                 subseg_cmn=args.diar_subseg_cmn)
    if args.task == 'embedding':
        embedding = model.extract_embedding(args.audio_file)
        if embedding is not None:
            np.savetxt(args.output_file, embedding.detach().cpu().numpy())
            print('Succeed, see {}'.format(args.output_file))
        else:
            print('Fails to extract embedding', file=sys.stderr)
            sys.exit(1)
    elif args.task == 'embedding_kaldi':
        import kaldiio

        names, embeddings = model.extract_embedding_list(args.wav_scp)
        embed_ark = args.output_file + ".ark"
        embed_scp = args.output_file + ".scp"
        with kaldiio.WriteHelper('ark,scp:' + embed_ark + "," +
                                 embed_scp) as writer:
            for name, embedding in zip(names, embeddings):
                writer(name, embedding)
    elif args.task == 'similarity':
        print(model.compute_similarity(args.audio_file, args.audio_file2))
    elif args.task == 'diarization':
        diar_result = model.diarize(args.audio_file)
        if args.output_file is None:
            for (_, start, end, spkid) in diar_result:
                print("{:.3f}\t{:.3f}\t{:d}".format(start, end, spkid))
        else:
            model.make_rttm(diar_result, args.output_file)
    elif args.task == 'diarization_list':
        _, segment2labels = model.diarize_list(args.wav_scp)
        flattened = [seg for utt_segs in segment2labels for seg in utt_segs]
        model.make_rttm(flattened, args.output_file)
    else:
        print('Unsupported task {}'.format(args.task), file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
