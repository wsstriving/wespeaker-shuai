# Python Package & CLI Guide

## Installation

Install directly from GitHub:

```sh
pip install git+https://github.com/wenet-e2e/wespeaker.git
```

For editable development installation (with optional extra groups such as
`train`, `onnx`, `diar`, `frontends`, `test`, or `dev`):

```sh
git clone https://github.com/wenet-e2e/wespeaker.git
cd wespeaker
pip install -e ".[dev]"
```

## Command-Line Usage

```sh
# 1. Extract a single utterance embedding to a text file
wespeaker --task embedding --audio_file audio.wav --output_file embedding.txt

# 2. Extract embeddings for a Kaldi wav.scp into output.ark + output.scp
wespeaker --task embedding_kaldi --wav_scp wav.scp --output_file /path/to/embedding

# 3. Compute normalized cosine similarity in [0, 1] between two audios
wespeaker --task similarity --audio_file audio1.wav --audio_file2 audio2.wav

# 4. Run speaker diarization on CPU, CUDA, or Apple Silicon MPS
wespeaker --task diarization --audio_file audio.wav
wespeaker --task diarization --audio_file audio.wav --device cuda:0
wespeaker --task diarization --audio_file audio.wav --device mps

# 5. Batch speaker diarization from wav.scp -> RTTM file
wespeaker --task diarization_list --wav_scp wav.scp --output_file output.rttm
```

### CLI Options Reference

Run `wespeaker -h` for the full argument list. Key options:

| Option | Default | Description |
|---|---|---|
| `-t`, `--task` | `embedding` | Task type: `embedding`, `embedding_kaldi`, `similarity`, `diarization`, `diarization_list` |
| `-l`, `--language` | `chinese` | Default pretrained model language (`chinese` or `english`) |
| `-p`, `--pretrain` | `""` | Path to a local directory containing `avg_model.pt` and `config.yaml` |
| `--campplus` | `False` | Use DAMO [`campplus_cn_common_200k`](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/summary) |
| `--eres2net` | `False` | Use DAMO [`eres2net_cn_common_200k`](https://www.modelscope.cn/models/iic/speech_eres2net_sv_zh-cn_16k-common/summary) |
| `--vblinkp` | `False` | Use `SimAM_ResNet34_ASP` pretrained on VoxBlink2 |
| `--vblinkf` | `False` | Use `SimAM_ResNet34_ASP` pretrained on VoxBlink2 and fine-tuned on VoxCeleb2 |
| `--w2vbert2_mfa` | `False` | Use the [W2V-BERT2-LoRA-Adapter-MFA](https://www.arxiv.org/pdf/2510.04213) model |
| `--device` | `cpu` | PyTorch device string (`cpu`, `cuda`, `cuda:0`, `mps`, etc.) |
| `--audio_file` | `None` | Primary input audio file path |
| `--audio_file2` | `None` | Second input audio file path (required for `--task similarity`) |
| `--wav_scp` | `None` | Input Kaldi `wav.scp` (`<utt_id> <wav_path>` per line) |
| `--resample_rate` | `16000` | Target sampling rate in Hz |
| `--vad` | `False` | Enable Silero VAD silence trimming before embedding extraction |
| `--output_file` | `None` | Output path (for `embedding_kaldi`, writes `<output_file>.ark` and `.scp`) |
| `--diar_min_duration` | `0.255` | Minimum VAD speech segment duration (seconds) for diarization |
| `--diar_window_secs` | `1.5` | Sliding subsegment window length (seconds) |
| `--diar_period_secs` | `0.75` | Sliding subsegment hop length (seconds) |
| `--diar_frame_shift` | `10` | Fbank frame shift (milliseconds) |
| `--diar_emb_bs` | `32` | Batch size for subsegment embedding extraction |
| `--diar_subseg_cmn` | `True` | Apply CMN per subsegment (`true`/`false`, `1`/`0`) |

### Pretrained Model Cache & Local Directories

Downloaded pretrained models are cached under `$WESPEAKER_HOME` (default:
`~/.wespeaker/<model_key>/`). You can find additional checkpoints in
[Pretrained Models](pretrained.md).

> **Note:** When loading a local directory via `-p` / `--pretrain` or
> `wespeaker.load_model('/path/to/dir')`, ensure the directory contains
> `avg_model.pt` and `config.yaml`.

Built-in Hub shortcuts:
* `chinese`: `ResNet34_LM` pretrained on CN-Celeb
* `english`: `ResNet221_LM` pretrained on VoxCeleb
* `campplus` / `eres2net`: DAMO 200k-speaker models (automatically configured
  with `wavform_norm=True` and `window_type='povey'` in both CLI and Python API)
* `vblinkp` / `vblinkf`: VoxBlink2 `SimAM_ResNet34_ASP` models
* `w2vbert2_mfa`: W2V-BERT 2.0 + Adapter MFA model

## Python Programming Usage

### High-Level `Speaker` Interface

```python
import torch
import wespeaker

# Load by Hub name or local model directory
model = wespeaker.load_model('chinese')
model.set_device('cuda:0')       # supports 'cpu', 'cuda:0', 'mps'
model.set_vad(True)              # optional Silero VAD (lazy-loaded on first use)

# 1. Extract embeddings from file, in-memory PCM tensor, or Kaldi wav.scp
embedding = model.extract_embedding('audio.wav')
pcm = torch.randn(1, 16000)      # [channels, num_samples]
embedding_pcm = model.extract_embedding_from_pcm(pcm, sample_rate=16000)
utt_names, embeddings = model.extract_embedding_list('wav.scp')

# 2. Speaker verification (normalized cosine similarity in [0, 1])
similarity = model.compute_similarity('audio1.wav', 'audio2.wav')

# 3. Speaker enrollment & identification
model.register('spk1', 'spk1_audio1.wav')
model.register('spk2', 'spk2_audio1.wav')
result = model.recognize('spk1_audio2.wav')
# {'name': 'spk1', 'confidence': 0.89}

# 4. Speaker diarization & RTTM export
model.set_diarization_params(min_duration=0.255, window_secs=1.5,
                             period_secs=0.75, batch_size=32, subseg_cmn=True)
diar_result = model.diarize('audio.wav', utt='meeting_01')
model.make_rttm(diar_result, 'meeting_01.rttm')
```

### Low-Level PyTorch `nn.Module` Interface

If you want to embed a pretrained WeSpeaker backbone directly inside your own
PyTorch training/fine-tuning pipeline, use `load_model_pt()`:

```python
import wespeaker

pt_model = wespeaker.load_model_pt('english')  # returns torch.nn.Module in eval()
```

*(Note: `wespeaker.load_model_local(model_dir)` is kept as a deprecated alias
for `wespeaker.load_model(model_dir)` for backwards compatibility.)*
