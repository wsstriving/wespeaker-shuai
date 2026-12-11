# Architecture & Developer Guide

This guide explains WeSpeaker's codebase layout, end-to-end data flow,
extension points, and engineering invariants for contributors and maintainers.

## 1. Repository Layout

```text
wespeaker/
├── wespeaker/                  # Installable Python package
│   ├── __init__.py             # Lightweight lazy public exports & __version__
│   ├── _version.py             # Single source of truth for package version
│   ├── cli/                    # End-user Python API & `wespeaker` CLI
│   │   ├── speaker.py          # Speaker class, load_model(), load_model_pt()
│   │   ├── hub.py              # Pretrained model registry & safe downloader
│   │   └── utils.py            # CLI argument parser
│   ├── models/                 # Speaker backbones, pooling, and margin heads
│   │   ├── speaker_model.py    # Lazy model registry & config builder
│   │   ├── pooling_layers.py   # TAP, TSDP, TSTP, ASTP, ASP, MHASTP, XI, U³-xi
│   │   ├── projections.py      # ArcMargin, AddMargin, SphereFace2, HAM, ...
│   │   ├── redimnet_blocks.py  # Shared blocks for ReDimNet & ReDimNet2
│   │   └── *.py                # XVEC, ResNet, ECAPA, CAM++, ERes2Net, ...
│   ├── frontend/               # Feature & pretrained speech frontends
│   │   ├── __init__.py         # LazyFrontendDict (optional-dep safe)
│   │   └── {s3prl,tfmel,w2vbert,whisper_encoder}.py
│   ├── dataset/                # Streaming shard/raw/feat datasets & SpecAug
│   ├── bin/                    # Training, extraction, scoring, export, PLDA
│   ├── diar/                   # Speaker diarization pipeline & shared utils
│   ├── ssl/                    # Self-supervised learning (DINO, MoCo, SimCLR)
│   └── utils/                  # Checkpointing, schedulers, metrics, PLDA
├── tools/                      # Offline Kaldi/shard/LMDB/LoRA data scripts
├── examples/                   # Dataset recipes (VoxCeleb, CNCeleb, SRE, ...)
├── runtime/                    # C++ ONNXRuntime / MNN & Triton servers
├── docs/                       # Sphinx & Markdown documentation
└── tests/                      # Automated pytest unit & compatibility suite
```

## 2. End-to-End Architecture

### Training Pipeline (`wespeaker/bin/train.py`)

```text
shard.list / raw.list / feat.list
   └─▶ Dataset (wespeaker/dataset/dataset.py)
        ├─ url_opener / tar_file_and_group / parse_raw
        ├─ filter -> shuffle -> spk_to_id -> resample -> speed_perturb
        ├─ random_chunk -> add_reverb_noise (LMDB) -> compute_fbank (if fbank)
   └─▶ Executor (wespeaker/utils/executor.py)
        ├─ [optional] model.frontend(wavs, wavs_len)   # s3prl / w2vbert / ...
        ├─ apply_cmvn -> spec_aug (gradient-preserving mask)
        ├─ backbone(features) -> extract_embedding_from_outputs()
        ├─ projection(embeds, [var,] targets) -> CrossEntropy / SphereFace2
        └─ AMP GradScaler + LR scheduler + MarginScheduler
```

### Inference & CLI Pipeline (`wespeaker/cli/speaker.py`)

```text
audio_path / pcm
   └─▶ [optional] Silero VAD (lazy-loaded on first use, normalized float32)
   └─▶ mono float32 + resample to self.resample_rate (default 16 kHz)
   └─▶ compute_features(): kaldi.fbank (CPU -> device) or model.frontend (device)
   └─▶ self.model(feats) -> extract_embedding_from_outputs() -> CPU embedding
```

## 3. Extension Points

### Registering a Custom Speaker Model

Built-in models are resolved lazily by prefix in
`wespeaker/models/speaker_model.py`. External users and experiments can
register custom models at runtime without modifying library code:

```python
import torch.nn as nn
from wespeaker.models.speaker_model import (
    get_speaker_model,
    register_speaker_model,
)

@register_speaker_model("MyCustomNet")
class MyCustomNet(nn.Module):
    def __init__(self, feat_dim=80, embed_dim=192):
        super().__init__()
        self.proj = nn.Linear(feat_dim, embed_dim)

    def forward(self, x):
        return self.proj(x.mean(dim=1))

model = get_speaker_model("MyCustomNet")(feat_dim=80, embed_dim=192)
```

To add a permanent built-in model to WeSpeaker:
1. Implement the module in `wespeaker/models/<my_model>.py`.
2. Add its prefix mapping to `_PREFIX_MODULES` in
   `wespeaker/models/speaker_model.py` (place more specific prefixes before
   shorter ones).
3. Add forward-pass and `state_dict` coverage in
   `tests/test_models_and_compat.py`.

### Adding a New Frontend

Frontends are registered lazily in `wespeaker/frontend/__init__.py` via
`_FRONTEND_SPECS`. Adding an entry there ensures heavy third-party dependencies
are only imported when that specific frontend is requested, keeping minimal
`fbank` installs lightweight.

## 4. Compatibility & Engineering Contracts

WeSpeaker is used in production systems and hundreds of published papers.
All contributions must preserve these invariants:

1. **Checkpoint `state_dict` immutability**: Never rename existing `nn.Module`
   attributes or parameter keys in released backbones (e.g., keep
   `fwSEBlock.exitation`, `ResNet`'s `shortcut` vs `SimAMBasicBlock`'s
   `downsample`, and `whisper_PMFA`'s `bn.norm`).
2. **Import purity**: Importing `wespeaker` or any submodule must never mutate
   global process state (`os.environ["OMP_NUM_THREADS"]`, global RNG seeds,
   or `logging.basicConfig()`).
3. **Lazy optional dependencies**: Optional packages (`s3prl`, `openai-whisper`,
   `transformers`, `peft`, `onnxruntime`, `silero_vad`, `umap`, `hdbscan`,
   `kaldi_io`) must not be eagerly imported at top-level package import time.
4. **Library exceptions vs CLI exits**: Library functions must raise standard
   Python exceptions (`ValueError`, `FileNotFoundError`, `RuntimeError`) rather
   than calling `exit(1)` or `sys.exit(1)`.
5. **Safe I/O**: Use `yaml.safe_load`, `subprocess.run([...], check=True)`
   (no `os.system`), and path-traversal-checked archive extraction.
6. **Deprecation lifecycle**: Legacy APIs/modules (e.g. `load_model_local`,
   `*_deprecated.py`) must emit `DeprecationWarning` for at least one release
   cycle before removal.

## 5. Running Tests & Linters

```bash
# Install dev & test tools
pip install -e ".[dev]"

# Run unit & compatibility test suite
PYTHONPATH=. pytest -v

# Run style checks
flake8
```
