# WeSpeaker Documentation Index

This directory contains the documentation and tutorials for WeSpeaker:

- [Off-the-Shelf Usage: Command Line & Python API](python_package.md)
- [Architecture & Developer Guide](architecture.md)
- [Pretrained Models](pretrained.md)
- [Runtime & Deployment (ONNXRuntime, MNN, Triton)](runtime.md)
- [SV Tutorial on VoxCeleb v2 (Supervised)](vox.md)
- [SV Tutorial on VoxCeleb v3 (Self-Supervised DINO)](vox_ssl.md)
- [Diarization Tutorial on VoxConverse v2](voxconverse_diar.md)
- [Suggested Papers for Speaker Embedding Learning](speaker_recognition_papers.md)
- [Papers Using WeSpeaker](papers_using_wespeaker.md)
- [Contributing to WeSpeaker](contribute.md)
- [NCMMSC Tutorial on Speaker Representation Learning (slides)](https://wsstriving.github.io/talk/ncmmsc_slides_shuai.pdf)

## Building Docs Locally

```sh
cd docs
pip install -r requirements.txt
make api
make html
```
