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

## Building & Previewing Docs Locally

You can build and preview the complete HTML documentation (including the
auto-generated Python API Reference and offline full-text search) locally
without relying on any external website:

```sh
cd docs
pip install -r requirements.txt
make serve          # builds API + HTML and serves at http://127.0.0.1:8000
# Custom port:
make serve PORT=8080
```

Or build the static HTML site without starting a server:

```sh
cd docs
make api
make html
# Open docs/_build/html/index.html directly in your browser
```

To also publish a standalone site on your own GitHub repository's GitHub Pages,
enable **Settings -> Pages -> Source: Deploy from a branch -> `gh-pages`** and
run the **Check and Publish Docs** workflow in GitHub Actions.
