from pathlib import Path
from typing import Dict

from setuptools import find_packages, setup

_ROOT = Path(__file__).parent
_VERSION_NS: Dict[str, str] = {}
exec((_ROOT / "wespeaker" / "_version.py").read_text(encoding="utf-8"),
     _VERSION_NS)

setup(
    name="wespeaker",
    version=_VERSION_NS["__version__"],
    description=("WeSpeaker: A Research and Production Oriented "
                 "Speaker Embedding Learning Toolkit"),
    long_description=(_ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    python_requires=">=3.8",
    author="WeSpeaker Contributors",
    keywords=["speaker", "embedding", "verification", "diarization", "speech"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    install_requires=[
        "numpy",
        "PyYAML>=6.0.1",
        "requests",
        "scipy",
        "soundfile",
        "tqdm",
        "kaldiio",
        "scikit-learn",
        "hdbscan>=0.8.40",
        "umap-learn>=0.5.6",
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "silero-vad",
        "s3prl",
        "openai-whisper",
        "peft",
        "accelerate",
    ],
    extras_require={
        "train": [
            "fire>=0.4.0",
            "tableprint>=0.9.1",
            "lmdb>=1.3.0",
            "matplotlib>=3.5.1",
            "h5py",
        ],
        "onnx": [
            "onnxruntime",
            "onnx",
        ],
        "diar": [
            "silero-vad",
            "hdbscan>=0.8.40",
            "umap-learn>=0.5.6",
            "scikit-learn",
            "onnxruntime",
        ],
        "frontends": [
            "s3prl",
            "openai-whisper",
            "transformers",
            "peft",
            "accelerate",
        ],
        "test": [
            "pytest>=7.0",
        ],
        "dev": [
            "flake8>=6.0",
            "flake8-bugbear",
            "flake8-comprehensions",
            "pre-commit",
            "pytest>=7.0",
            "ruff",
        ],
    },
    project_urls={
        "Homepage": "https://github.com/wenet-e2e/wespeaker",
        "Documentation": "https://wenet.org.cn/wespeaker",
        "Repository": "https://github.com/wenet-e2e/wespeaker",
        "Issues": "https://github.com/wenet-e2e/wespeaker/issues",
    },
    entry_points={
        "console_scripts": [
            "wespeaker=wespeaker.cli.speaker:main",
        ],
    },
    packages=find_packages(include=["wespeaker*"]),
    include_package_data=True,
)
