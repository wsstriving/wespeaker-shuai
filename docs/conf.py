# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys

from pathlib import Path

sys.path.insert(0, os.path.abspath('..'))

_version_ns = {}
exec(
    (Path(__file__).resolve().parent.parent / 'wespeaker' / '_version.py')
    .read_text(encoding='utf-8'),
    _version_ns,
)

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'wespeaker'
copyright = '2024, wespeaker-team'
author = 'wespeaker-team'
release = _version_ns['__version__']

# Mock heavy optional ML dependencies during Sphinx doc builds
autodoc_mock_imports = [
    'torch',
    'torchaudio',
    'numpy',
    'scipy',
    'sklearn',
    'matplotlib',
    'soundfile',
    'fire',
    'tqdm',
    'yaml',
    'h5py',
    'einops',
    'onnxruntime',
    'silero_vad',
    's3prl',
    'whisper',
    'transformers',
    'peft',
    'accelerate',
    'umap',
    'hdbscan',
    'kaldiio',
    'kaldi_io',
    'lmdb',
    'MNN',
]

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.todo',
    'myst_parser',
    'sphinx_rtd_theme',
]

myst_enable_extensions = [
    'colon_fence',
    'deflist',
    'tasklist',
]
myst_heading_anchors = 3

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
source_suffix = {
    '.rst': 'restructuredtext',
    '.txt': 'markdown',
    '.md': 'markdown',
}

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'README.md']

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
# html_theme = 'alabaster'
html_theme = 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = (
    ['_static']
    if os.path.isdir(os.path.join(os.path.dirname(__file__), '_static'))
    else []
)
