## Contributing to WeSpeaker

Thank you for your interest in contributing to WeSpeaker!
Our community is open to everyone and welcomes contributions of all sizes:

- Reporting bugs and filing feature requests.
- Adding new speaker backbones, frontends, losses, or training recipes.
- Improving runtime deployment, documentation, and test coverage.
- Answering issues and helping community users.

### Development Setup

```sh
git clone https://github.com/wenet-e2e/wespeaker.git
cd wespeaker
pip install -e ".[dev]"
pre-commit install
```

### Coding Style & Quality Standards

- **Python**: Follow the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
  with Google-style docstrings (`Args:`, `Returns:`, `Raises:`) so Sphinx
  `napoleon` generates clean API docs. Keep lines concise (80-char `.flake8`
  guideline), use LF line endings, and avoid tabs or trailing whitespace.
- **C++ (`runtime/`)**: Follow the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)
  (`clang-format` and `cpplint`).
- **Library hygiene**:
  - Do not mutate global process state (`os.environ`, RNG seeds, root logging)
    at import time.
  - Keep optional heavy dependencies lazy-loaded.
  - Raise descriptive exceptions (`ValueError`, `FileNotFoundError`, etc.) in
    library code instead of calling `exit(1)` or `sys.exit(1)`.
  - Use `logging` instead of bare `print()` in library modules.
- **Backwards compatibility**: Never rename `state_dict` keys of existing
  models without a checkpoint migration hook. See
  [Architecture & Developer Guide](architecture.md) for the full compatibility
  contract.

### Running Tests & Checks Locally

Before opening a pull request, run:

```sh
PYTHONPATH=. pytest -v
flake8
```

If you add a new model or fix a bug, please include a focused unit test in
`tests/` (and verify checkpoint `state_dict` key parity when refactoring
existing models).

### Pull Request Guidelines

1. Rebase onto the latest `master` branch and keep each PR focused on a single
   logical change.
2. Ensure all CI checks (`Lint`, `Tests`, and `Build Runtime` when touching
   `runtime/`) pass.
3. Provide a clear PR description explaining **what** changed, **why** it is
   needed, and **how** it was verified (link related issues if applicable).

### Issue Reporting

Please search existing GitHub Issues first. When filing a new bug report,
include your WeSpeaker version (`python -c "import wespeaker; print(wespeaker.__version__)"`),
PyTorch/torchaudio versions, minimal reproduction steps, and the full
traceback.

### Thank You

Thank you for helping make WeSpeaker cleaner, faster, and more reliable for
everyone!
