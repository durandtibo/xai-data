# Contributing to `xaidata`

We want to make contributing to this project as easy and transparent as possible.

## Overview

We welcome contributions from anyone, even if you are new to open source.

- If you are planning to contribute back bug-fixes, please do so without any further discussion.
- If you plan to contribute new features, datasets or changes to the core, please first
  [open an issue](https://github.com/durandtibo/xai-tabular-data/issues) and discuss it with us.

Once you implement and test your feature or bug-fix, please submit a Pull Request.

**Do not report a security vulnerability in a public issue**:
[report it privately](https://github.com/durandtibo/xai-tabular-data/security/advisories/new).

## Development Setup

### Prerequisites

- Python 3.11 or higher
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- Git and Make

### Setting Up Your Development Environment

1. **Fork and clone the repository:**

   ```shell
   git clone https://github.com/YOUR-USERNAME/xai-tabular-data.git
   cd xai-tabular-data
   ```

2. **Set up the development environment:**

   ```shell
   make setup-venv
   ```

   This installs or updates `uv`, creates the virtual environment `.venv` and installs the
   dependencies.

3. **Activate the virtual environment** (the `inv` tasks run the tools found on the `PATH`):

   ```shell
   source .venv/bin/activate
   ```

4. **Install the pre-commit hooks:**

   ```shell
   pre-commit install
   ```

## Development Workflow

### Running Tests

```shell
inv test.unit                          # unit tests
inv test.unit --cov                    # unit tests with coverage
inv test.integration                   # tests/integration
inv test.doctest                       # doctests of the source code and of the Markdown files
pytest tests/unit/path/to/test_file.py # specific tests
```

`inv test.downloads` downloads every dataset from its source and checks it. It needs a network
connection, so run it when you add or change a dataset.

### Code Quality

```shell
inv format.fix-python       # format the code
inv format.fix-docstrings   # format the docstrings
inv lint.check-python       # run the linter
inv types.check             # check the types
lint-imports                # check the layering of the package
pre-commit run --all-files  # run all the pre-commit hooks
```

Fix the issues that the tools report instead of ignoring them (`noqa`, `type: ignore`).
`inv --list` shows all the tasks.

### Building the Documentation

```shell
inv doc.build  # fails on any warning
inv doc.serve  # serve the documentation locally
```

## Pull Requests

1. **Create a branch from an up-to-date `main`**, named `<type>/<short-description>` in lowercase
   kebab-case. The types are `feat`, `bugfix`, `hotfix`, `docs`, `refactor`, `perf`, `test`,
   `chore` and `ci`:

   ```shell
   git checkout -b feat/add-my-feature
   ```

2. **Make your changes**, with their tests and documentation.
3. **Check them** with the tests and the code quality commands above.
4. **Commit** with a short imperative sentence starting with a verb such as `Add`, `Fix`, `Update`,
   `Remove` or `Improve`, for example `Add the Adult dataset`. Do not use prefixes like `feat:`.
5. **Open a Pull Request**, with a title written like a commit message.

### Pull Request Guidelines

- Keep one feature, bug fix or refactoring per pull request.
- Say what was changed, what was deliberately not changed, and any behaviour change (for example a
  changed output, or a breaking change of a signature).
- Link the related issues.

## Coding Standards

### Code Style

- Follow the style of the surrounding code. Lines have at most 100 characters.
- Use `polars` for tabular data and `pathlib` for paths.
- Keep new options keyword-only.
- Import optional libraries (for example `numpy`) lazily.

### Docstrings

- Use [Google style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
  with `Args:`, `Returns:`, `Raises:` and a `pycon` example that runs as a doctest.
- Every function, public or private, needs a docstring. An override that adds nothing to the
  docstring of its parent has none.
- Keep the docstrings and the documentation in `docs/` up to date with the code.

### Tests

- Every function, public or private, needs unit tests, in `tests/unit/<package>/test_<module>.py`.
- Cover 100% of the code you add or change, and add a regression test for every bug fixed.
- Test one behaviour per test, and give `match` to every `pytest.raises` and `pytest.warns`.
- Keep the unit tests fast, without network access. Slow tests and tests that combine several
  modules go in `tests/integration/`.

### Datasets

When you add a dataset:

- Add this paragraph, as it is, to the docstrings of its module and its class:

  ```text
  The license and the other information given here may be inaccurate or
  out of date: check the original source, and that its terms allow your
  use case.
  ```

- Describe it in [the datasets guide](docs/docs/uguide/datasets.md), with a link to its original
  source.
- State only the license that the source declares, or that it declares none. Do not guess it, and
  do not take the one of a mirror.

## Code of Conduct

This project is released with a [Code of Conduct](CODE_OF_CONDUCT.md). By participating in this
project you agree to abide by its terms.

## License

By contributing to `xaidata`, you agree that your contributions will be licensed under the
BSD 3-Clause License as specified in the [LICENSE](LICENSE) file in the root directory of this
source tree.
