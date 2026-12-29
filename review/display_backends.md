# Design: show the results with functions, in plain text or with `rich`

This document proposes to replace the display methods (`CheckReport.show`, `RawData.show_summary`
and `show_overview`) by functions that take what to show as input. There are two backends,
`native` (plain text) and `rich` (optional dependency). It describes `main` at `4311ea7`. Nothing
in `src`, `tests` or `docs` is changed by this document.

## 1. Summary

```python
from xaidata.display import show_check_report, show_overview, show_summary

show_check_report(raw.check())  # "auto": rich if it is installed, native otherwise
show_summary(raw, backend="native")  # plain text through logging, as today
show_overview(backend="rich")  # fails with a clear error if rich is not installed
```

- One new module, `xaidata.display`, holds everything that shows something.
- Each function has a keyword-only argument `backend`: `"auto"` (default), `"native"` or `"rich"`.
- `native` logs the same text as today. `rich` prints tables to the console.
- `CheckReport.show`, `RawData.show_summary` and `show_overview` in `datasets` are removed, without
  a deprecation period (the version is `0.0.1a0`).
- `rich` is an optional dependency, imported only when it is used.

There is no backend class, protocol or registry: with two backends, a string is enough.

## 2. Today

| What                                                 | Where                  | Output            |
| ---------------------------------------------------- | ---------------------- | ----------------- |
| `CheckReport.show()`                                 | `core/check.py`        | one `INFO` record |
| `RawData.show_summary()`                             | `core/raw.py`          | one `INFO` record |
| `show_overview()`                                    | `datasets/registry.py` | one `INFO` record |
| `make_check_report`, `make_summary`, `make_overview` | `core/display.py`      | return a `str`    |

The data objects choose how they are shown, and each `make_*` function computes the values and
joins them into a string in one step, so a second output would have to copy the computations.

`__repr__`, `CheckReport.describe_failures`, `raise_if_failed` and the progress messages of the
downloads are not displays, and do not change.

`rich` was added in #99 and #100, then removed in #102, without a written reason. It was then a
required dependency that replaced the plain text. Here it is optional, and the plain text stays.

## 3. Approaches

### 3.1 How is a display called?

| Approach                                        | Pros                                                       | Cons                                                                    |
| ----------------------------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------- |
| Keep the methods: `report.show(backend=...)`    | Small change, easy to find with completion                 | The data objects still depend on the display code                       |
| **One function per display** (chosen)           | Typed signatures; `show_summary` says what it does         | Three names to import                                                   |
| One generic `show(obj)` with `singledispatch`   | One name                                                   | A wrong type fails at run time only; the overview has no natural input  |

### 3.2 How is the backend selected?

| Approach                                            | Pros                                             | Cons                                                              |
| --------------------------------------------------- | ------------------------------------------------ | ----------------------------------------------------------------- |
| **`backend="auto"\|"native"\|"rich"`** (chosen)     | Nothing to configure, and the user can force one | With `auto`, the output depends on what is installed, see §4.4    |
| `backend="native"` by default, `rich` on request    | Same output everywhere                           | `rich` has to be asked for at each call                           |
| A backend object, `backend=RichBackend(...)`        | Users can write backends, with options           | Classes and a protocol that two backends do not need              |
| A global setting or an environment variable         | Set once                                         | Hidden state                                                      |

### 3.3 How do the two backends share the content?

| Approach                                              | Pros                                          | Cons                                                        |
| ----------------------------------------------------- | --------------------------------------------- | ----------------------------------------------------------- |
| Two functions per display (six functions)             | No intermediate type                          | The computations are repeated, and the two can drift apart  |
| `rich` puts the native text in a panel                | A few lines of code                           | No real tables, no colour per check                         |
| **A small private document of lines and tables** (chosen) | Content computed once; each backend is one function | Two private dataclasses                             |

## 4. Design

### 4.1 Module and layering

Everything goes in one module, `src/xaidata/display.py`, which is the top layer, so `core` and
`datasets` no longer know how anything is shown:

```toml
layers = ["(xaidata.display)", "(xaidata.datasets)", "(xaidata.core)", "(xaidata.utils)"]
```

It has to be above `datasets`, because `show_overview()` without argument reads the registry.

| Public                                               | Private                                       |
| ---------------------------------------------------- | --------------------------------------------- |
| `show_check_report`, `show_summary`, `show_overview` | `_Table`, `_Document`                         |
| `make_check_report`, `make_summary`, `make_overview` | `_build_*`, `_format_native`, `_print_rich`, `_resolve_backend` |

The `make_*` functions keep returning the plain text as a `str`; only their module changes.

### 4.2 Code

```python
@dataclass(frozen=True)
class _Table:
    headers: tuple[str, ...]
    rows: tuple[tuple[str | bool, ...], ...]  # a bool is a status: ✓ or ✗
    right: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Document:
    blocks: tuple[str | _Table, ...]  # a str is one line


def _resolve_backend(backend: str) -> str:
    validate_in(backend, ("auto", "native", "rich"), name="backend")
    if backend == "auto":
        return "rich" if is_rich_available() else "native"
    if backend == "rich":
        check_rich()
    return backend


def _show(document: _Document, backend: str) -> None:
    if _resolve_backend(backend) == "rich":
        _print_rich(document)
    else:
        logger.info("\n%s", _format_native(document))


def show_check_report(report: CheckReport, *, backend: str = "auto") -> None:
    _show(_build_check_report(report), backend)


def show_summary(raw: RawData, *, backend: str = "auto") -> None:
    _show(_build_summary(raw), backend)


def show_overview(
    infos: Iterable[DatasetInfo] | None = None, *, backend: str = "auto"
) -> None: ...  # None: the registered datasets
```

`validate_in` comes from `coola.validation`, and `is_rich_available` and `check_rich` from
`coola.utils.imports`.

### 4.3 The `rich` backend

`_print_rich` imports `rich` inside the function and prints to a `rich.console.Console`. It does
not go through `logging`, which would need a custom formatter to keep the colours, as in #100. It
has to take care of three defaults of `rich`:

- **Markup and emoji** are read in a plain string. Every line, header and cell is wrapped in
  `rich.text.Text`, so brackets in levels, sources or licenses stay as they are.
- **Truncation:** a narrow column is cut with `…`. Use `overflow="fold"`.
- **Width:** 80 columns when the output is not a terminal. The summary has eight columns, so long
  column names are folded on several lines (seen with a 28-character name). Nothing is lost, and
  `backend="native"` never folds.

### 4.4 What `auto` changes

`rich` is often installed because of another package. In that case, with the default:

- The display goes to **standard output** instead of `logging`. It is **shown even if `logging` is
  not configured**, and it is **not in the log files**. In a script that logs to `stderr`, the two
  streams can be interleaved differently.
- A script or a job that needs the records has to pass `backend="native"`.
- Tests and doctests that call a `show_*` function must choose the backend. `.venv` has `rich`, so
  they would otherwise get the `rich` output: a doctest fails on the unexpected output, and
  `caplog` captures nothing.

### 4.5 Dependency

```toml
[project.optional-dependencies]
all = ["xaidata[rich]"]
rich = ["rich>=15.0,<16.0"]
```

Install with `pip install xaidata[rich]`. `rich` is also added to the `dev` group. `ci-build.yaml`
builds each extra and installs `all`, so `tests/package/checks.py` declares
`EXTRAS = {"rich": ("rich", "rich")}`, which also checks that importing `xaidata` does not import
`rich`.

## 5. Behaviour changes

| Change                                                                                       |
| -------------------------------------------------------------------------------------------- |
| `report.show()` is removed: `show_check_report(report)` (breaking)                           |
| `raw.show_summary()` is removed: `show_summary(raw)` (breaking)                              |
| `xaidata.datasets.show_overview` moves to `xaidata.display.show_overview` (breaking)         |
| `xaidata.core.display` moves to `xaidata.display` (breaking for the imports of `make_*`)     |
| With `rich` installed, the default output is printed, not logged, see §4.4                   |
| The `native` records come from the logger `xaidata.display`, instead of `xaidata.core.check`, `xaidata.core.raw` and `xaidata.datasets.registry` |

The `native` text does not change.

## 6. Changes to make

### 6.1 Source

| File                      | Change                                                                          |
| ------------------------- | ------------------------------------------------------------------------------- |
| `display.py` (new)        | The content of `core/display.py`, the document, the two backends and `show_*`   |
| `core/display.py`         | Removed                                                                         |
| `core/check.py`           | Remove `show`, the import of `make_check_report` and the `logger`               |
| `core/raw.py`             | Remove `show_summary`, the import of `make_summary` and the `logger`            |
| `datasets/registry.py`    | Remove `show_overview` and its import; update the docstrings that name it       |
| `datasets/__init__.py`    | Remove the export of `show_overview`                                            |
| `__init__.py`             | Name `xaidata.display` in the docstring                                         |

### 6.2 Tests

| File                                              | Change                                                                |
| ------------------------------------------------- | --------------------------------------------------------------------- |
| `tests/unit/core/test_display.py`                 | Moved to `tests/unit/test_display.py`; the exact outputs stay         |
| `tests/unit/test_display.py`                      | Tests of each private function, of the three values of `backend`, of an unknown one, of `rich` missing (patched), and of the `rich` output with a fixed width |
| `tests/integration/test_display.py` (new)         | The three functions with both backends and real objects, without patch |
| `tests/unit/core/test_check.py`, `test_raw.py`    | Remove the tests of `show` and `show_summary`                         |
| `tests/unit/datasets/test_registry.py`            | Remove the tests of `show_overview`                                   |
| `tests/integration/test_registry.py`              | Call `show_overview(backend="native")` from `xaidata.display`         |
| `tests/integration/test_examples.py`, `tests/unit/examples/` | Capture the native output, by making `rich` unavailable    |
| `tests/package/checks.py`                         | Add `rich` to `EXTRAS`                                                |
| `tests/conftest.py`                               | Markers `rich_available` and `rich_not_available`                     |

### 6.3 Documentation, examples and configuration

| File                                                          | Change                                            |
| ------------------------------------------------------------- | ------------------------------------------------- |
| `README.md`, `docs/docs/index.md`, `docs/docs/get_started.md` | `show_summary(raw)`; how to install `rich`        |
| `docs/docs/uguide/checking.md`                                | `show_check_report(report)`                       |
| `docs/docs/uguide/datasets.md`                                | The new functions, `backend` and the properties   |
| `docs/docs/uguide/storage.md`                                 | What is logged: the displays only with `native`   |
| `docs/docs/uguide/raw_data.md`, `custom_datasets.md`          | The names of the functions                        |
| `docs/docs/refs/display.md` (new), `refs/core.md`, `docs/mkdocs.yml` | The new API reference page                 |
| `docs/docs/dev/architecture.md`                               | The `display` layer                               |
| `examples/california_housing.py`, `datasets_overview.py`      | Call the functions, with the default backend      |
| `pyproject.toml`, `uv.lock`                                   | The layer and the extras                          |
| `review/target_state.md`                                      | Update the two mentions of `show_summary`         |

## 7. Steps

Two stacked pull requests:

1. **Move the displays to `xaidata.display`** (breaking): the three functions, plain text only,
   and the removal of the methods. No new dependency, same text.
2. **Add `backend` and `rich`:** the document, the two backends, the extras and their tests. It can
   be reverted alone.

Both are merged before a release, so no release has the functions without `backend`. Each passes
`ruff`, `ty`, `lint-imports`, the unit and integration tests, `inv test.doctest` and
`inv doc.build`.

## 8. Not covered

- Other backends (HTML, Markdown). Adding one means a new value of `backend`.
- A `console` argument, to write the `rich` output elsewhere than on the standard output.
- `make_dataset_overview` of `examples/datasets_overview.py`, and a progress bar for downloads.
