# Design: `format_*` returns plain text, `print_*` displays with `rich`

This document proposes to replace the display methods (`CheckReport.show`, `RawData.show_summary`
and `show_overview`) by two families of functions that take what to display as input. It describes
`main` at `4311ea7`. Nothing in `src`, `tests` or `docs` is changed by this document.

## 1. Summary

```python
from xaidata.display import format_check_report, format_summary, print_catalog, print_summary

logger.info("\n%s", format_summary(raw))  # plain text: the user chooses where it goes
print(format_check_report(raw.check()))

print_summary(raw)  # colours and panels, needs rich
print_catalog()  # the registered datasets, needs rich
```

| Today                  | Plain text, a `str`           | Display with `rich`           |
| ---------------------- | ----------------------------- | ----------------------------- |
| `report.show()`        | `format_check_report(report)` | `print_check_report(report)`  |
| `raw.show_summary()`   | `format_summary(raw)`         | `print_summary(raw)`          |
| `show_overview()`      | `format_catalog()`            | `print_catalog()`             |

- `format_*` needs no optional library, writes nothing and logs nothing.
- `print_*` needs `rich`, an optional dependency, and writes to a `rich` console.
- There is no `backend` argument and no automatic choice: the name of the function says what
  happens, and the result of a call does not depend on what is installed.
- The methods and `show_overview` are removed, without a deprecation period (the version is
  `0.0.1a0`).

"Catalog" is used for the list of the datasets, because "overview" and "summary" are easy to
confuse.

## 2. Today

| What                                                 | Where                  | Output            |
| ---------------------------------------------------- | ---------------------- | ----------------- |
| `CheckReport.show()`                                 | `core/check.py`        | one `INFO` record |
| `RawData.show_summary()`                             | `core/raw.py`          | one `INFO` record |
| `show_overview()`                                    | `datasets/registry.py` | one `INFO` record |
| `make_check_report`, `make_summary`, `make_overview` | `core/display.py`      | return a `str`    |

The data objects choose how and where they are shown. The `make_*` functions already return the
plain text: the `format_*` functions are these functions, renamed and moved.

`__repr__`, `CheckReport.describe_failures`, `raise_if_failed` and the progress messages of the
downloads are not displays, and do not change.

`rich` was added in #99 and #100, then removed in #102, without a written reason. It was then a
required dependency that replaced the plain text. Here it is optional, in functions of its own.

## 3. Approaches

### 3.1 What do the functions do with the result?

| Approach                                                    | Pros                                                         | Cons                                                              |
| ----------------------------------------------------------- | ------------------------------------------------------------ | ----------------------------------------------------------------- |
| Functions that log or print, `show_x(obj)`                  | One call                                                     | `xaidata` chooses the logger, the level and the stream            |
| **Return a `str`, plus `print_*` for `rich`** (chosen)      | The user chooses where the text goes; colours are available  | Two functions per display                                         |
| Return a `str` only                                         | Smallest API                                                 | No colour: the escape codes would end up in the log files         |
| A `backend="auto"\|"native"\|"rich"` argument               | One function per display                                     | The result depends on what is installed, or returns nothing for one value and a `str` for another |
| Return an object with `__str__` and `__rich__`              | One function per display, colour with `Console().print(obj)` | Not a real `str`; the user has to create the console              |

### 3.2 How do `format_*` and `print_*` share the work?

| Approach                                                      | Pros                                                       | Cons                                                 |
| ------------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------- |
| `print_*` puts the text of `format_*` in a panel              | Very short                                                 | No real tables, no colour per check                  |
| A common document of lines and tables, drawn twice            | A new display needs a builder only                         | `rich` is limited to what the document can say       |
| **Share the values, lay them out twice** (chosen)             | Each side is free; the numbers are computed once           | A new column or line has to be added on both sides   |

With three displays, the freedom of the `rich` layout matters more than the little that a common
document would save. A test compares the values that both sides show, see §6.2.

## 4. Design

### 4.1 Layout and layering

```text
xaidata/display/
    __init__.py  # exports format_* and print_*
    stats.py     # the values of the summary and of the catalog
    text.py      # format_check_report, format_summary, format_catalog
    rich.py      # print_check_report, print_summary, print_catalog
```

The shared functions of `stats.py` are public, because private functions are not imported across
modules. `display` is the top layer, so `core` and `datasets` no longer know how anything is shown:

```toml
layers = ["(xaidata.display)", "(xaidata.datasets)", "(xaidata.core)", "(xaidata.utils)"]
```

It has to be above `datasets`, because the catalog without argument reads the registry.

### 4.2 Signatures

```python
def format_check_report(report: CheckReport) -> str: ...
def format_summary(raw: RawData) -> str: ...
def format_catalog(infos: Iterable[DatasetInfo] | None = None) -> str: ...


def print_check_report(report: CheckReport, *, console: Console | None = None) -> None: ...
def print_summary(raw: RawData, *, console: Console | None = None) -> None: ...
def print_catalog(
    infos: Iterable[DatasetInfo] | None = None, *, console: Console | None = None
) -> None: ...
```

`infos=None` means the registered datasets. `console=None` means the current console of `rich`,
given by `rich.get_console()`.

### 4.3 The shared values

```python
@dataclass(frozen=True)
class ColumnStats:
    name: str
    dtype: str
    column_type: str
    nulls: int
    missing: int
    distinct: int
    minimum: str
    maximum: str


@dataclass(frozen=True)
class SummaryStats:
    num_rows: int
    num_columns: int
    num_duplicated_rows: int
    tasks: tuple[str, ...]  # one line per target with a task
    columns: tuple[ColumnStats, ...]


def compute_summary(raw: RawData) -> SummaryStats: ...
def compute_catalog(infos: Iterable[DatasetInfo]) -> tuple[CatalogRow, ...]: ...
```

`CatalogRow` holds the name, the numbers of rows, features and leaking columns, and the tasks. The
license and the source are read on `DatasetInfo`. The check report needs nothing: `CheckReport`
already holds its values.

### 4.4 The `print_*` functions

They follow the style of
[`print_document` of docculus](https://github.com/durandtibo/docculus/blob/main/src/docculus/display/document.py):
a panel with a title, tables and styles, a `console` argument and `check_rich()` first.

`rich` is managed as in `coola` (`coola.display.rich`): it is imported at the top of
`display/rich.py`, behind a guard, with stand-ins when it is not installed. There is no import
inside a function.

```python
from typing import TYPE_CHECKING

from coola.utils.imports import check_rich, is_rich_available

if TYPE_CHECKING:
    from rich.console import Console

if TYPE_CHECKING or is_rich_available():  # pragma: no cover
    from rich import get_console
    from rich.box import SIMPLE_HEAD
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
else:  # pragma: no cover
    from xaidata.utils.fallback.rich import SIMPLE_HEAD, Panel, Table, Text, get_console


def print_check_report(report: CheckReport, *, console: Console | None = None) -> None:
    check_rich()  # a clear error if rich is not installed
    table = Table(box=SIMPLE_HEAD)
    table.add_column("")
    table.add_column("check")
    table.add_column("detail", overflow="fold")
    for result in report.results:
        mark = Text("✓", style="green") if result.passed else Text("✗", style="red")
        table.add_row(mark, Text(result.name), Text(result.detail))
    passed = sum(result.passed for result in report.results)
    title = Text(f"{report.dataset}: {passed} of {len(report.results)} checks passed")
    (console or get_console()).print(
        Panel(
            table,
            title=title,
            title_align="left",
            border_style="green" if report.passed else "red",
            expand=False,
        )
    )
```

The stand-ins are in a new module, `xaidata.utils.fallback.rich`, built like the one of `coola`. It
is needed because `coola` has none for `Table`, `Text` and the box of a table. It takes `Panel` and
`get_console` from `coola`, so `display/rich.py` has one place to import from:

```python
from coola.utils.fallback.factory import make_fake_class
from coola.utils.fallback.rich import Panel, get_console

__all__ = ["SIMPLE_HEAD", "Panel", "Table", "Text", "get_console"]

FakeClass: type = make_fake_class("rich")  # raises when it is instantiated

Table = FakeClass
Text = FakeClass

# The box is not called, it is passed to ``Table``, which raises the error.
SIMPLE_HEAD: Any = None
```

A prototype with this guard, and the stand-ins written in the same file, was run outside the
repository: it printed the panel with `rich`, it
could be loaded without `rich` and then raised `MissingPackageError` when called, and `ty` passed
on it. The two other functions were not prototyped. They would look like this:

| Function        | Layout                                                                                          |
| --------------- | ----------------------------------------------------------------------------------------------- |
| `print_summary` | A panel titled with the dataset name: the sizes, targets and tasks, license and source, then the table of the columns. Non-zero counts of nulls and missing values are highlighted |
| `print_catalog` | A panel with the table of the datasets, then the licenses and sources, and the notice to check them |

Rules for the three:

- **Data goes through `Text`,** never through markup, so brackets in levels, sources or licenses
  stay as they are.
- **Nothing is cut:** `overflow="fold"` on the columns that can be long. The default width is 80
  columns when the output is not a terminal, so long column names can be folded.
- **The same information** as `format_*`, including the notice that the license may be wrong. No
  value of the data beyond what `format_summary` shows.

### 4.5 Dependency

```toml
[project.optional-dependencies]
all = ["xaidata[rich]"]
rich = ["rich>=15.0,<16.0"]
```

Install with `pip install xaidata[rich]`. `rich` is also added to the `dev` group. `ci-build.yaml`
builds each extra and installs `all`, so `tests/package/checks.py` declares
`EXTRAS = {"rich": ("rich", "rich")}`.

The guard has two consequences:

- **`import xaidata.display` imports `rich` when it is installed,** even to use `format_*` only.
  `xaidata.core` and `xaidata.datasets` still do not import it.
- **Two repository rules change.** `CLAUDE.md` says that optional libraries are not imported at
  module level: it has to describe this guard instead. `check_lazy_imports` of
  `tests/package/checks.py` imports every module and then fails if `rich` was imported: it has to
  leave `xaidata.display` out of this check, and import it afterwards. The build without extra then
  verifies that `xaidata.display` can be imported without `rich`.

## 5. Behaviour changes

| Change                                                                                           |
| ------------------------------------------------------------------------------------------------ |
| `report.show()`, `raw.show_summary()` and `xaidata.datasets.show_overview` are removed (breaking) |
| `xaidata.core.display` is removed: `make_check_report` and `make_summary` become `format_check_report` and `format_summary`, and `make_overview(infos)` becomes `format_catalog(infos)` (breaking) |
| `xaidata` no longer logs the displays: the user logs the `str`, under the logger of their choice |

The plain text does not change.

## 6. Changes to make

### 6.1 Source

| File                       | Change                                                                    |
| -------------------------- | ------------------------------------------------------------------------- |
| `display/__init__.py` (new)| The exports                                                               |
| `display/stats.py` (new)   | The dataclasses, `compute_summary`, `compute_catalog`                     |
| `display/text.py` (new)    | `format_*`, from `core/display.py`                                        |
| `display/rich.py` (new)    | `print_*`                                                                 |
| `utils/fallback/__init__.py` (new) | The docstring of the subpackage                       |
| `utils/fallback/rich.py` (new) | The stand-ins of `rich`                                   |
| `core/display.py`          | Removed                                                                   |
| `core/check.py`            | Remove `show`, the import of `make_check_report` and the `logger`         |
| `core/raw.py`              | Remove `show_summary`, the import of `make_summary` and the `logger`      |
| `datasets/registry.py`     | Remove `show_overview` and its import; update the docstrings that name it |
| `datasets/__init__.py`     | Remove the export of `show_overview`                                      |
| `__init__.py`              | Name `xaidata.display` in the docstring                                   |

The docstring examples of `print_*` give a `Console` that writes to a `StringIO`, so they run as
doctests without output.

### 6.2 Tests

| File                                            | Change                                                              |
| ----------------------------------------------- | ------------------------------------------------------------------- |
| `tests/unit/core/test_display.py`               | Split into `tests/unit/display/test_stats.py` and `test_text.py`; the exact outputs stay |
| `tests/unit/display/test_rich.py` (new)         | `print_*` with a console of fixed width, and `rich` missing (`check_rich` patched) |
| `tests/unit/utils/fallback/test_rich.py` (new)  | The stand-ins raise an error that names `rich`                      |
| `tests/integration/test_display.py` (new)       | Real objects, without patch: `print_*` shows the names and numbers of `format_*` |
| `tests/unit/core/test_check.py`, `test_raw.py`  | Remove the tests of `show` and `show_summary`                       |
| `tests/unit/datasets/test_registry.py`          | Remove the tests of `show_overview`                                 |
| `tests/integration/test_registry.py`            | Use `format_catalog()`                                              |
| `tests/unit/examples/`, `tests/integration/test_examples.py` | Still pass if the examples log the `str`               |
| `tests/package/checks.py`                       | Add `rich` to `EXTRAS`; leave `xaidata.display` out of the lazy import check |
| `tests/conftest.py`                             | Markers `rich_available` and `rich_not_available`                   |

### 6.3 Documentation, examples and configuration

| File                                                          | Change                                        |
| ------------------------------------------------------------- | --------------------------------------------- |
| `README.md`, `docs/docs/index.md`, `docs/docs/get_started.md` | The new functions; how to install `rich`      |
| `docs/docs/uguide/checking.md`                                | `format_check_report`, `print_check_report`   |
| `docs/docs/uguide/datasets.md`                                | The new functions and the properties          |
| `docs/docs/uguide/storage.md`                                 | The displays are no longer logged             |
| `docs/docs/uguide/raw_data.md`, `custom_datasets.md`          | The names of the functions                    |
| `docs/docs/refs/display.md` (new), `refs/core.md`, `docs/mkdocs.yml` | The new API reference page             |
| `docs/docs/refs/utils.md`                                     | Add `xaidata.utils.fallback.rich`             |
| `docs/docs/dev/architecture.md`                               | The `display` layer                           |
| `examples/california_housing.py`, `datasets_overview.py`      | Log the `str` of `format_*`, so they run without `rich` |
| `pyproject.toml`, `uv.lock`                                   | The layer and the extras                      |
| `CLAUDE.md`                                                   | The rule on optional libraries                |
| `review/target_state.md`                                      | Update the two mentions of `show_summary`     |

## 7. Steps

Two stacked pull requests:

1. **Replace the methods by `format_*`** (breaking): `xaidata.display` with `stats.py` and
   `text.py`. No new dependency, same text.
2. **Add `print_*`:** `rich.py`, `utils/fallback`, the extras and their tests. It can be reverted alone.

Each passes `ruff`, `ty`, `lint-imports`, the unit and integration tests, `inv test.doctest` and
`inv doc.build`.

## 8. Not covered

- HTML and Markdown outputs.
- `make_dataset_overview` of `examples/datasets_overview.py`, which shows the declaration of one
  dataset.
- A progress bar for the downloads.
