# Design: show the results with functions, with several backends

This document proposes to replace the display methods (`CheckReport.show`, `RawData.show_summary`
and `show_overview`) by functions that take what to show as input, and can use several backends,
such as plain text and `rich`. It describes `main` at `4311ea7`. Nothing in `src`, `tests` or
`docs` is changed by this document.

## 1. Summary of the proposal

```python
from xaidata.display import RichBackend, show_check_report, show_overview, show_summary

show_check_report(raw.check())  # plain text through logging, as today
show_summary(raw, backend=RichBackend())  # the same content, drawn by rich
show_overview()  # the registered datasets
```

- A new top subpackage, `xaidata.display`, holds everything that shows something.
- Each display is built once as a `Document` (lines and tables, no formatting). A backend only
  knows how to draw a `Document`, so a new backend does not repeat the three displays, and a new
  display does not touch the backends.
- A backend is an object passed with `backend=`. The default logs the same text as today.
- `show`, `show_summary` and `show_overview` are removed, without a deprecation period (the
  version is `0.0.1a0`).
- `rich` is an optional dependency, imported only by `RichBackend`.

## 2. Today

| What                                                      | Where                     | Output                        |
| --------------------------------------------------------- | ------------------------- | ----------------------------- |
| `CheckReport.show()`                                      | `core/check.py`           | one `INFO` record             |
| `RawData.show_summary()`                                  | `core/raw.py`             | one `INFO` record             |
| `show_overview()`                                         | `datasets/registry.py`    | one `INFO` record             |
| `make_check_report`, `make_summary`, `make_overview`      | `core/display.py`         | return a `str`                |
| `format_table`                                            | `utils/table.py`          | returns a `str`               |

The problems:

- **The data objects choose how they are shown.** `core.check` and `core.raw` import
  `core.display`, and call `logging`. Another output needs either a new argument on every method or
  a second set of methods.
- **Content and formatting are mixed.** Each `make_*` function computes the values *and* joins them
  into a string. A second backend has to copy the computations (the counts, the ranges, the lines
  of the tasks), and the copies can drift apart.
- **The three displays are not alike:** two are methods, one is a function of `datasets`.

The following are **not** displays and do not change: `__repr__` (it shows no value of the data),
`CheckReport.describe_failures` and `raise_if_failed` (the message of an error), and the progress
messages of `download` and `download_file` (they are logs).

### 2.1 What the previous attempt with `rich` teaches

`rich` was added in #99 and #100, then removed in #102, which took out about 800 lines. No reason
is written in #102, so the points below are observations on that code, not the reason for the
revert.

- `rich` was a **required** dependency.
- `rich` **replaced** the plain text: there was no choice of output.
- To keep `logging`, the display was drawn twice, with a custom formatter (`RichColorFormatter`)
  for the terminal handlers. `utils/render.py` had 219 lines when it was added.
- `make_*` returned a `str` and `build_*` returned `rich` objects, so the public API doubled.

The proposal avoids each of them: `rich` is optional, plain text stays the default, a `rich`
backend prints to a console without going through `logging`, and no public function returns a
`rich` object.

## 3. The approaches

There are four independent choices.

### 3.1 How is a display called?

**A. Keep the methods and add an argument:** `report.show(backend=...)`.

| Pros                                  | Cons                                                                  |
| ------------------------------------- | --------------------------------------------------------------------- |
| Small change, nothing breaks          | Not what is asked: the data objects still depend on the display code  |
| Easy to find with completion          | A user cannot add a display to these classes                          |

**B. One function per display:** `show_check_report(report)`, `show_summary(raw)`,
`show_overview()`.

| Pros                                                                 | Cons                                    |
| -------------------------------------------------------------------- | --------------------------------------- |
| Explicit, typed signatures, simple to document and to test           | Three names, one more per new display   |
| `show_summary(raw)` says that the data is summarized, not printed    | The user has to import each function    |
| `show_overview` can have an argument that is optional                |                                         |

**C. One generic function:** `show(obj)`, with `functools.singledispatch`.

| Pros                                    | Cons                                                                         |
| --------------------------------------- | ---------------------------------------------------------------------------- |
| One name to learn                       | The signature is `show(obj: object)`: a wrong type fails at run time only    |
| A user can register a type of their own | The overview has no natural input: a list of `DatasetInfo` cannot be dispatched on its content, and an empty one says nothing |
|                                         | `show(raw)` reads as "show the data", but shows a summary                    |

**D. Protocols on the objects:** `__str__`, `__rich__`, `_repr_html_`, then `print(report)`.

| Pros                                          | Cons                                                        |
| --------------------------------------------- | ----------------------------------------------------------- |
| Works with `print`, `rich` and notebooks      | These are methods again, one per backend, on every class    |
|                                               | A new backend changes the data classes                      |

**Recommendation: B.** It is what is asked (a function that takes the report), and `show_summary`
keeps its meaning in the [safety property](../docs/docs/uguide/datasets.md#properties): it is an
explicit request to describe the data. C can be added later on top of B without breaking it.

### 3.2 What does a backend implement?

**1. One method per display:** a `Renderer` with `check_report(report)`, `summary(raw)` and
`overview(infos)`.

| Pros                                          | Cons                                                              |
| --------------------------------------------- | ----------------------------------------------------------------- |
| Each backend is free to draw what it wants    | Displays × backends methods (3 × 2 today)                         |
| No intermediate type                          | Every backend repeats the computations                            |
|                                               | A new display breaks every backend, including the ones of a user  |

**2. A shared document:** a builder computes a `Document` of lines and tables, a backend draws any
`Document`.

| Pros                                               | Cons                                                          |
| -------------------------------------------------- | ------------------------------------------------------------- |
| Displays + backends pieces, not displays × backends | Two small types to maintain                                  |
| The content is the same in every backend           | A backend can only draw what a `Document` can say             |
| The content is tested as data, without parsing text |                                                              |

**3. Wrap the text:** the backends receive the string of today, and `rich` puts it in a panel.

| Pros                  | Cons                                                   |
| --------------------- | ------------------------------------------------------ |
| A few lines of code   | No real tables, no colour per check: little is gained  |

**Recommendation: 2.** The three displays are already lines and tables, which is all that a
`Document` needs.

### 3.3 How is a backend chosen?

| Approach                                        | Pros                                                      | Cons                                                              |
| ----------------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------- |
| **An object:** `backend=RichBackend()`          | Typed, options go in the constructor, no global state     | Has to be passed at each call                                     |
| A name: `backend="rich"`, with a registry       | Short, can come from a configuration file                 | A registry to maintain, a typo fails at run time, no place for options |
| A global default: `set_default_backend(...)`    | Set once per script or notebook                           | Hidden state, has to be restored in the tests                     |
| Automatic: `rich` if it is installed            | No configuration                                          | The output changes when an unrelated package is installed         |
| An environment variable                         | Chosen without changing the code                          | Same hidden state, one more setting to document                   |

**Recommendation: an object**, `backend: Backend | None = None`, where `None` is `TextBackend()`.
A name or a global default can be added later without breaking this. `rich` is never chosen
automatically.

### 3.4 Where does the output go?

| Approach                                   | Pros                                                    | Cons                                                                   |
| ------------------------------------------ | ------------------------------------------------------- | ---------------------------------------------------------------------- |
| `logging` for every backend                | One channel, can be kept in a file                      | A log record is text: colours need a custom formatter, as in #100      |
| `print` or a console for every backend     | Visible without configuration                           | Changes today's behaviour                                              |
| **Each backend decides**                   | Text stays in the logs, `rich` draws on its console     | The two backends do not go to the same place, which has to be documented |
| Functions return a value and show nothing  | No side effect                                          | The user has to print: not what is asked                               |

**Recommendation: each backend decides.** `TextBackend` logs one `INFO` record, so the default
behaves as today. `RichBackend` prints to a `rich.console.Console`, which also handles notebooks.

## 4. Proposed design

### 4.1 Layout

```text
xaidata/display/
    __init__.py    # show_*, Backend, TextBackend, RichBackend, Document, Table, format_text
    document.py    # Document, Table
    content.py     # build_check_report, build_summary, build_overview
    text.py        # format_text, TextBackend
    rich.py        # RichBackend
    show.py        # show_check_report, show_summary, show_overview
```

`display` is the top layer, so `core` and `datasets` no longer know how anything is shown:

```toml
layers = ["(xaidata.display)", "(xaidata.datasets)", "(xaidata.core)", "(xaidata.utils)"]
```

It has to be above `datasets` because `show_overview()` without argument reads the registry. If it
stayed in `core`, the overview would have to stay in `datasets`, apart from the other two.

### 4.2 The document

```python
@dataclass(frozen=True)
class Table:
    headers: tuple[str, ...]
    rows: tuple[tuple[str | bool, ...], ...]  # a bool is a status: ✓ or ✗
    right: tuple[str, ...] = ()  # the headers of the columns aligned on the right


@dataclass(frozen=True)
class Document:
    blocks: tuple[str | Table, ...]  # a str is one line
    title: str | None = None
```

A `bool` cell keeps the meaning of the status of a check, so `rich` can colour it without reading
the symbol. There is no other style in the document: add one only when a display needs it.

### 4.3 The builders

They are the `make_*` functions of today, which return a `Document` instead of a `str`:

```python
def build_check_report(report: CheckReport) -> Document:
    passed = sum(result.passed for result in report.results)
    rows = tuple((result.passed, result.name, result.detail) for result in report.results)
    return Document(
        title=f"{report.dataset}: {passed} of {len(report.results)} checks passed",
        blocks=(Table(("", "check", "detail"), rows),),
    )
```

`build_summary(raw)` and `build_overview(infos)` follow the same way. `format_text(document)` gives
the string, so `make_summary(raw)` becomes `format_text(build_summary(raw))`. The builders are
public in `xaidata.display.content`, but not exported by `xaidata.display`.

### 4.4 The backends

```python
class Backend(Protocol):
    def render(self, document: Document) -> None: ...


class TextBackend:
    def render(self, document: Document) -> None:
        logger.info("\n%s", format_text(document))


class RichBackend:
    def __init__(self, *, console: Console | None = None) -> None:
        check_rich()  # from coola: a clear error if rich is not installed
        self._console = console

    def render(self, document: Document) -> None: ...  # imports rich here
```

`Backend` is a `Protocol`, so a user writes a backend (Markdown, HTML) without inheriting from
anything, and passes it to the same functions.

`RichBackend` has three points to get right, because `rich` changes text by default:

- **Markup and emoji.** `console.print("[red] :smile:")` reads both. Every line, header and cell is
  wrapped in `rich.text.Text`, which keeps them as they are. Levels, sources and licenses can have
  brackets.
- **Truncation.** A column that is too narrow is cut with `…`. Use `overflow="fold"`, so nothing is
  lost.
- **Width.** It depends on the terminal, unlike the plain text. The tests give a `Console` with a
  fixed width and a `StringIO` file.

A prototype of `Document`, `format_text`, `build_check_report` and `RichBackend` was run outside
the repository: `format_text` gave the same string as `make_check_report` for a report with one
passed and one failed check, and `rich` kept the brackets and wrapped the long cells. The two other
displays were not prototyped.

### 4.5 The functions

```python
def show_check_report(report: CheckReport, *, backend: Backend | None = None) -> None: ...


def show_summary(raw: RawData, *, backend: Backend | None = None) -> None: ...


def show_overview(
    infos: Iterable[DatasetInfo] | None = None, *, backend: Backend | None = None
) -> None: ...  # None: the registered datasets
```

Each one builds the document and gives it to `backend.render`. If `backend` is `None`, it uses a
`TextBackend`.

### 4.6 The `rich` dependency

```toml
[project.optional-dependencies]
rich = ["rich>=15.0,<16.0"]
```

Install with `pip install xaidata[rich]`. `rich` is already in `.venv` through the development
tools. It is added to the `dev` group too, so the tests do not depend on that. The tests of
`RichBackend` are skipped without `rich`, with a marker in `tests/conftest.py`, like the one of
`numpy`.

## 5. Behaviour changes

| Change                                                                                   | Kind      |
| ---------------------------------------------------------------------------------------- | --------- |
| `CheckReport.show()` is removed: `show_check_report(report)`                             | breaking  |
| `RawData.show_summary()` is removed: `show_summary(raw)`                                 | breaking  |
| `xaidata.datasets.show_overview` is removed: `xaidata.display.show_overview`             | breaking  |
| `xaidata.core.display` is removed: `make_x(obj)` is `format_text(build_x(obj))`          | breaking  |
| The records of the displays come from the logger `xaidata.display.text`, instead of `xaidata.core.check`, `xaidata.core.raw` and `xaidata.datasets.registry`: a filter on these names has to change | behaviour |

The text of the three displays does not change.

No alias is kept: a method that imports `xaidata.display` from `core` would break the layering, and
there is no stable release to protect.

## 6. Changes to make

### 6.1 Source

| File                                  | Change                                                                            |
| ------------------------------------- | --------------------------------------------------------------------------------- |
| `display/document.py` (new)           | `Table`, `Document`                                                               |
| `display/content.py` (new)            | The content of `core/display.py`, with its private helpers, returning `Document`  |
| `display/text.py` (new)               | `format_text`, `TextBackend`, `Backend`                                           |
| `display/rich.py` (new)               | `RichBackend`                                                                     |
| `display/show.py` (new)               | `show_check_report`, `show_summary`, `show_overview`                              |
| `display/__init__.py` (new)           | The exports                                                                       |
| `core/display.py`                     | Removed                                                                           |
| `core/check.py`                       | Remove `show`, the import of `make_check_report` and the `logger`                 |
| `core/raw.py`                         | Remove `show_summary`, the import of `make_summary` and the `logger`              |
| `datasets/registry.py`                | Remove `show_overview` and its import; update the docstrings that name it         |
| `datasets/__init__.py`                | Remove the export of `show_overview`                                              |
| `__init__.py`                         | Name `xaidata.display` in the docstring                                           |
| `utils/table.py`                      | Unchanged: `format_text` uses it, and so does an example                          |

The modules that show information about datasets keep the paragraph on the license in their
docstrings.

### 6.2 Tests

| File                                        | Change                                                                  |
| ------------------------------------------- | ----------------------------------------------------------------------- |
| `tests/unit/core/test_display.py`           | Moved to `tests/unit/display/test_content.py`. The exact outputs stay, through `format_text`, which proves that the text does not change |
| `tests/unit/display/test_document.py`, `test_text.py`, `test_rich.py`, `test_show.py` (new) | One file per module, including the private functions |
| `tests/unit/core/test_check.py`, `test_raw.py` | Remove the tests of `show` and `show_summary`                        |
| `tests/unit/datasets/test_registry.py`      | Remove the tests of `show_overview`                                     |
| `tests/integration/test_registry.py`        | Import `show_overview` from `xaidata.display`                           |
| `tests/integration/test_display.py` (new)   | The three functions with both backends and real objects, without patch  |
| `tests/unit/examples/`                      | Still pass, as the text is the same; update them if an example changes  |
| `tests/conftest.py`                         | Markers for `rich`                                                      |

### 6.3 Documentation, examples and configuration

| File                                                         | Change                                              |
| ------------------------------------------------------------ | --------------------------------------------------- |
| `README.md`, `docs/docs/index.md`, `docs/docs/get_started.md` | `show_summary(raw)`; how to install `rich`         |
| `docs/docs/uguide/checking.md`                               | `show_check_report(report)`                         |
| `docs/docs/uguide/datasets.md`                               | `show_overview`, `show_summary`, the properties, the backends |
| `docs/docs/uguide/storage.md`                                | The list of what is logged                          |
| `docs/docs/uguide/raw_data.md`, `custom_datasets.md`         | The names of the functions                          |
| `docs/docs/refs/display.md` (new), `refs/core.md`, `docs/mkdocs.yml` | The new API reference page |
| `docs/docs/dev/architecture.md`                              | The fourth subpackage                               |
| `examples/california_housing.py`, `datasets_overview.py`     | Call the functions                                  |
| `pyproject.toml`, `uv.lock`                                  | The layer, the `rich` extra                         |
| `review/target_state.md`                                     | It names `show_summary`: update the two mentions    |

## 7. Steps

Stacked pull requests, in this order:

1. **Move the displays to `xaidata.display`** (breaking): `Document`, the builders, `TextBackend`,
   the three functions, the removal of the methods, the tests and the documentation. No new
   dependency, same text. The backends and functions are one change, so no release has both APIs.
2. **Add `RichBackend`:** the extra, the backend, its tests and its documentation. It can be
   dropped or reverted alone, if the result is not liked.

Each step passes `ruff`, `ty`, `lint-imports`, the unit and integration tests, `inv test.doctest`
and `inv doc.build`.

## 8. Decisions for the maintainer

| Question                                               | Proposal                                   |
| ------------------------------------------------------ | ------------------------------------------ |
| Three functions, or one `show(obj)`?                   | Three functions (§3.1)                     |
| Keep `show_overview` in `xaidata.datasets` too?        | No: it would import a layer above          |
| Do step 2 now, or wait for a need?                     | After step 1 is merged and used            |
| Should the summary have the dataset name as a title?   | Not in step 1, which keeps the text as is  |

## 9. Not covered

- HTML, Markdown and notebook backends. `Document` should be enough for them, but none was tried.
- `make_dataset_overview` of `examples/datasets_overview.py`, which shows the declaration of one
  dataset. It could become a `show_info(info)` later.
- A progress bar for the downloads: they are logs, not displays.
