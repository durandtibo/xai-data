# `xaidata`: target state and the changes to reach it

This document defines the properties of `xaidata`, then the design that it should have and the
changes that take `main` (`397504e`) there. It replaces the previous version, whose steps are all
merged (#124 to #127, #129 and #130). The aim is a small package that is easy to maintain:
**one way to declare a dataset, one path that reads and checks its data, one description of each
display, one place for each fact**. Breaking changes are accepted, and the future state is more
important than the past one.

Items marked **[verified]** were reproduced on `main` with `polars` 2.2.0, `coola` 2.0.1 and `rich`
15.0.0, with small scripts kept outside the repository. Items marked **[reading]** come from the
code. This document changes nothing in `src`, `tests` or `docs`.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one with the values of its source, in a canonical order, with what is declared about its columns.
These are the rules that the package keeps. Each one should be true **by construction**, not by the
discipline of each dataset or each display. "Today" says whether `main` has it. The first tables
extend the ones of the [user guide](../docs/docs/uguide/datasets.md#properties).

### 1.1 Safe by default

| Property        | Statement                                                                                                                                                                     | Enforced by                   | Today |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | ----- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function | yes   |

It has three deliberate exceptions, where another property wins:

- **Sensitive columns are features** (`sex`, `race`, `age` and `age_cat` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased. `shuffle_rows` and
  `split_frame` shuffle them, reproducibly when a seed is given.
- **Codes of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC), because the values
  are the ones of the source. `replace_missing_values` replaces them.

A summary (`format_summary`, `print_summary`) is an explicit request to describe the data: it gives
ranges, means and target counts, so this property does not cover it.

### 1.2 The data

| Property              | Statement                                                                                                  | Enforced by                     | Today       |
| --------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------- | ----------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as. | `read`, the pinned fingerprints | yes         |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns.                             | `RawData`                       | yes         |
| Reproducible shuffle  | With a seed, the same data and seed give the same order. Without one, the order is random.                 | `shuffle_rows`                  | partly (F1) |
| One name, one frame   | A dataset name and version give one frame. No option changes it: a variant is another dataset.             | cache name, `BaseDataset`       | yes         |
| Pinned                | Every downloaded file is checked against a SHA-256 digest.                                                 | `RemoteFile`, `download_file`   | yes         |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.       | `tests/downloads/`              | yes         |

### 1.3 The declarations

| Property                | Statement                                                                                                   | Enforced by                                      | Today       |
| ----------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------ | ----------- |
| Declared, not guessed   | Names, types of `polars`, column types, roles, levels, positive classes and missing codes are written down. | `Column`, `DatasetInfo`                          | yes         |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                   | `Column`                                         | yes         |
| Typed columns           | Every column has a type, unless it is an `identifier`, a `date` or a `text`, and every target has a task.   | `DatasetInfo`                                    | yes         |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it has one implementation.        | `Column`, `DatasetInfo`                          | yes         |
| Consistent declarations | A declaration that is contradictory or of the wrong type raises when it is created.                         | `Column`, `DatasetInfo`, `RemoteFile`, `RawData` | partly (F3) |
| Safe features           | No default feature is leaking, constant or a copy of another one.                                           | `DatasetInfo.feature_names`                      | yes         |
| Honest about licenses   | `license` states only what the source declares, and every display of it gives the original source.          | `DatasetInfo`, the displays                      | partly (F5) |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                      | dataclasses, `FrozenDict`                        | yes         |
| Described when known    | A column has the description that a cited source gives. It is never guessed: none means not known.          | `Column`, the dataset rules                      | no (F8)     |

### 1.4 Verification and errors

| Property                 | Statement                                                                                                    | Enforced by                  | Today       |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ | ---------------------------- | ----------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                               | `_read_cache`, `check_frame` | yes         |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.              | `_read_cache`                | yes         |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                    | `check_frame`                | yes         |
| No value shown           | A report, a `repr` and an error raised by `xaidata` give names, types and counts, never a value of the data. | `describe_dtype`, `download` | yes         |
| Actionable errors        | An error names what is wrong and what to do, the same way in every function that takes the same argument.    | all public functions         | partly (F4) |

### 1.5 The displays

These are new as stated properties.

| Property       | Statement                                                                                  | Enforced by               | Today   |
| -------------- | ------------------------------------------------------------------------------------------ | ------------------------- | ------- |
| Two forms      | Every display has a `format_*` (plain text) and a `print_*` (`rich`).                      | `xaidata.display`         | no (F5) |
| Same content   | Both forms of a display show the same values and notes. Only the layout and colors differ. | one description, `Report` | no (F5) |
| No side effect | `format_*` returns a `str` and writes and logs nothing. A display downloads nothing.       | `xaidata.display`         | yes     |

### 1.6 The disk, the network and the installation

| Property               | Statement                                                                                           | Enforced by                                 | Today        |
| ---------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------- | ------------ |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.   | `get_data_dir`, `DatasetInfo`, `RemoteFile` | yes          |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it. | `BaseDataset`                               | yes          |
| No partial file        | The Parquet file is moved in place once complete and checked.                                       | `BaseDataset`                               | yes          |
| Parquet only           | After a download, the directory holds no file of the source.                                        | `BaseDataset`                               | yes          |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.               | `download_file`, `BaseDataset`              | yes          |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                       | `get_data_dir`                              | yes          |
| Light                  | Only `xaidata.display` imports an optional library, and a plain install loads every dataset.        | lazy imports, package checks                | yes          |
| Extensible             | A new dataset is one class with `info`, `files` and `read`, plus its registration and its page.     | `BaseDataset`, the registry                 | yes          |
| Documented as declared | The tables of datasets in the documentation give what the datasets declare.                         | an integration test                         | by hand (F6) |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                            | import-linter                               | yes          |

### 1.7 Not guaranteed, and documented as such

- **The correctness of the declarations.** Types and roles are a judgement.
- **The values of a file on the disk.** A changed value that keeps the shape, types, targets and
  levels is not seen. `force=True` builds the file again from the pinned source.
- **That a cached file matches the current `read`.** The name of the file comes from `version` and
  the digests of the source. So two classes with the same `name`, `version` and files share it: after
  `register_dataset(cls, exist_ok=True)`, the file of the replaced class is loaded without any
  message **[verified]** (decision D3).
- **That every damaged file is reported.** `polars` can abort the process on a corrupted file.
- **That a second source is right,** and **the availability of a source**.
- **Unique rows.** Duplicates of the source are kept and counted by the summary.
- **The immutability of the frame.** After a column is added in place, `format_summary` raises a
  `KeyError` **[verified]**. `raw.check()` reports the change.
- **The order and the files of the source.**
- **Splits, encodings and tensors.** `split_frame` is a random holdout.

## 2. Constraints

1. **Simple and easy to maintain.** No framework and no class hierarchy. A change fixes a property
   of section 1 or removes code.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola` and `polars`, and `rich` as an option.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors, download or displays.
5. **Versions stay at 1 until the first release.** A cached file is built again with `force=True`.
6. **`format_*` stays plain text and `rich` stays optional.**
7. **The layering of `import-linter` is kept.**

## 3. What differs today

`main` passes its unit and integration tests (1090 passed, 5 skipped) with 100% coverage, `ruff`,
`ty` and `lint-imports` **[verified]**. The download tests and the doctests were not run for this
review. The loading path (`core`, `datasets`, `download_file`) is sound and is kept: most of what
remains is in the displays and at the edges of the API.

| #   | Finding                                                                                                                                                                                                                                                                                                                                           | Status         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **The seed of a shuffle is loosely defined.** `seed` is required and typed `int`, although `seed=None` runs and gives a random order, which is wanted but not documented. `seed=float("nan")` is not `None` and gives a new order on each call. A `str`, a `float` and a `bool` are accepted.                                                     | **[verified]** |
| F2  | **`split_frame(frame, [5.0, 5.0], seed=0)`** passes its checks and fails later with `'float' object cannot be interpreted as an integer`.                                                                                                                                                                                                         | **[verified]** |
| F3  | **Some wrong declarations are accepted.** `RemoteFile(url=None)` is created, and `sha256=None` or `filename=None` fail with the message of `re` or `pathlib`. A `license` made of blanks is not "empty".                                                                                                                                          | **[verified]** |
| F4  | **The functions that take `names` disagree.** `download_datasets("compas")` says to give several names; `compute_status`, behind `format_status` and `print_status`, reports that `'c'` is unknown. A repeated name is downloaded once but listed and counted twice.                                                                              | **[verified]** |
| F5  | **The two forms of a display have drifted apart.** `format_catalog` has a `leaking` column and the sources; `print_catalog` has neither, so it shows a license without where to check it. `print_overview` has no `format_overview`.                                                                                                              | **[reading]**  |
| F6  | **The displays are written twice.** `display` is 1,307 of the 5,001 lines of `src`. The values are computed in `stats.py` for some displays and in `rich.py` for the overview; a task is formatted as a line, then split again on `": "`; the warning about licenses is written five times. The three tables of datasets in the docs are by hand. | **[reading]**  |
| F7  | **Small documentation defects.** The docstring of `BaseDataset.check` repeats a line; the shell command in the docstring of `examples/datasets_overview.py` was joined into one broken line; `dev/architecture.md` leaves out the status and says that `display.rich` has "the same displays" as `display.text`.                                  | **[verified]** |
| F8  | **Columns have no description.** `NumBank2NatlTradesWHighUtilization` or `AveOccup` cannot be understood from the frame, the `info` or a display, although their sources describe them.                                                                                                                                                           | **[reading]**  |

## 4. Target design

```text
fetch_dataset(name) -> BaseDataset.fetch
                         |
          download: sort_columns(read(paths)) -> check_frame -> Parquet
          load:     _read_cache -> check_frame -> RawData(frame, info)

format_x(obj) = to_text(make_x_report(obj))
print_x(obj)  = write(make_x_report(obj), console)
```

The data path does not change. The changes are in the displays, in a few argument checks and in the
documentation.

### 4.1 One description per display (F5, F6)

A display is described once, as data, and rendered by two generic functions.

```python
@dataclass(frozen=True)
class Cell:
    text: str
    tone: str = ""  # "", "good", "bad" or "notice": a color for rich, ignored by the text


@dataclass(frozen=True)
class Table:
    headers: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]
    right: tuple[str, ...] = ()  # the headers aligned on the right


@dataclass(frozen=True)
class Report:
    title: str
    fields: tuple[tuple[str, str], ...] = ()  # label and value, such as the license
    tables: tuple[Table, ...] = ()
    notes: tuple[str, ...] = ()  # warnings and sources
    tone: str = ""
```

| Module           | Contains                                                                                 |
| ---------------- | ---------------------------------------------------------------------------------------- |
| `display.report` | `Report`, `Table`, `Cell`                                                                |
| `display.stats`  | One builder per display: `make_summary_report`, `make_overview_report`, and so on        |
| `display.text`   | `to_text(report)` and the five `format_*`, each one line                                 |
| `display.rich`   | `write_report(report, console)` and the five `print_*`, each `check_rich()` and one line |

- A display is added or changed in its builder only, and both forms follow.
- `ColumnStats`, `SummaryStats`, `CatalogRow` and `DatasetStatus` are deleted: the rows of a `Table`
  replace them. `_make_count` becomes a `tone`.
- The content of a display is tested once, on its `Report`. The renderers are tested with a toy
  report.
- `format_overview(info)` is added.
- `format_catalog` and `print_catalog` have the columns `name`, `rows`, `features`, `tasks` and
  `license`, without `leaking`, as chosen for `print_catalog`. The sources are notes under the table
  in both (decision D2). `rich` keeps the license in the table; the text also lists it below, as
  today, so a long license does not widen the table. This is a choice of layout of the renderer.

This reverses the choice of [`display_backends.md`](display_backends.md), section 3.2, which kept
two layouts because a shared description would limit `rich`. It was made for three displays. There
are five now, two of them have already diverged, and none uses a feature of `rich` beyond a title,
lines, tables and colors. What is lost is the color of each column and the inner panels (decision
D1).

A prototype of the check report on this model gives a `str` **identical** to the one of
`format_check_report` today, and a `rich` table in a panel, with the two renderers in about 30 lines
**[verified]**. The expected size of `display` without docstrings goes from about 600 lines to about
400; this is an estimate, and the main gain is that the two forms cannot differ.

### 4.2 An optional integer seed (F1, F2)

`shuffle_rows(frame, *, seed: int | None = None)` and
`split_frame(frame, sizes, *, seed: int | None = None)`:

- with an integer, the order is the same on every call, as today;
- with `None` or no seed, the order is random and not reproducible;
- any other seed, such as a `float` (`NaN` included), a `str` or a `bool`, raises a `TypeError`.

The check is `coola.validation.validate_int` when `seed` is not `None`. `split_frame` validates each
size the same way. The user guide, which says that the seed is required, is updated and tells to
give a seed for a result that must be reproduced.

### 4.3 Complete argument checks (F3)

| Refused                                           | Error        |
| ------------------------------------------------- | ------------ |
| `filename`, `url` or `sha256` that is not a `str` | `TypeError`  |
| an empty `url`                                    | `ValueError` |
| a `license` that is empty or made of blanks       | `ValueError` |

The URL is still parsed only when it is downloaded: `download_file` owns that rule.

### 4.4 One implementation for `names` (F4)

`datasets.registry.resolve_names(names)` is public and returns the names that `download_datasets`
and the status displays use: all the registered ones for `None`, without repetition, after checking
every one, with the `TypeError` for a `str`.

### 4.5 Documentation that cannot drift (F6, F7)

- An integration test reads the tables of datasets of the README, the home page and the guide, and
  compares each row with the `info` of the dataset (name, rows, features, task). The test reads files
  that the source distribution does not ship, so it is excluded from it, as the tests of `examples/`
  are.
- The four doctests that print the whole result of `list_datasets()` use a membership
  (`"compas" in list_datasets()`), so a new dataset does not edit them.
- The three defects of F7 are fixed, and `dev/architecture.md` gets the new modules.

### 4.6 Column descriptions (F8)

`Column` gets one optional field, the last one, so no declaration changes:

```python
Column(pl.Int64, "numerical", description="Number of credit inquiries in the last 6 months")

raw.info.columns["NumInqLast6M"].description  # str, or None if not known
```

- A description that is not a `str` raises a `TypeError`, a blank one a `ValueError`.
- It is one short sentence in our own words, not a copy of the text of the source.
- It is information only: no check, cache file or feature selection depends on it.
- It is part of the equality of a `Column`, as every other field.
- It can be wrong, like the rest of the metadata: the existing license and information notice covers
  it. The source of the descriptions of a dataset is cited once, in its module and in its section of
  the guide.
- `format_overview` and `print_overview` show a `description` column if at least one column has one.
  The summary does not, since its table is already wide.

The sources, in the order of preference: the documentation published with the data, then the library
or page that the dataset is downloaded from or modelled on, then a paper. What was looked up:

| Dataset              | Source of the descriptions                                                                                                                                                                                                                                                   | Coverage                         | Status                    |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- | ------------------------- |
| `fico_heloc`         | The [data dictionary](https://github.com/5teffen/FICO-xML-Challenge/tree/056ca9505910db184c10d20457551ab48925e317/xML%20Challenge%20Dataset%20and%20Data%20Dictionary) beside the CSV file that is downloaded.                                                               | all 24 columns                   | **[verified]**            |
| `california_housing` | The [description of scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/descr/california_housing.rst), whose columns the dataset has.                                                                                                      | all 9 columns                    | **[verified]**            |
| `compas`             | [Chen and Zhang](https://arxiv.org/pdf/2301.07060), section 4.1.1. The README of ProPublica describes no column. The paper uses a simplified dataset and names its features `x1`, ..., so each match with a column is our judgement. Other columns stay without description. | a few columns (age, counts, ...) | to check column by column |
| `credit_card_fraud`  | The [page of the source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): `Time`, `Amount`, `Class`, and `V1` to `V28`, which are principal components of confidential features.                                                                                    | all 31 columns                   | page not checked          |

The paper of Chen and Zhang also lists the features of FICO HELOC, with the wording of the data
dictionary (the first 17 compared), so the dictionary is the source to cite.

## 5. Public API after the change

| Today                                              | Target                                      |
| -------------------------------------------------- | ------------------------------------------- |
| `seed` is required                                 | optional, `None` by default                 |
| a `str`, `float` or `bool` seed is accepted        | `TypeError`                                 |
| `RemoteFile(..., url=None)` is accepted            | `TypeError`                                 |
| `format_status("compas")`: unknown name `'c'`      | `TypeError` that says what to give          |
| a repeated name is listed twice by the status      | listed once                                 |
| no `format_overview`                               | `format_overview(info)`                     |
| `format_catalog` has a `leaking` column            | a `license` column instead                  |
| `print_catalog` shows no source                    | sources under the table                     |
| `display.stats.ColumnStats` and three other values | removed, see `display.report`               |
| no description of a column                         | `Column.description`, shown by the overview |

Unchanged: the rest of `xaidata.core`, `fetch_dataset` and the other functions of
`xaidata.datasets`, the names and arguments of the `format_*` and `print_*` that exist, the frames,
the order of a seeded shuffle and the Parquet files (no file has to be built again).

## 6. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).
Each step updates the docstrings, the guides and the tests.

| Step | Branch                           | Change                                                     | Findings | Breaking | After | PR  |
| ---- | -------------------------------- | ---------------------------------------------------------- | -------- | -------- | ----- | --- |
| 1    | `feat/optional-shuffle-seed`     | §4.2                                                       | F1, F2   | yes      |       | #153|
| 2    | `bugfix/check-remote-file`       | §4.3                                                       | F3       | yes      |       | #154|
| 3    | `refactor/resolve-dataset-names` | §4.4                                                       | F4       | yes      |       | #155|
| 4    | `refactor/display-report`        | §4.1 for the check report and the status                   | F6       | yes      | 3     |     |
| 5    | `refactor/display-report-info`   | §4.1 for the summary, the overview and the catalog         | F5, F6   | yes      | 4     |     |
| 6    | `test/documented-datasets`       | §4.5, move the Properties of section 1 into the user guide | F7       | no       | 5     |     |
| 7    | `feat/column-descriptions`       | §4.6, the field and the descriptions of the datasets       | F8       | no       |       |     |
| 8    | `feat/show-column-descriptions`  | §4.6, the column of the overview                           | F8       | no       | 5, 7  |     |

Steps 1, 2 and 7 are independent. Steps 3 to 6 are stacked, and step 8 needs 5 and 7. After them,
the next work is datasets (section 9), not design.

## 7. Tests and gates

The conventions of `CLAUDE.md` apply. Every step keeps 100% coverage and passes `ruff`, `ty`,
`lint-imports`, `inv test.doctest` and `inv doc.build`. A regression test of each defect fails
without its fix.

- **Seeds and sizes:** a literal order for a given seed is unchanged; no seed and `None` keep every
  row; `1.5`, `NaN`, `True` and `"a"` are refused, and so is a size that is not an integer.
- **Remote files and licenses:** one test per line of the table of §4.3, with a `match`.
- **Names:** a `str`, an unknown name and a repeated name, for the download and for the status.
- **Reports:** one test per builder against a complete literal `Report`; `to_text` and
  `write_report` on a toy report, with each tone.
- **Displays:** before step 4, record the output of each `format_*`, and keep it identical for the
  check report, the status and the summary. An integration test calls both forms of each display on
  the registered datasets without patching.
- **Descriptions:** the refused values; a literal description for a column of each dataset; every
  column of `fico_heloc` and `california_housing` has one; the overview with and without
  descriptions.
- **Documentation:** the test of §4.5 fails when a number of a table is changed.

## 8. Decisions for the maintainers

**D1. One description for the displays?** _Recommended: yes._ Parity becomes structural and a
display is written once. The cost is a plainer `rich` output: no inner panels and no color per
column. Alternative: keep the two layouts, add `format_overview`, align the catalogs and add a test
that compares their values. It is less work, but each change is still made twice.

**D2. What does the catalog show?** _Recommended: no `leaking` column, and the sources under the
table, in both forms._ The column was removed from `print_catalog` (#146), and a license without its
source cannot be checked. Alternative: keep `leaking` in both, it tells the user that a dataset has
traps.

**D3. Separate the cached files of two classes with the same name?** _Recommended: no,_ document it
in `register_dataset`: with `exist_ok=True`, use another `name`, `version` or `force=True`. Putting
the class or its `read` in the file name makes a rename rebuild every file.

**D4. Remove `RawData.feature_names` and `target_names`,** which repeat `info`? _Recommended: no._
They are one line each and are how a frame is used.

**D5. Simplify `download_file`?** _Recommended: no._ It is the largest helper, but retry, redaction
and truncated responses each serve a property.

**D6. Which columns of COMPAS get a description?** _Recommended: only the ones that a source
describes,_ as asked: partial coverage is fine. Alternative: write the others from the
[analysis of ProPublica](https://github.com/propublica/compas-analysis), after checking each one.

## 9. Not covered

- **New datasets.** The package has 4 of the core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md). Bike Sharing, Adult, Wine Quality and Telco
  Customer Churn are candidates, one pull request each, following the
  [rules](../docs/docs/uguide/custom_datasets.md#rules-for-the-datasets). This is the largest gain
  in usefulness.
- **Other column metadata,** such as units, or the monotonicity constraints that the data dictionary
  of FICO HELOC gives. The constraints would be useful for interpretable models, as a separate field.
- **Removing old Parquet files** and temporary directories left by a killed process.
- **Checks of ranges or distributions,** and a command line.
- The workflows, `.make/` and `dev/` were not reviewed.

## Appendix: effect on the size of `display`

| Module                | Lines today (without docstrings) | Expected after |
| --------------------- | -------------------------------: | -------------: |
| `display/__init__.py` |                               28 |             30 |
| `display/report.py`   |                                0 |             25 |
| `display/stats.py`    |                              203 |            220 |
| `display/text.py`     |                              109 |             50 |
| `display/rich.py`     |                              258 |             90 |
| Total                 |                              598 |            415 |

The figures after the change are estimates.
