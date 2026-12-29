# `xaidata`: target state and the changes to reach it

This document defines the properties of `xaidata`, then the design that it should have and the
changes that take `main` (`529e2cc`) there. It replaces the previous version, whose steps are all
merged (#153 to #157, #159, #161 and #162). The aim is a small package that is easy to maintain:
**one way to declare a dataset, one path that reads and checks its data, one description of each
display, one place for each fact**. Breaking changes are accepted, and the future state is more
important than the past one.

Items marked **[verified]** were reproduced on `main` with `polars` 2.2.0, `coola` 2.0.1 and `rich`
15.0.0, with small scripts kept outside the repository. Items marked **[reading]** come from the
code. This document changes nothing in `src`, `tests` or `docs`.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, in a canonical column and row order, with what is declared about its
columns. These are the properties of the target state. A property that `main` does not fully keep
names its finding (section 3). The [user guide](../docs/docs/uguide/datasets.md#properties) holds the
version for users, and each step of section 6 updates it.

### Safe by default

| Property        | Statement                                                                                                                                                                     | Enforced by                   |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function |

Three exceptions are deliberate: sensitive columns are features, the rows are sorted and not
shuffled, and the codes of missing values stay in the frame.

### The data

| Property              | Statement                                                                                                  | Enforced by                     |
| --------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as. | `read`, the pinned fingerprints |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns.                             | `RawData`                       |
| Reproducible shuffle  | With a seed, the same data and seed give the same order. Without one, the order is random.                 | `shuffle_rows`                  |
| One name, one frame   | A dataset name and version give one frame. A variant is another dataset.                                   | cache name, `BaseDataset`       |
| Pinned                | Every downloaded file is checked against a SHA-256 digest.                                                 | `RemoteFile`, `download_file`   |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.       | `tests/downloads/`              |

### The declarations

| Property                | Statement                                                                                                            | Enforced by                            |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| Declared, not guessed   | Types, roles, levels, positive classes and missing codes are written in the code.                                    | `Column`, `DatasetInfo`                |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                            | `Column`                               |
| Typed columns           | Every column has a type, unless it is an `identifier`, a `date` or a `text`, and every target has a task.            | `DatasetInfo`                          |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it is computed once.                       | `Column`, `DatasetInfo`                |
| Consistent declarations | A contradictory or wrongly typed declaration raises when it is created. It is never silently reinterpreted. (F1, F2) | `Column`, `DatasetInfo`, `BaseDataset` |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable. (F1)                                          | dataclasses, `FrozenDict`              |
| Stated order            | The targets and their tasks are in the declared order of `targets`; the other columns are sorted by name. (F5)       | `DatasetInfo`                          |
| Safe features           | The default features have no column declared as leaking the target, constant or a copy of another one.               | `DatasetInfo.feature_names`            |
| Honest about licenses   | `license` states only what the source declares, and every display of it gives the page of the source.                | `DatasetInfo`, the displays            |
| Described when known    | A column has the description that a cited source gives. It is never guessed.                                         | `Column`, the dataset rules            |

### Verification and errors

| Property                 | Statement                                                                                                                                        | Enforced by                      |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                                                                   | one method that reads and checks |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.                                                  | the same method                  |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                                                        | `check_frame`                    |
| No value shown           | A report, a `repr` and an error of `xaidata` give names, types and counts, never a value of the data.                                            | `describe_dtype`, `download`     |
| Actionable errors        | A wrong argument raises a `TypeError` or a `ValueError` that names it and says what to give, never an `AttributeError` from the inside. (F2, F3) | all public functions             |

### The displays

| Property          | Statement                                                                                                                  | Enforced by               |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| Two forms         | Every display has a `format_*` (plain text) and a `print_*` (`rich`).                                                      | `xaidata.display`         |
| Same content      | Both forms show the same values and notes. Only the layout and colors differ.                                              | one description, `Report` |
| Complete overview | The overview shows everything that is declared about each column, including levels, positive class and missing codes. (F4) | `make_overview_report`    |
| No side effect    | `format_*` returns a `str` and writes and logs nothing. A display downloads nothing.                                       | `xaidata.display`         |

The overview and the summary show the **declared** levels. This is what the user asks for, so it is
not covered by "No value shown".

### The disk, the network and the installation

| Property               | Statement                                                                                                 | Enforced by                                 |
| ---------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.         | `get_data_dir`, `DatasetInfo`, `RemoteFile` |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it.       | `BaseDataset`                               |
| No partial file        | The Parquet file is moved in place once complete and checked.                                             | `BaseDataset`                               |
| Parquet only           | After a download, its directory holds no file of the source.                                              | `BaseDataset`                               |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.                     | `download_file`, `BaseDataset`              |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                             | `get_data_dir`                              |
| Light                  | Only `xaidata.display` imports an optional library, and a plain install loads every dataset.              | lazy imports, package checks                |
| Discoverable           | What is needed to load, describe and split a dataset is in `xaidata.datasets`, `core` and `display`. (F6) | the exports                                 |
| Extensible             | A new dataset is one class with `info`, `files` and `read`. It gets the checks and displays for free.     | `BaseDataset`, the registry                 |
| Documented as declared | The tables of datasets in the documentation give what the datasets declare.                               | an integration test                         |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                                  | `import-linter`                             |

Not guaranteed: the correctness of the declarations, the values of a cached file changed by hand, the
availability of a source, the order of the source, unique rows, the immutability of the frame, and
splits other than a random holdout. The
[user guide](../docs/docs/uguide/datasets.md#not-guaranteed) gives the details.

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

`main` passes its unit and integration tests (1263 passed, 5 skipped) with 100% coverage, `ruff`,
`ty`, `lint-imports`, `inv test.doctest` and `inv doc.build` **[verified]**. The download tests were
not run. The architecture is sound and is kept: the loading path, the one set of checks and the one
description per display. What remains is at its edges: what a declaration accepts, what a wrong
argument says, and what a user can see and reach.

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Status         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **Contradictory declarations are accepted.** A code of a missing value can be a level and the positive class: `replace_missing_values(raw, include_targets=True)` then turns every positive row into a null. A repeated code is accepted, while a repeated role or level is not. `positive_class=True` is accepted for integer levels. A list as a code of a `pl.List` column gives a `Column` that cannot be hashed; as a level, it raises the raw error of `set`. | **[verified]** |
| F2  | **A wrong dataset class fails from the inside.** `files = ("a",)`, `files = RemoteFile(...)` without a tuple, and an `info` that is a `dict` raise `AttributeError` or `TypeError` with no hint. A `read` that returns `None` or a `LazyFrame` raises `AttributeError` (after a `PerformanceWarning` for the `LazyFrame`).                                                                                                                                          | **[verified]** |
| F3  | **Wrong arguments give unrelated errors.** `format_overview("compas")`, `format_overview(CompasDataset)`, `format_catalog(["compas"])`, `format_summary(frame)` and `replace_missing_values(frame)` raise `AttributeError`. `split_frame` with a generator of sizes says that the sum of sizes is 0.                                                                                                                                                                | **[verified]** |
| F4  | **The overview leaves out part of a declaration.** It shows no level, no positive class and no missing code. For FICO HELOC, the codes -7, -8 and -9 of 23 columns, which the user must know before using the values, are not shown by any display of the declaration.                                                                                                                                                                                              | **[verified]** |
| F5  | **The targets have two orders.** With `targets=("b", "a")`, `target_names` and the overview give `b, a`, while `info.tasks`, the summary and the catalog give `a, b`. The docstring of `tasks` states the second one. No dataset of the package has two targets.                                                                                                                                                                                                    | **[verified]** |
| F6  | **The common tasks need deep paths.** A split, which the guide asks for before any slicing, is imported from `xaidata.utils.rows`, a package of "helpers that know nothing about datasets". The declaration of a dataset, needed for `format_overview`, is `get_dataset_class(name).info`.                                                                                                                                                                          | **[reading]**  |
| F7  | **Some categorical columns of COMPAS have no levels** (`is_recid`, `is_violent_recid`, `event`), so their values are not checked.                                                                                                                                                                                                                                                                                                                                   | **[reading]**  |
| F8  | **Small defects.** A sentence of the docstring of `format_summary` is garbled ("distinct values for numbers and dates, its minimum and maximum"): distinct values are counted for every column. The license notice is also in four modules of `display` that declare no dataset, which `CLAUDE.md` does not ask for.                                                                                                                                                | **[reading]**  |

## 4. Target design

The shape does not change:

```text
xaidata.datasets   fetch_dataset(name)    get_dataset_info(name)
xaidata.core       BaseDataset -> RawData -> shuffle_rows, split_frame, replace_missing_values
xaidata.display    make_x_report(obj) -> format_x / print_x
```

### 4.1 Declarations that cannot contradict themselves (F1)

`Column` refuses, when it is created:

| Refused                                                 | Error        |
| ------------------------------------------------------- | ------------ |
| a repeated code of a missing value                      | `ValueError` |
| a code that is also a level                             | `ValueError` |
| a level, code or positive class that is not hashable    | `TypeError`  |
| a `bool` positive class of a column that is not boolean | `ValueError` |

The second line covers the positive class, which is a level. The declarations of the four datasets
already pass.

### 4.2 A checked dataset contract (F2)

`BaseDataset.validate_info`, which `__init__` and `register_dataset` already call, also checks that
`info` is a `DatasetInfo` and `files` a tuple of `RemoteFile`. `download` checks that `read` returns
a `pl.DataFrame` before it sorts its columns. Each check is one call to
`coola.validation.validate_isinstance`, whose message names what was expected.

### 4.3 Checked public arguments (F3)

The same function checks the object argument at the entry of each public function that takes one:
the five `make_*_report` (so both forms of a display), and `replace_missing_values`. Nothing is
converted: `format_overview("compas")` raises a `TypeError`, and section 4.6 gives the direct way.
`split_frame` reads `sizes` once, in a tuple, so any iterable works.

### 4.4 A complete overview (F4)

`make_overview_report` adds, with the rule that `description` already follows (a column of the table
only if at least one column has a value):

- a `levels` column, such as `Female, Male`;
- a `missing codes` column, such as `-9, -8, -7`;
- the positive class in the field of the targets:
  `two_year_recid (binary_classification, positive class: 1)`.

Both forms follow from the builder. `Table` and the renderers do not change.

### 4.5 One order of targets (F5)

`DatasetInfo.tasks` follows the order of `targets`. The summary, the overview and the catalog read
it, so they agree with `target_names`.

### 4.6 Shorter paths (F6)

- `shuffle_rows` and `split_frame` move to a new module `xaidata.core.split` and are exported by
  `xaidata.core`. `utils.rows` keeps `sort_rows`. There is no alias.
- `xaidata.datasets.get_dataset_info(name) -> DatasetInfo` returns what a dataset declares, without
  a data directory: `format_overview(get_dataset_info("compas"))`.

### 4.7 Levels of COMPAS (F7)

`is_recid`, `is_violent_recid` and `event` declare `levels=(0, 1)`, after their values are checked on
the source. The frame and the cache files do not change. If a column has other values, it keeps no
levels and its docstring says why.

### 4.8 Small defects (F8)

The sentence of `format_summary` is rewritten, and the notice is removed from the modules of
`display`. It stays in every module and class of a dataset, in the registry functions and in the
documentation.

## 5. Public API after the change

| Today                                             | Target                                              |
| ------------------------------------------------- | --------------------------------------------------- |
| `xaidata.utils.rows.shuffle_rows`, `split_frame`  | `xaidata.core.shuffle_rows`, `split_frame`          |
| `get_dataset_class(name).info`                    | `get_dataset_info(name)`, the class stays available |
| contradictory codes accepted                      | `ValueError` or `TypeError`                         |
| `AttributeError` for a wrong object               | `TypeError` that says what to give                  |
| overview without levels, codes and positive class | shown                                               |
| `info.tasks` in column order                      | in the order of `targets`                           |

Unchanged: `fetch_dataset`, `download_datasets`, `register_dataset`, `RawData`, `BaseDataset`,
`DatasetInfo`, the names and arguments of the `format_*` and `print_*`, the frames, the order of a
seeded shuffle and the Parquet files (no file has to be built again).

## 6. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).
Each step updates the docstrings, the guides, the properties of the user guide and the tests.

| Step | Branch                          | Change  | Findings | Breaking | After | PR   |
| ---- | ------------------------------- | ------- | -------- | -------- | ----- | ---- |
| 1    | `bugfix/check-column-codes`     | §4.1    | F1       | yes      |       | #164 |
| 2    | `bugfix/check-dataset-contract` | §4.2    | F2       | yes      |       | #165 |
| 3    | `bugfix/check-object-arguments` | §4.3    | F3       | yes      |       | #166 |
| 4    | `bugfix/order-target-tasks`     | §4.5    | F5       | yes      |       |      |
| 5    | `feat/complete-overview`        | §4.4    | F4       | yes      | 4     |      |
| 6    | `refactor/move-split-functions` | §4.6, 1 | F6       | yes      |       |      |
| 7    | `feat/get-dataset-info`         | §4.6, 2 | F6       | no       |       |      |
| 8    | `feat/compas-levels`            | §4.7    | F7       | no       |       |      |
| 9    | `docs/fix-display-docstrings`   | §4.8    | F8       | no       | 3     |      |

Step 1 comes first: it is the only finding that can silently change data.

## 7. Tests and gates

The conventions of `CLAUDE.md` apply. Every step keeps 100% coverage and passes `ruff`, `ty`,
`lint-imports`, `inv test.doctest` and `inv doc.build`. A regression test of each defect fails
without its fix.

- **Declarations and contract:** one test per refused value of §4.1 and §4.2, with a `match`; the
  declarations of the registered datasets are still accepted.
- **Arguments:** each public function with a wrong object; `split_frame` with a generator.
- **Overview:** complete literal `Report`s, with and without levels, codes and positive class.
- **Order:** a declaration with two targets given in reverse order.
- **Move:** the literal orders of the seeded shuffle tests are unchanged.
- **COMPAS:** `inv test.downloads` passes with the levels.

## 8. Decisions for the maintainers

**D1. Move the split functions to `core`?** _Recommended: yes._ They are part of the use of a
dataset, not internal helpers. Alternative: re-export them from `core` and keep the module, which
gives two paths to the same function.

**D2. Let the displays accept names?** _Recommended: no,_ add `get_dataset_info`. A display that
takes a name or an object needs two cases in each builder, and `display` would depend on the registry
for every display.

**D3. Refuse a code that is also a level?** _Recommended: yes._ A level such as "unknown" that a user
wants as a null is declared as a code only. Alternative: refuse only the positive class, which still
lets a null appear in a column whose levels say it cannot.

**D4. Merge the five `format_*` and `print_*` pairs into `format_report(report)`?** _Recommended:
no._ Each function is one line, and the pairs are what a user looks for.

**Kept on purpose:** `RawData.feature_names` and `target_names`, which repeat `info`; the retries and
redaction of `download_file`; one cache name for two classes with the same `name`, `version` and
files, which the guide documents.

## 9. Not covered

- **New datasets.** The package has 4 of the core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md). Bike Sharing, Adult, Wine Quality and Telco
  Customer Churn are candidates, one pull request each, following the
  [rules](../docs/docs/uguide/custom_datasets.md#rules-for-the-datasets). This is the largest gain
  in usefulness, and steps 1 to 3 make it safer.
- **More descriptions of COMPAS:** only the columns that a source describes have one.
- **Encodings and tensors, other splits, a command line.**
- **Removing old Parquet files** and temporary directories left by a killed process.
- The workflows, `.make/` and `dev/` were not reviewed.
