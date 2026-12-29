# `xaidata`: target state and the changes to reach it

This document describes the design that `xaidata` should have, then the changes to make to the
current implementation (`main`, `bdd6d53`) to get there. It replaces the previous version, whose
steps are all merged (#116 to #119 and #121). The aim is a small package that is easy to maintain:
**one way to declare a dataset, one path that reads and checks its data, one place for each fact**.
Breaking changes are accepted, and the future state is more important than the past one.

The architecture is sound and is kept. What remains is a gap between what the package promises and
what a declaration enforces: types that match more than they say, columns without a type,
contradictions that are accepted, and rules that are not written for the next datasets.

Evidence comes from probes run on `main` with `polars` 2.2.0 and `coola` 2.0.0, on the four real
datasets and on small frames (scripts kept outside the repository). Items marked **[verified]** were
reproduced; **[reading]** comes from the code. Nothing in `src`, `tests` or `docs` was changed.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one with the values of its source, in a canonical order, with what is declared about its columns.
These are the rules that the package keeps. They are the ones of the
[user guide](../docs/docs/uguide/datasets.md#properties), and each one should be true **by
construction**, not by the discipline of each dataset. "Today" says whether `main` has it.

### 1.1 Safe by default

| Property        | Statement                                                                                                                                                                     | Enforced by                   | Today |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | ----- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function | yes   |

It has three deliberate exceptions, where another property wins:

- **Sensitive columns are features** (`sex`, `race`, `age` and `age_cat` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased. A default shuffle would
  need a hidden seed. `shuffle_rows` and `split_frame` take an explicit one.
- **Markers of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC look like numbers),
  because the values are the ones of the source. `replace_missing_values` replaces them.

`format_summary` is an explicit request to describe the data: it gives ranges and target counts, so it
is not covered by this property.

### 1.2 The data

| Property              | Statement                                                                                                  | Enforced by                     | Today |
| --------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------- | ----- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as. | `read`, the pinned fingerprints | yes   |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns.                             | `RawData`                       | yes   |
| Reproducible shuffle  | A random order comes from an explicit seed only.                                                           | `shuffle_rows`                  | yes   |
| One name, one frame   | A dataset name and version give one frame. No option changes it: a variant is another dataset.             | cache name, `BaseDataset`       | yes   |
| Pinned                | Every downloaded file is checked against a SHA-256 digest.                                                 | `RemoteFile`, `download_file`   | yes   |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.       | `tests/downloads/`              | yes   |

### 1.3 The declarations

| Property                | Statement                                                                                                          | Enforced by                        | Today           |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------- | --------------- |
| Declared, not guessed   | Names, types of `polars`, column types, roles, levels, positive classes and missing codes are written in the code. | `Column`, `DatasetInfo`            | partly (F2)     |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                          | `Column`                           | no (F1)         |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it has one implementation.               | `Column`, `DatasetInfo`            | yes             |
| Consistent declarations | A declaration that is contradictory or of the wrong type raises when it is created.                                | `Column`, `DatasetInfo`, `RawData` | partly (F3, F4) |
| Safe features           | No default feature is leaking, constant or a copy of another one, and every constant or copy is declared as such.  | `DatasetInfo.feature_names`        | partly (F5)     |
| Honest about licenses   | `license` states only what the source declares, and the user is given the page of the original source.             | `DatasetInfo`, integration tests   | yes             |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                             | dataclasses, `FrozenDict`          | yes             |

### 1.4 Verification and errors

| Property                 | Statement                                                                                                    | Enforced by                  | Today       |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ | ---------------------------- | ----------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                               | `_read_cache`, `check_frame` | yes         |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.              | `_read_cache`                | yes         |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                    | `check_frame`                | yes         |
| No value shown           | A report, a `repr` and an error raised by `xaidata` give names, types and counts, never a value of the data. | `describe_dtype`, `download` | yes         |
| Actionable errors        | An error names what is wrong and what to do.                                                                 | all public functions         | partly (F6) |

### 1.5 The disk, the network and the installation

| Property               | Statement                                                                                           | Enforced by                    | Today       |
| ---------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------ | ----------- |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.   | `get_data_dir`, `RemoteFile`   | partly (F7) |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it. | `BaseDataset`                  | yes         |
| No partial file        | The Parquet file is moved in place once complete and checked.                                       | `BaseDataset`                  | yes         |
| Parquet only           | After a download, the directory holds no file of the source.                                        | `BaseDataset`                  | yes         |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.               | `download_file`, `BaseDataset` | yes         |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                       | `get_data_dir`                 | yes         |
| Light                  | Importing the package imports no optional library, and a plain install loads every dataset.         | lazy imports, package checks   | yes         |
| Extensible             | A new dataset is one class with `info`, `files` and `read`.                                         | `BaseDataset`, the registry    | yes         |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                                      | import-linter                  | yes         |

### 1.6 Not guaranteed, and documented as such

- **The correctness of the declarations.** Types and roles are a judgement.
- **The values of a file on the disk.** A changed value that keeps the shape, types, targets and
  levels is not seen. `force=True` builds the file again from the pinned source.
- **That a cached file matches the current `read`.** The name of the file comes from `version` and
  the digests of the source. A change of `read` that keeps the schema needs a new version or
  `force=True`.
- **That every damaged file is reported.** `polars` can abort the process on a corrupted file.
- **That a second source is right,** and **the availability of a source**.
- **Unique rows.** Duplicates of the source are kept and counted by `format_summary`.
- **The immutability of the frame.** `RawData` does not see a change made in place.
- **The order and the files of the source.** They are not kept, so a split that a source makes by
  file or by position is lost (§4.6).
- **Splits, encodings and tensors.** `split_frame` is a random holdout; the protocol of a paper
  belongs to the experiment.

## 2. Constraints

1. **Simple and easy to maintain.** No new module, layer, class hierarchy or framework. A change
   fixes a property of section 1 or removes code.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola` and `polars`.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors or download.
5. **Versions stay at 1 until the first release.** A cached file is built again with `force=True`.
6. **Displays stay plain logging.**
7. **No slower than today.** `load` takes 5 to 48 ms on the four datasets **[verified]**: speed
   needs no work.

## 3. What differs today

`main` passes 865 unit and integration tests with 100% coverage, `ruff`, `ty` and `lint-imports`,
and the four real datasets download, pass their checks and load **[verified]**. The findings are
about what these tests do not cover.

| #   | Finding                                                                                                                                                                                                                                                                                                                                                          | Status         |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **A `dtype` given as a class matches any parameters.** With `Column(pl.Datetime)`, a column in milliseconds with the time zone UTC passes; with `Column(pl.List)`, a list of strings passes; with `Column(pl.Enum)`, any enum passes and the column has no levels. `Column.__hash__` is written by hand only because a class and an instance compare equal.      | **[verified]** |
| F2  | **The column type is optional.** A `Column` defaults to `unknown`, so `feature_names(types=("numerical",))` silently leaves out a feature that nobody typed, and a target without a type has no task: `info.tasks` is `{}`. The built-in datasets avoid it only because two integration tests say so. `_format_type` has a special case for `unknown`.           | **[verified]** |
| F3  | **Contradictions are accepted.** A target with the role `leakage` or `identifier`; a role written twice; `None` in `levels` or `missing_codes`, although a null is never listed.                                                                                                                                                                                 | **[verified]** |
| F4  | **Argument types are not checked.** `version=1.5` (it becomes part of the file name), `num_rows=1.5`, `source=3` and `columns={1: Column(pl.Int64)}` are accepted.                                                                                                                                                                                               | **[verified]** |
| F5  | **`violent_recid` of COMPAS is constant** (7,214 nulls) but has only the role `leakage`, so `include_leakage=True` returns a constant feature. The guide defines `redundant` as constant or a copy.                                                                                                                                                              | **[verified]** |
| F6  | **A `LazyFrame` given to `RawData`** fails with `AttributeError: 'LazyFrame' object has no attribute 'shape'`, after three `PerformanceWarning`.                                                                                                                                                                                                                 | **[verified]** |
| F7  | **`data_dir=""` is the current directory,** while `XAI_DATA_DIR=""` is refused. A caller that passes `os.environ.get("MY_DIR", "")` writes the datasets where it runs.                                                                                                                                                                                           | **[verified]** |
| F8  | **The next datasets have no written rule** for a marker of missing value that is a text (`?` in Adult), for a split that a source makes by file (`adult.data` and `adult.test`), or for variants in one archive (the hourly and daily files of Bike Sharing). Each pull request would decide again, and two of these choices cannot be changed without breaking. | **[reading]**  |

## 4. Target design

```text
fetch_dataset(name) -> BaseDataset.fetch
                         |
          download: sort_columns(read(paths)) -> check_frame -> Parquet
          load:     _read_cache -> check_frame -> RawData(frame, info)
                                                    frame.schema == info.schema, exactly
```

The data path does not change. The changes are in what `Column`, `DatasetInfo`, `RawData` and
`get_data_dir` accept.

### 4.1 Exact types (F1)

`Column` stores an instance of `pl.DataType`. A class without parameter to choose becomes its
instance (`pl.Int64` to `pl.Int64()`, `pl.Datetime` to microseconds without time zone, the default
of `polars`). A class that needs a parameter (`pl.Enum`, `pl.List`, `pl.Array`, `pl.Struct`) raises
a `TypeError` that says to give it.

```python
if isinstance(self.dtype, pl.datatypes.DataTypeClass):
    object.__setattr__(self, "dtype", _instantiate(self.dtype))  # TypeError for pl.Enum, ...
```

Declarations are written as today. `dtype`, `DatasetInfo.schema` and the schema checks then use one
kind of value, and the hand-written `Column.__hash__` is deleted: the one of the dataclass is right.
`pl.Decimal` has defaults in `polars` (38 digits, scale 0), which a declaration of decimals should
write.

### 4.2 A type for every column that needs one (F2)

`ColumnType.UNKNOWN` is removed, and `Column.type` is `ColumnType | None`, `None` by default.
`DatasetInfo` requires:

- a type for every column without the role `identifier`, `date` or `text`;
- for every target, a type that gives a task: `numerical`, `ordinal`, or `categorical` with at least
  two levels. `mixed` is refused.

So `types=` never drops a column by accident, and `info.tasks` has every target. `_format_type`
becomes `column.type or ""`. A column is declared completely or not at all, at the cost of one
argument in the toy examples:

```python
DatasetInfo(name="toy", license="CC0 1.0", columns={"age": Column(pl.Int64, "numerical")})
```

### 4.3 Refused declarations (F3, F4)

| Refused                                                                          | Error        |
| -------------------------------------------------------------------------------- | ------------ |
| a target with the role `identifier`, `date`, `text`, `redundant` or `leakage`    | `ValueError` |
| a role written twice                                                             | `ValueError` |
| `None` in `levels` or `missing_codes`                                            | `ValueError` |
| a column name that is not a string, `source` that is neither a string nor `None` | `TypeError`  |
| `version` or `num_rows` that is not an `int`                                     | `TypeError`  |

A `sensitive` target stays allowed. The type and membership checks use `coola.validation`.

### 4.4 Arguments of the functions (F6, F7)

- `RawData` validates that `frame` is a `pl.DataFrame` and raises a `TypeError`. It does not collect
  a `LazyFrame` for the user.
- `get_data_dir` refuses an empty `data_dir`, as it refuses an empty `XAI_DATA_DIR`. The current
  directory is written `"."`.

### 4.5 COMPAS (F5)

`violent_recid` gets the roles `("leakage", "redundant")`. It is never a feature:
`feature_names(include_leakage=True)` gives 23 names instead of 24, and the default stays 15. A
download test says that every constant column of every dataset has the role `redundant`.

### 4.6 Rules for the next datasets (F8)

These are written in the guide, next to "To add a dataset". None needs a change of the code.

| Case                                                   | Rule                                                                                                                         |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| A marker of missing value that the `dtype` can hold    | It stays a value and is declared in `missing_codes` (`-9`, or `"?"` in a string column).                                     |
| A marker that the `dtype` cannot hold, an empty field  | It is a null (a text in a numeric column, such as a blank `TotalCharges`). The docstring says so.                            |
| A source split in several files                        | The files are concatenated, and the split is not kept, unless a paper to reproduce needs it (decision D3).                   |
| Variants in one source (hourly and daily Bike Sharing) | One dataset per variant, each with its `name`. They share `files` and a private reader.                                      |
| A column that sums to the target (`casual`, ...)       | The role `leakage`.                                                                                                          |
| A file that `read_csv` cannot read (no header, ...)    | `read` calls `polars` directly, as California Housing does. An option enters `xaidata.utils` when a second dataset needs it. |
| A source that needs an account or credentials (MIMIC)  | Not supported: a pinned URL cannot provide it.                                                                               |

## 5. Public API after the change

| Today                                      | Target                   |
| ------------------------------------------ | ------------------------ |
| `column.dtype` is a class or an instance   | always an instance       |
| `Column(pl.Enum)`, `Column(pl.List)`       | refused                  |
| `Column.type` is `ColumnType.UNKNOWN`      | `None`                   |
| `ColumnType` has 5 members                 | 4                        |
| untyped features and targets               | refused by `DatasetInfo` |
| `info.tasks` can miss a target             | has every target         |
| `data_dir=""` is the current directory     | `ValueError`             |
| COMPAS: 24 features with `include_leakage` | 23                       |

Unchanged: the modules, the functions of `xaidata.datasets`, the methods of `BaseDataset` and
`RawData`, `replace_missing_values`, `xaidata.utils`, the frames and the Parquet files (no file has
to be built again).

## 6. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).
Each step updates the docstrings, the guide (with its Properties tables) and the tests.

| Step | Branch                             | Change                                            | Findings | Breaking | After | PR   |
| ---- | ---------------------------------- | ------------------------------------------------- | -------- | -------- | ----- | ---- |
| 1    | `refactor/exact-dtypes`            | §4.1                                              | F1       | yes      |       | #124 |
| 2    | `refactor/require-column-types`    | §4.2, the example of the overview                 | F2       | yes      | 1     | #125 |
| 3    | `bugfix/refuse-wrong-declarations` | §4.3                                              | F3, F4   | yes      | 2     | #126 |
| 4    | `bugfix/check-frame-and-data-dir`  | §4.4                                              | F6, F7   | yes      |       | #127 |
| 5    | `bugfix/compas-violent-recid`      | §4.5                                              | F5       | yes      |       | #129 |
| 6    | `docs/add-dataset-rules`           | §4.6, move the Properties to the top of the guide | F8       | no       |       | #130 |

Steps 1 to 3 change the same two classes, so they are stacked. Steps 4 to 6 are independent. After
them, the next work is datasets (section 9), not design.

## 7. Tests and gates

The conventions of `CLAUDE.md` apply. Every step keeps 100% coverage and passes `ruff`, `ty` and
`lint-imports`. A regression test of each finding fails without its fix.

- **Exact types:** `Column(pl.Datetime).dtype` against a literal; a frame in another time unit or
  time zone is refused; each class that needs a parameter is refused; equal columns have equal
  hashes.
- **Column types:** one test per role that allows no type; an untyped feature and each kind of
  target without task are refused.
- **Refused declarations:** one test per line of the table of §4.3, with a `match`.
- **Arguments:** a `LazyFrame` and `data_dir=""` are refused; `data_dir="."` is accepted.
- **COMPAS:** the literal names with `include_leakage=True`; the download test of constant columns.
- **Downloads:** `inv test.downloads` by hand in the pull requests of steps 1, 2 and 5, because CI
  runs them weekly only.

## 8. Decisions for the maintainers

**D1. Require the column types?** _Recommended: yes._ It makes `types=` and `tasks` complete by
construction. Alternative: keep `unknown` and require a type only for targets, which is shorter to
write but keeps the silent omission.

**D2. Keep accepting a class as `dtype`?** _Recommended: yes, converted._ `pl.Int64` is how `polars`
code is written. Alternative: require instances, one branch less and `pl.Int64()` everywhere.

**D3. Keep the split of a source?** _Recommended: not by default._ A paper usually states its own
protocol of split. If one needs the split of the source, the dataset gets a column
`split` with the role `identifier`, decided when it is added, since adding it later changes the
frame.

**D4. Simplify `download_file`?** _Recommended: no._ It is the largest module of `utils` (retry,
redaction of secrets, truncated responses), but each part serves a property and is tested.

**D5. Put the schema in the name of the cached file,** so a changed declaration builds the file
again? _Recommended: no._ `load` already refuses a different schema and says to use `force=True`.

**D6. Keep the canonical order?** _Recommended: yes._ It makes two sources comparable and costs at
most 48 ms **[verified]**.

## 9. Not covered

- **New datasets.** The package has 4 of the 10 core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md). Bike Sharing, Adult, Wine Quality and Telco
  Customer Churn are candidates, one pull request each, after checking the source, the terms and a
  second source. This is the largest gain in usefulness. A helper to read a member of an archive
  comes with the second dataset that needs one.
- **Removing old Parquet files,** and temporary directories left by a killed process.
- **Checks of ranges or distributions,** and a command line.
- **The `noqa: S311` of `shuffle_rows`:** the reproducible generator is what the function is for.
- The workflows, `.make/` and `dev/` were not reviewed.
