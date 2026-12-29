# `xaidata`: target state and the changes to reach it

This document describes the design that `xaidata` should have, then the changes to make to the
current implementation (`main`, `75aee9d`) to get there. It replaces the previous version, which was
written before #94 to #109. The aim is a small package that is easy to maintain: **one way to
declare a dataset, one path that reads and checks its data, one place for each fact**. Breaking
changes are accepted, and the future state is more important than the past one.

The architecture is sound and is kept. What remains is narrower: two ways to write a declaration
(complete for a dataset, partial for a `RawData`) and the code that bridges them, wrong
declarations that are accepted, default features that carry no information, and some overlap in the
checks and the API.

Evidence comes from probes run on `main` on the four real datasets (scripts kept outside the
repository). Items marked **[verified]** were reproduced; **[reading]** comes from the code. Nothing
in `src`, `tests` or `docs` was changed.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one with the values of its source, in a canonical order, with what is declared about its columns.
These are the properties of the [user guide](../docs/docs/uguide/datasets.md#properties), with the
changes of this design marked **(new)** or **(wider)**. Each one should be true **by
construction**, not by the discipline of each dataset. "Today" says if `main` has it.

### 1.1 Safe by default

| Property                    | Statement                                                                                                                                                                     | Enforced by                   | Today       |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | ----------- |
| Safe by default **(wider)** | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function | partly (F6) |

It has three deliberate exceptions, where another property wins:

- **Sensitive columns are features** (`sex`, `race`, `age` and `age_cat` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased. A default shuffle would
  need a hidden seed. `shuffle_rows` and `split_frame` take an explicit one.
- **Codes of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC look like numbers),
  because the values are the ones of the source. `replace_missing_values` replaces them.

`show_summary` is an explicit request to describe the data: it gives ranges and target counts, so it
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

| Property                          | Statement                                                                                                          | Enforced by                        | Today       |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------- | ----------- |
| Declared, not guessed **(wider)** | Names, types of `polars`, column types, roles, levels, positive classes and missing codes are written in the code. | `Column`, `DatasetInfo`            | partly (F1) |
| Declared once                     | Everything about a column is in its `Column`, and everything derived from it has one implementation.               | `Column`, `DatasetInfo`            | partly (F4) |
| Consistent declarations           | A declaration that is contradictory or of the wrong type raises when it is created.                                | `Column`, `DatasetInfo`, `RawData` | no (F2)     |
| Safe features                     | The default features have no column declared as leaking, constant or a copy of another feature.                    | `DatasetInfo.feature_names`        | partly (F6) |
| Honest about licenses             | `license` states only what the source declares, and the user is given the page of the original source.             | `DatasetInfo`, integration tests   | yes         |
| Immutable declarations            | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                             | dataclasses, `FrozenDict`          | yes         |

### 1.4 Verification and errors

| Property                 | Statement                                                                                                    | Enforced by                  | Today |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ | ---------------------------- | ----- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                               | `_read_cache`, `check_frame` | yes   |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.              | `_read_cache`                | yes   |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                    | `check_frame`                | yes   |
| No value shown           | A report, a `repr` and an error raised by `xaidata` give names, types and counts, never a value of the data. | `describe_dtype`, `download` | yes   |
| Actionable errors        | An error names the dataset and what to do.                                                                   | `BaseDataset`, the registry  | yes   |

### 1.5 The disk, the network and the installation

| Property               | Statement                                                                                           | Enforced by                    | Today |
| ---------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------ | ----- |
| Contained              | Nothing is written outside the data directory.                                                      | `DatasetInfo`, `RemoteFile`    | yes   |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it. | `BaseDataset`                  | yes   |
| No partial file        | The Parquet file is moved in place once complete and checked.                                       | `BaseDataset`                  | yes   |
| Parquet only           | After a download, the directory holds no file of the source.                                        | `BaseDataset`                  | yes   |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.               | `download_file`, `BaseDataset` | yes   |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                       | `get_data_dir`                 | yes   |
| Light                  | Importing the package imports no optional library, and a plain install loads every dataset.         | lazy imports, package checks   | yes   |
| Extensible             | A new dataset is one class with `info`, `files` and `read`.                                         | `BaseDataset`, the registry    | yes   |
| Layered                | `datasets` uses `core`, which uses `utils`, never the reverse.                                      | import-linter                  | yes   |

### 1.6 Not guaranteed, and documented as such

- **The correctness of the declarations.** Types and roles are a judgement.
- **The values of a file on the disk.** A changed value that keeps the shape, types, targets and
  levels is not seen. `force=True` builds the file again from the pinned source.
- **That a cached file matches the current `read`.** The name of the file comes from `version` and
  the digests of the source. A change of `read` that keeps the schema needs a new version or
  `force=True`. The same holds for two classes with the same `name` and files.
- **That every damaged file is reported.** `polars` can abort the process on a corrupted file.
- **That a second source is right,** and **the availability of a source**.
- **Unique rows.** Duplicates of the source are kept (F8).
- **The immutability of the frame.** `RawData` does not see a change made in place.
- **The order of the source.** It is not kept.
- **Splits, encodings and tensors.** `split_frame` is a random holdout; the protocol of a paper
  belongs to the experiment.

## 2. Constraints

1. **Simple and easy to maintain.** No new layer, class hierarchy or framework. A step removes more
   than it adds, or fixes a property of section 1.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola` and `polars`.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors or download.
5. **Versions stay at 1 until the first release.** A cached file is built again with `force=True`.
6. **Displays stay plain logging.**
7. **No slower than today.** `load` takes 6 to 44 ms on the four datasets **[verified]**: speed
   needs no work.

## 3. What differs today

| #   | Finding                                                                                                                                                                                                                                                                                                                                                      | Status         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| F1  | **Two kinds of declaration.** A dataset needs `name`, `columns` and every `dtype`; a `RawData` needs none of them. The optional fields cost `BaseDataset.validate_info` (checks them again), `RawData._complete_column` (fills them), a `dtype is None` case in `Column`, `DatasetInfo.schema` and two checks, and an empty `columns` case in `DatasetInfo`. | **[reading]**  |
| F2  | **Wrong declarations are accepted.** `DatasetInfo(columns={"a": pl.Int64})` is created, and `RawData` then fails with `AttributeError: type object 'Int64' has no attribute 'dtype'`. `Column("Int64")` and `Column(int)` are accepted.                                                                                                                      | **[verified]** |
| F3  | **`load` is convoluted.** It catches the error of `raise_if_failed` to wrap it in another `RuntimeError`, then tests `failure is not None or frame is None`.                                                                                                                                                                                                 | **[reading]**  |
| F4  | **Three checks say one thing.** `number of columns`, `column names and order` and `column types` compare the schema of the frame with the declared one. A missing column fails all three.                                                                                                                                                                    | **[reading]**  |
| F5  | **`RawData` repeats `DatasetInfo`.** `license`, `columns` and `tasks` only return `info.<name>`, each with a docstring, an example and tests.                                                                                                                                                                                                                | **[reading]**  |
| F6  | **COMPAS has four useless default features.** `decile_score_duplicated_0` and `priors_count_duplicated_0` equal `decile_score` and `priors_count` in every row, so an explanation splits the effect between the copies. `type_of_assessment` and `v_type_of_assessment` are constant.                                                                        | **[verified]** |
| F7  | **The overview contradicts `feature_names`.** `show_overview` says that COMPAS has 28 features and 9 leaking ones; `feature_names` gives 19.                                                                                                                                                                                                                 | **[verified]** |
| F8  | **Duplicated rows are silent.** Credit Card Fraud has 1,081 and FICO HELOC 587. In FICO HELOC, 588 rows have -9 in every feature. They are values of the source, but a random split puts copies in the train and test sets.                                                                                                                                  | **[verified]** |
| F9  | **The guide does not show `split_frame`.** "Splitting a dataset" slices by hand, while the package and its example have a function for it.                                                                                                                                                                                                                   | **[reading]**  |

## 4. Target design

```text
fetch_dataset(name) -> BaseDataset.fetch
                         |
          download: sort_columns(read(paths)) -> check_frame -> Parquet
          load:     _read_cache -> check_frame -> RawData(frame, info)
                                                    frame.schema == info.schema
```

No module is added.

### 4.1 One complete declaration (F1, F2)

- `DatasetInfo(license=..., name=..., columns=...)`: the three are required, and `columns` is not
  empty. Every value of `columns` is a `Column`.
- `Column(dtype, ...)`: `dtype` is required and is a type of `polars`.
- `RawData(frame, info)` sorts the columns and rows, and raises if the names or types of the frame
  are not the ones of `info.schema`. It does not complete `info`: `_complete_column` is deleted.
  Number of rows, targets and levels are still left to `check`.
- `validate_info` checks `info` and `files` only.
- The type and membership checks use `coola.validation`.

A `RawData` built by hand declares every column. That is more to write, for a rare case, and there
is no longer an `unknown` column that nobody declared:

```python
info = DatasetInfo(name="toy", license="CC0 1.0", columns={"age": Column(pl.Int64, "numerical")})
raw = RawData(pl.DataFrame({"age": [30]}), info)
```

### 4.2 One check of the columns, a plain `load` (F3, F4)

`check_frame` gives `rows`, `columns`, `targets` and `levels` (plus `readable file` from
`_read_cache`). `columns` compares the schema with `info.schema`, and its detail names the missing
columns, the unexpected ones, the wrong types and a wrong order. `load` raises one `RuntimeError`
when the report does not pass, without raising and catching another one first.

### 4.3 `RawData` is a frame and its declaration (F5)

`RawData` keeps `frame`, `info`, `feature_names`, `target_names`, `check` and `show_summary`.
`license`, `columns` and `tasks` are read on `info`. `feature_names` and `target_names` stay
because they select columns of `frame`:

```python
x = raw.frame.select(raw.feature_names())
y = raw.frame.select(raw.target_names)
```

### 4.4 A role for redundant columns (F6, F7)

`ColumnRole.REDUNDANT` marks a constant column or a copy of another one. Such a column is never a
feature, as for `identifier`, `date` and `text`, so no option is added. The four COMPAS columns get
it: 15 default features instead of 19. The frame keeps every column of the source. The `features`
column of `show_overview` counts `feature_names()`, and `leaking` stays a separate count.

### 4.5 Duplicated rows are reported (F8, F9)

`show_summary` gets one line, `duplicated rows: 1,081` (37 ms on Credit Card Fraud
**[verified]**). Nothing is removed. "Splitting a dataset" uses `split_frame` and says what
duplicates do to a split, with `frame.unique(maintain_order=True)` to drop them.

## 5. Public API after the change

| Today                                                                | Target                                   |
| -------------------------------------------------------------------- | ---------------------------------------- |
| `DatasetInfo(license=...)`                                           | `license`, `name`, `columns` required    |
| `Column()`                                                           | `dtype` required                         |
| `RawData` completes `info`                                           | `RawData` requires a matching `info`     |
| `raw.license`, `raw.columns`, `raw.tasks`                            | `raw.info.license`, `.columns`, `.tasks` |
| checks `number of columns`, `column names and order`, `column types` | one check, `columns`                     |
| no role for a column without information                             | `ColumnRole.REDUNDANT`                   |
| COMPAS: 19 default features                                          | 15                                       |

Unchanged: the functions of `xaidata.datasets`, the methods of `BaseDataset`, `feature_names`,
`target_names`, `replace_missing_values`, the modules of `xaidata.utils` and the Parquet files.

## 6. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).
Each step updates the docstrings, the guide (with its Properties tables) and the tests.

| Step | Branch                           | Change                     | Findings | Breaking | After | PR   |
| ---- | -------------------------------- | -------------------------- | -------- | -------- | ----- | ---- |
| 1    | `refactor/complete-declarations` | §4.1                       | F1, F2   | yes      |       | #116 |
| 2    | `refactor/one-columns-check`     | §4.2                       | F3, F4   | yes      | 1     | #117 |
| 3    | `refactor/remove-info-shortcuts` | §4.3                       | F5       | yes      | 1     |      |
| 4    | `feat/redundant-role`            | §4.4, the COMPAS docstring | F6, F7   | yes      |       |      |
| 5    | `feat/report-duplicated-rows`    | §4.5                       | F8, F9   | no       |       |      |

Step 1 comes first: it is the largest, and steps 2 and 3 are smaller once it is done. Steps 4 and 5
are independent.

## 7. Tests and gates

The conventions of `CLAUDE.md` apply. `main` has 849 unit and integration tests, 100% coverage, and
passes `ruff`, `ty` and `lint-imports` **[verified]**; every step keeps that.

- **Declarations:** one test per refused value (a type instead of a `Column`, a string or `int`
  instead of a `dtype`, empty `columns`); the regression test of F2 fails without the fix.
- **`RawData`:** a missing, an extra and a wrongly typed column are refused, with a `match`; the
  input frame is not modified.
- **Checks:** the whole report against a literal for each kind of difference of the schema.
- **Redundant role:** the literal COMPAS feature names; a download test says that each column with
  the role is still constant or a copy.
- **Duplicates:** zero, one and several copies.
- **Downloads:** `inv test.downloads` by hand in the pull requests of steps 1, 4 and 5, because CI
  runs them weekly only.

## 8. Decisions for the maintainers

**D1. Require a complete declaration in `RawData`?** _Recommended: yes._ It removes a second way to
declare a dataset. Alternative: keep the completion and only validate the values (fixes F2, not F1),
if building a `RawData` by hand is a frequent use.

**D2. A role, or drop the redundant columns in `read`?** _Recommended: the role._ Dropping them
gives up "Raw".

**D3. Add `split_features_targets`?** _Recommended: no,_ unlike the previous version. It is two
lines (§4.3), and after `split_frame` the parts are frames, so a method of `RawData` would not apply
to them.

**D4. Remove `license`, `columns` and `tasks` of `RawData`?** _Recommended: yes._ Alternative: keep
them, at the cost of about 60 lines of docstrings and code and two places to read each fact.

**D5. Keep the code that hides the values of the data in errors** (`describe_dtype`, the replaced
`polars` errors)? _Recommended: yes._ It is a documented property, and COMPAS has names and dates of
birth.

**D6. Remove duplicated rows by default?** _Recommended: no._ Papers report results on all the rows.

**D7. Move `shuffle_rows`, `split_frame` and `read_csv` out of `xaidata.utils`?** _Recommended: no._
Public helpers belong there (`CLAUDE.md`), and a re-export would give two import paths.

## 9. Not covered

- **New datasets.** The package has 4 of the 10 core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md). Bike Sharing, Adult, Wine Quality and Telco
  Customer Churn are candidates, one pull request each, after checking the source, the terms and a
  second source. This is the largest gain in usefulness and needs no change of the design. MIMIC
  needs credentialed access, which a pinned URL cannot provide.
- **Removing old Parquet files.**
- **Temporary directories left by a killed process.**
- **Checks of ranges or distributions,** and a command line.
- The workflows, `.make/` and `dev/` were not reviewed.
