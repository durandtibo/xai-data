# `xaidata`: target state and the changes to reach it

This document describes the design that `xaidata` should have, then the changes to make to reach it.
It replaces the previous version, whose plan (#76 to #82) is merged. The aim is a small package that
is easy to maintain: **one kind of dataset, one place for what is declared, one path that reads and
checks the data, one order of the columns and rows**. Breaking changes are accepted, and the future
state is more important than the past one.

The architecture is sound and is kept. What remains is narrower: a comparison that fails on a plain
install, an error that can show a secret, default features that carry no information, and the
handling of the features and targets now that the columns are sorted by name.

The reference is `main` with the sorting of the columns by name (#91).
Evidence comes from probes run on 2026-12-28 on the real datasets (scripts kept outside the
repository). Items marked **[verified]** were reproduced; **[reading]** comes from the code. This
document changes nothing in `src`, `tests` or `docs`.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one with the values of its source, in a canonical order, with what is declared about its columns.
Every design choice below exists to make one of these properties true **by construction**, not by
the discipline of each dataset.

### 1.1 Safe by default

| Property        | Statement                                                                                                                                                        | Enforced by                   | Today           |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | --------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value or secret in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function | partly (F2-F4) |

It has three deliberate exceptions, where another property wins:

- **Sensitive columns are features** (`sex`, `race`, `age` and `age_cat` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased. A default shuffle would
  need a hidden seed. `shuffle_rows` comes first.
- **Codes of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC look like numbers),
  because the values are the ones of the source. `replace_missing_values` replaces them.

`show_summary` is an explicit request to describe the data: it gives ranges and target counts, so it
is not covered by this property.

### 1.2 The data

| Property              | Statement                                                                                                          | Enforced by                      | Today |
| --------------------- | ------------------------------------------------------------------------------------------------------------------ | -------------------------------- | ----- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.         | `read`, the pinned fingerprints  | yes   |
| Canonical order       | Columns are sorted by name, in the declarations, the file and the frame. Rows are sorted by all the columns.       | `DatasetInfo`, `download`, `RawData` | yes |
| Selected by name      | No operation of the package depends on the position of a column.                                                   | `target_names`, `feature_names`  | partly (F5) |
| Reproducible shuffle  | A random order comes from an explicit seed only: the same data and seed give the same order.                       | `shuffle_rows`                   | yes   |
| One name, one frame   | A dataset name and version give one frame. No option changes it: a variant is another dataset.                     | `info.version`, `BaseDataset`    | yes   |
| Pinned                | Every downloaded file is checked against a SHA-256 digest.                                                         | `RemoteFile`, `download_file`    | yes   |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.               | `tests/downloads/`               | yes   |

### 1.3 The declarations

| Property                | Statement                                                                                                          | Enforced by                        | Today |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------- | ----- |
| Declared, not guessed   | Types, roles, levels, positive classes and missing codes are written in the code. An undeclared column is `unknown`. | `Column`                         | yes   |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it has one implementation.               | `Column`, `DatasetInfo`            | yes   |
| Consistent declarations | A contradictory or wrongly typed declaration raises when it is created.                                            | `Column`, `DatasetInfo`, `RawData` | yes   |
| Useful features         | The default features have no leaking column, no constant column and no copy of another feature.                    | `DatasetInfo.feature_names`        | partly (F3, F4) |
| Honest about licenses   | `license` states only what the source declares, and the user is given the page of the original source.             | `DatasetInfo`, integration tests   | yes   |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                             | dataclasses, `FrozenDict`          | yes   |

### 1.4 Verification and errors

| Property                 | Statement                                                                                        | Enforced by                      | Today       |
| ------------------------ | ------------------------------------------------------------------------------------------------ | -------------------------------- | ----------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                   | `_read_cache`, `check_frame`     | yes         |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.  | `_read_cache`                    | yes         |
| Complete report          | A failure does not hide another one.                                                             | `check_frame`                    | yes         |
| No value or secret shown | Reports, logs, `repr` and errors of `xaidata` give no value of the data and no secret of a URL.  | `describe_dtype`, `download_file` | partly (F2) |
| Actionable errors        | An error names the dataset and what to do.                                                       | `BaseDataset`, the registry      | yes         |

### 1.5 The disk, the network and the installation

| Property               | Statement                                                                                          | Enforced by                 | Today   |
| ---------------------- | -------------------------------------------------------------------------------------------------- | --------------------------- | ------- |
| Plain install is whole | Every public operation works with `coola` and `polars` only, apart from what an extra is named for. | dependencies, CI `min` job | no (F1) |
| Contained              | Nothing is written outside the data directory.                                                     | `DatasetInfo`, `RemoteFile` | yes     |
| Offline after download | A downloaded dataset is loaded and checked without the network.                                    | `BaseDataset`               | yes     |
| No partial file        | The Parquet file is moved in place once complete and checked.                                      | `BaseDataset`               | yes     |
| Light                  | Importing the package imports no optional library.                                                 | lazy imports, package checks | yes    |
| Extensible             | A new dataset is one class with `info`, `files` and `read`.                                        | `BaseDataset`, the registry | yes     |
| Layered                | `datasets` uses `core`, which uses `utils`, never the reverse.                                     | import-linter               | yes     |

### 1.6 Not guaranteed, and documented as such

- **The correctness of the declarations.** Types and roles are a judgement.
- **The values of a file on the disk.** A changed value that keeps the shape, types, targets and
  levels is not seen. `force=True` builds the file again from the pinned source.
- **That every damaged file is reported.** `polars` can abort the process on a corrupted file.
- **That a second source is right,** and **the availability of a source**.
- **Unique rows.** Duplicates of the source are kept (F6).
- **The immutability of the frame.** `RawData` does not copy a change made in place.
- **The order of the source.** It is not kept.
- **Splits, encodings and tensors.** They depend on the model and the experiment.

## 2. Constraints

1. **Simple and easy to maintain.** No new layer, class hierarchy or framework. A step that adds a
   concept must remove more than it adds, or fix a property of §1.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola` and `polars`, plus the `dotenv` extra.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors or download.
5. **Versions stay at 1 until the first release.** A change of the frame does not increment
   `info.version`: build a cached file again with `force=True`.

## 3. What differs today

| #   | Finding | Status |
| --- | ------- | ------ |
| F1  | **Comparing two `RawData` needs `numpy`, which is not a dependency.** `RawData.__eq__` calls `coola.equality.objects_are_equal`, which raises `MissingPackageError: 'numpy' package is required` for frames. `numpy` is not in `uv.lock`, and in an environment synced from it, 20 unit and integration tests of `main` fail; they pass once `numpy` is installed. The CI result for this was not observed. | **[verified]** |
| F2  | **An error shows the secret of a URL.** The log redacts the user information and the query, but the errors of `download_file` for a wrong digest, a truncated or a malformed response quote the URL whole (`?token=SECRET` is in the message of the digest error). | **[verified]** (digest), **[reading]** (others) |
| F3  | **COMPAS has two features twice.** `decile_score_duplicated_0` and `priors_count_duplicated_0` are equal to `decile_score` and `priors_count` in every row, and all four are default features. An explanation splits the effect between the copies. | **[verified]** |
| F4  | **COMPAS has two constant features,** `type_of_assessment` and `v_type_of_assessment`. They carry no information and add a shape function to each additive model. | **[verified]** |
| F5  | **Getting features and targets takes two indirections.** A user writes `raw.frame.select(raw.feature_names())` and `raw.frame[raw.target_names[0]]`. With sorted columns the target can be anywhere, so `frame[:, -1]` habits are wrong. | **[reading]** |
| F6  | **Duplicated rows are silent.** Credit Card Fraud has 1,081 and FICO HELOC 587. They are values of the source, but a random split puts copies of one row in the train and test sets. | **[verified]** |
| F7  | **Two checks say one thing.** A different number of columns always fails `column names and order` too. | **[reading]** |

The findings of the previous version (damaged files, values in errors, leaking features, strict
declarations, `force`) are fixed by #76 to #82 and must not regress.

Reading a cached file and building its `RawData` takes about 70 ms for Credit Card Fraud (29 ms to
read, 40 ms to sort) and a few milliseconds for the others **[verified]**: speed needs no work.

## 4. Target design

```text
fetch_dataset(name) -> BaseDataset.fetch
                         |
          download: sort_columns(read(paths)) -> check_frame -> Parquet
          load:     _read_cache -> check_frame -> RawData (sorted rows)
                                                     |
                               split_features_targets() -> (X, y)
```

The architecture does not change. No module is added.

### 4.1 Equality without `numpy` (F1)

```python
return (
    self.info == other.info
    and self.frame.schema == other.frame.schema
    and self.frame.equals(other.frame)
)
```

`DataFrame.equals` treats nulls and `NaN` as equal to themselves. It also accepts an `Int` against a
`Float` column, so the schema is compared first **[verified]** (`Float64` against `Float32`). The
tests of `src` stop needing `numpy` for frames, and `tests/package/checks.py` compares two `RawData`
in the plain install.

### 4.2 One redaction of URLs (F2)

Every message of `download_file` uses `_redact_url`, as the log does. The errors raised by `urllib`
itself are chained `from None` when their text holds the URL.

### 4.3 A role for redundant columns (F3, F4)

`ColumnRole.REDUNDANT`: a constant column or a copy of another one. It joins `NON_FEATURE_ROLES`, so
it is never a feature, and no option is added. The four COMPAS columns get it, and COMPAS has 15
default features instead of 19. The frame keeps every column of the source, under its name, so no
dataset version changes.

### 4.4 Features and targets in one call (F5)

```python
def split_features_targets(
    self,
    *,
    types: tuple[ColumnType | str, ...] | None = None,
    exclude_roles: tuple[ColumnRole | str, ...] = (),
    include_leakage: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]: ...
```

It takes the options of `feature_names` and returns two frames with the rows of `frame`. A dataset
without target gives a frame without column. There is no conversion to arrays: `polars` does it.

### 4.5 Duplicated rows are reported (F6)

`show_summary` gets one line, `duplicated rows: 1,081`. Nothing is removed. The "Splitting" section
of the guide says what duplicates do to a split, with `frame.unique(maintain_order=True)` as the way
to drop them.

### 4.6 One check of the columns (F7)

`number of columns` and `column names and order` become `columns`. Its detail names the missing and
unexpected columns, or says that they are in another order.

## 5. Public API after the change

| Today                                              | Target                                                 |
| -------------------------------------------------- | ------------------------------------------------------ |
| `RawData.__eq__` raises without `numpy`            | works                                                  |
| errors of `download_file` quote the URL            | redacted                                               |
| no role for a column without information           | `ColumnRole.REDUNDANT`, never a feature                |
| COMPAS: 19 default features                        | 15                                                     |
| none                                               | `RawData.split_features_targets`                       |
| checks `number of columns`, `column names and order` | one check, `columns`                                 |

Unchanged: the functions of `xaidata.datasets`, the methods of `BaseDataset`, `feature_names`,
`replace_missing_values`, `sort_columns`, `sort_rows`, `shuffle_rows`, and the Parquet files.

## 6. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).

| Step | Branch                          | Change                                                       | Findings | Breaking | After |
| ---- | ------------------------------- | ------------------------------------------------------------ | -------- | -------- | ----- |
| 1    | `bugfix/equality-without-numpy` | §4.1, the package check, the test markers                    | F1       | no       |       |
| 2    | `bugfix/redact-url-errors`      | §4.2                                                         | F2       | no       |       |
| 3    | `feat/redundant-role`           | §4.3, the COMPAS docstring, the guide                        | F3, F4   | yes      |       |
| 4    | `feat/split-features-targets`   | §4.4, the example, `README.md`, `get_started.md`, the guide  | F5       | no       | 3     |
| 5    | `refactor/one-columns-check`    | §4.6, the table of checks of the guide                       | F7       | yes      |       |
| 6    | `feat/report-duplicated-rows`   | §4.5                                                         | F6       | no       |       |

Step 1 comes first: until it is merged, the tests fail in an environment without `numpy`.

## 7. Tests and gates

The conventions of `CLAUDE.md` apply.

- **Equality:** equal and unequal frames with nulls, `NaN` and another type; the unit and integration
  tests pass in an environment without `numpy`.
- **Redaction:** one test per error of `download_file`, with a token that must not appear in the
  formatted traceback.
- **Redundant role:** the literal COMPAS feature names; a download test says that each column with
  the role is still constant or a copy.
- **Split:** the whole output against literals, no target, several targets, each option.
- **Duplicates:** zero, one and several copies, and the summary of each dataset.
- **Downloads:** `inv test.downloads` by hand in the pull requests of steps 3 and 6.

## 8. Decisions for the maintainers

**D1. Add `numpy` to the dependencies instead of §4.1?** _Recommended: no._ It is a heavy
dependency for one comparison that `polars` already does.

**D2. A role, or drop the redundant columns in `read`?** _Recommended: the role._ Dropping them
gives up "Raw" and needs a new version.

**D3. Add `split_features_targets`?** _Recommended: yes._ It is the first thing every user of a
tabular model writes. Alternative: a recipe in the guide, and no new method.

**D4. Remove duplicated rows by default?** _Recommended: no._ The values are the ones of the source,
and papers report results on all the rows.

**D5. Train and test splits?** _Recommended: still none._ Papers use different protocols, and other
libraries support them.

## 9. Not covered

- **New datasets.** The package has 4 of the 10 core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md) (§4.1). Bike Sharing, Adult, Wine Quality and
  Telco Customer Churn are the next candidates, one pull request each, after checking the source,
  the terms and a second source. They need no change of the design, and they are the largest gain
  in usefulness. MIMIC needs credentialed access, which a pinned URL cannot provide.
- **Removing old Parquet files** when a version changes.
- **Temporary directories left by a killed process.**
- **Checks of ranges or distributions,** and a command line.
- The workflows, `.make/` and `dev/` were not reviewed.
