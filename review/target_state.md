# `xaidata`: target state and the changes to reach it

This document defines the properties of `xaidata`, then the design that it should have and the
changes that take `main` (`0eaac59`) there. It replaces the previous version, whose steps are all
merged (#164 to #172). The aim is a small package that is easy to maintain: **the data as its source
gives it, one declaration per dataset, one path that reads and checks it, one file on the disk, one
description per display**. Breaking changes are accepted, and the future state is more important than
the past one.

Items marked **[verified]** were reproduced on `main` with `polars` 2.2.0, `coola` 2.0.1 and `rich`
15.0.0, with the four datasets on the disk and small scripts kept outside the repository. Items
marked **[reading]** come from the code. This document changes nothing in `src`, `tests` or `docs`.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, with what is declared about its columns. These are the properties of the
target state. A property that `main` does not fully keep names its finding (section 3). Each step of
section 7 updates the version for users.

### Safe by default

| Property        | Statement                                                                                                                                                                          | Enforced by                   |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. (F4) | the defaults of each function |

Three exceptions are deliberate: sensitive columns are features, the rows are in the order of the
source and not shuffled, and the codes of missing values stay in the frame.

### The data

| Property              | Statement                                                                                                            | Enforced by                     |
| --------------------- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.           | `read`, the pinned fingerprints |
| Source order          | The rows are in the order of the source, and the columns in the declared order, which is the one of the source. (F1) | `read`, `RawData`               |
| Reproducible shuffle  | With a seed, the same frame and seed give the same order. Without one, the order is random.                          | `shuffle_rows`                  |
| One name, one frame   | A dataset name and version give one frame. A variant is another dataset.                                             | cache name, `BaseDataset`       |
| Pinned                | Every downloaded file is checked against a SHA-256 digest.                                                           | `RemoteFile`, `download_file`   |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.                 | `tests/downloads/`              |

### The declarations

| Property                | Statement                                                                                                                  | Enforced by                 |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| Declared, not guessed   | Types, roles, levels, positive classes and missing codes are written in the code.                                          | `Column`, `DatasetInfo`     |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                                  | `Column`                    |
| Typed columns           | Every column has a type, unless it is an `identifier`, a `date` or a `text`, and every target has a task.                  | `DatasetInfo`               |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it is computed by one implementation.            | `Column`, `DatasetInfo`     |
| Consistent declarations | A contradictory or wrongly typed declaration raises when it is created. It is never silently reinterpreted. (F3)           | `Column`, `DatasetInfo`     |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                                     | dataclasses, `FrozenDict`   |
| Safe features           | The default features have no column that leaks the target, is constant, or is a copy or a function of another column. (F4) | `DatasetInfo.feature_names` |
| Honest about licenses   | `license` states only what the source declares, and every display of it gives the page of the source when it is declared.  | `DatasetInfo`, the displays |
| Described when known    | A column has the description that a cited source gives. It is never guessed, and it agrees with the rest of the text. (F7) | `Column`, the dataset rules |

### Verification and errors

| Property                 | Statement                                                                                                                                | Enforced by                      |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                                                           | one method that reads and checks |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.                                          | the same method                  |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                                                | `check_frame`                    |
| No value shown           | A report, a `repr` and an error of `xaidata` give names, types and counts, never a value of the data.                                    | `describe_dtype`, `download`     |
| Actionable errors        | A wrong argument raises a `TypeError` or a `ValueError` that names it and says what to give, never an `AttributeError` from inside. (F2) | all public functions             |

### The displays

| Property          | Statement                                                                            | Enforced by            |
| ----------------- | ------------------------------------------------------------------------------------ | ---------------------- |
| Two forms         | Every display has a `format_*` (plain text) and a `print_*` (`rich`).                | `xaidata.display`      |
| Same content      | Both forms show the same values and notes. Only the layout and colors differ.        | one `Report`           |
| Complete overview | The overview shows everything that is declared about each column.                    | `make_overview_report` |
| No side effect    | `format_*` returns a `str` and writes and logs nothing. A display downloads nothing. | `xaidata.display`      |

### The disk, the network and the installation

| Property               | Statement                                                                                                    | Enforced by                                 |
| ---------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------- |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.            | `get_data_dir`, `DatasetInfo`, `RemoteFile` |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it.          | `BaseDataset`                               |
| No partial file        | The Parquet file is moved in place once complete and checked.                                                | `BaseDataset`                               |
| One file               | After a download, the directory of a dataset has gained one Parquet file and nothing else. (F5)              | `BaseDataset`                               |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.                        | `download_file`, `BaseDataset`              |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                                | `get_data_dir`                              |
| Light                  | Only `xaidata.display` imports an optional library, and a plain install loads every dataset.                 | lazy imports, package checks                |
| Discoverable           | What is needed to load, describe and split a dataset is in `xaidata.datasets`, `core` and `display`.         | the exports                                 |
| Extensible             | A new dataset is one class with `info`, `files` and `read`. It gets the checks and displays for free.        | `BaseDataset`, the registry                 |
| Documented once        | A fact of the documentation is written in one place, and the tables of datasets give what they declare. (F6) | the guides, an integration test             |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                                     | `import-linter`                             |

Not guaranteed: the correctness of the declarations, the values of a cached file changed by hand, the
availability of a source, the order of a source that changes its file, unique rows, the immutability
of the frame, and splits other than a random holdout. The
[user guide](../docs/docs/uguide/datasets.md#not-guaranteed) gives the details.

## 2. Constraints

1. **Simple and easy to maintain.** No framework and no class hierarchy. A change fixes a property
   of section 1 or removes code.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola` and `polars`, and `rich` as an option.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors, download or displays.
5. **Versions stay at 1 until the first release.** A cached file that no longer passes is built again
   with `force=True`.
6. **`format_*` stays plain text and `rich` stays optional.**
7. **The layering of `import-linter` is kept.**

## 3. What differs today

`main` passes its unit and integration tests (1334 passed, 5 skipped) with 100% coverage, `ruff`,
`ty`, `lint-imports`, `inv test.doctest` and `inv doc.build` **[verified]**. The download tests were
not run. The architecture is sound: the loading path, the one set of checks and the one description
per display are kept.

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Status         |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **The order of the source is thrown away.** `RawData` sorts the columns by name and the rows by all the columns. (a) The data is not "as its source gives it". (b) A slice is biased: the first rows of California Housing have the lowest `AveBedrms`, a trap that the guide has to warn about. (c) The guide says the frame "is the one of `fetch_california_housing`", but neither its columns nor its rows are in that order. (d) `DatasetInfo` also sorts the declared columns, so the four declarations, all written in source order, are shown shuffled by name (`V1, V10, V11, ...`). (e) The order of a time series (Bike Sharing) or of a train and test concatenation (Adult), both next on the list, would be lost. The sort was adopted to compare the two sources of FICO HELOC, which were then selectable ([datasets review](datasets.md), section 7.3). The package now has one source per dataset, and only a test compares two. | **[verified]** |
| F2  | **Some wrong objects still fail from inside.** `shuffle_rows(raw)` and `split_frame(raw, sizes)`, the likely mistake, raise `AttributeError: 'RawData' object has no attribute 'height'`, as do both with a `LazyFrame`. `RawData(frame, {})` and `check_frame(frame.lazy(), info)` raise an `AttributeError` too. An unhashable target name raises the raw error of `set`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | **[verified]** |
| F3  | **Two contradictory declarations are accepted.** `levels=(nan, nan)` passes the rules "at least two" and "not repeated". `levels=(0, True)` and `missing_codes=(True,)` are accepted for `pl.Int64`, while a `bool` positive class is refused because `True == 1`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | **[verified]** |
| F4  | **Default features of COMPAS contain the same information twice.** `age_cat` is a function of `age`, `score_text` of `decile_score`, and `v_score_text` of `v_decile_score`, on all 7214 rows. An additive model splits the effect of one quantity between two shape functions, which makes its explanation arbitrary.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | **[verified]** |
| F5  | **A second file and its code record one timestamp.** `data-v1-*.json` holds `downloaded_at`, only for `download_time` and the status display. It costs `metadata_path`, the JSON parsing with its error cases, an unlink before the move and a second move. The modification time of the Parquet file gives the same information.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | **[reading]**  |
| F6  | **The documentation repeats itself.** `README.md` and `docs/index.md` are two copies of the same text and table, and the dataset table is written a third time in the datasets guide. That guide opens with about 100 lines of property tables before the list of datasets. Every new dataset edits three tables.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | **[reading]**  |
| F7  | **The target of FICO HELOC is described twice, differently.** The column says "paid as agreed over 12 to 36 months", which is what the cited data dictionary says ("12-36 Months"). The class docstring says "90 days past due once in the 24 months", with no source cited for it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | **[verified]** |

## 4. Target design

The shape does not change:

```text
xaidata.datasets   fetch_dataset(name)    get_dataset_info(name)
xaidata.core       BaseDataset -> RawData -> replace_missing_values, shuffle_rows, split_frame
xaidata.display    make_x_report(obj) -> format_x / print_x
```

```text
download:  download_file -> read -> check_frame -> data-v{version}-{key}.parquet
load:      Parquet file  -> check_frame -> RawData
```

### 4.1 Keep the order of the source (F1)

- `RawData` does not sort the rows. It puts the columns in the order of `info.columns`, so a frame
  that is given in another column order is accepted, as today.
- `DatasetInfo` keeps the declared order of `columns`. `feature_names`, `schema` and the displays
  follow it. The targets keep the order of `targets`.
- `download` does the same reordering before it checks and saves the frame.
- `utils.columns` and `utils.rows` are deleted. The reordering is one `select`, after the comparison
  of the schemas, which already names the missing and unexpected columns.
- A dataset declares its columns in the order of its source. The four declarations already do
  (California Housing in the order of scikit-learn) **[verified]**.

Consequences:

- The same data in another row order now gives two `RawData` that are not equal. The test of the
  second sources sorts both frames itself.
- A seeded split gives other rows than today.
- The pinned fingerprints of `tests/downloads/` change.
- A cached file has sorted columns, so `load` refuses it: build it again with `force=True`.
- `DatasetInfo` equality ignores the order of the columns, as `FrozenDict` does. `RawData` equality
  does not, because it compares the schemas. No special code is added for it.

A source can be ordered too (California Housing by district), so the guide keeps the advice to
shuffle before slicing. Loading is also faster: the sort is about 20 ms of the 57 ms of Credit Card
Fraud **[verified]**, which is a side effect and not a reason.

### 4.2 Arguments and declarations (F2, F3)

One `coola.validation.validate_isinstance` at the entry of each function that lacks it:

| Function                      | Checked                     |
| ----------------------------- | --------------------------- |
| `shuffle_rows`, `split_frame` | `frame` is a `pl.DataFrame` |
| `check_frame`                 | `frame` and `info`          |
| `RawData`                     | `info`                      |
| `DatasetInfo`                 | each target name is a `str` |

`split_frame(raw, sizes)` raises a `TypeError` that asks for a `DataFrame`; it does not accept a
`RawData`, which would add a second case to both functions.

`Column` applies the two rules of the codes and of the positive class to the levels too: `NaN` is
neither a level nor a code, and a `bool` is a level, a code or a positive class of a boolean column
only.

### 4.3 No feature twice (F4)

`ColumnRole.REDUNDANT` means "constant, a copy, or a function of another column". `age_cat`,
`score_text` and `v_score_text` take it, which gives 12 default features instead of 15. The frame
keeps them, and `raw.frame.select` gets them by name. The quantity stays, not its binning.
`tests/downloads/test_compas.py` verifies each of the three functions on the source.

### 4.4 One file per dataset (F5)

`download_time` returns the modification time of the Parquet file, in UTC, or `None` if there is no
file. `metadata_path` and the JSON file are removed. A copy that does not preserve times changes the
value: it is information for the status display only. Old JSON files are left, like old Parquet
files.

### 4.5 Documentation (F6, F7)

- The properties move to `uguide/properties.md`. The datasets guide starts with the datasets.
- `docs/index.md` becomes short: what the package is, a first example and links. It keeps no table,
  and `tests/integration/test_documented_datasets.py` checks the two tables that stay.
- The class docstring and the description of `RiskPerformance` say the same thing: what the data
  dictionary says, and what the challenge says only with a link to it.

### 4.6 Kept on purpose

- **One class per dataset**, with an abstract `read`. Three of the four `read` are the same line. A
  default for it would save that line and give a confusing error to a dataset that needs its own.
- **`Report`, `Table`, `Cell` and the five pairs of displays.** One description keeps the two forms
  equal, and the pairs are what a user looks for.
- **`download_file`**, with its retries and redaction: custom datasets can use signed URLs.
- **`RawData.feature_names` and `target_names`**, which repeat `info`, because they select columns of
  `frame`.
- **`replace_missing_values` returns a frame**, not a `RawData`, which would no longer be raw.

## 5. Public API after the change

| Today                                            | Target                                          |
| ------------------------------------------------ | ----------------------------------------------- |
| columns sorted by name, rows sorted              | declared column order, source row order         |
| `xaidata.utils.columns.sort_columns`             | removed (`frame.select(sorted(frame.columns))`) |
| `xaidata.utils.rows.sort_rows`                   | removed (`frame.sort(frame.columns)`)           |
| `BaseDataset.metadata_path`                      | removed                                         |
| `download_time()` read from a JSON file          | the modification time of the Parquet file       |
| 15 default features of COMPAS                    | 12                                              |
| `AttributeError` for some wrong objects          | `TypeError` that says what to give              |
| `NaN` levels and `bool` levels or codes accepted | `ValueError`                                    |

Unchanged: `fetch_dataset`, `download_datasets`, `get_dataset_class`, `get_dataset_info`,
`list_datasets`, `register_dataset`, `BaseDataset.info`, `files` and `read`, `DatasetInfo`,
`Column`, `CheckReport`, `replace_missing_values`, the signatures of `shuffle_rows` and
`split_frame`, and every `format_*` and `print_*`.

## 6. Dependents

| Part                                   | Change                                                                                    |
| -------------------------------------- | ----------------------------------------------------------------------------------------- |
| `display`                              | No code change: the summary and the overview follow the order of the declaration.         |
| `display.stats.make_status_report`     | No change: it calls `download_time`.                                                      |
| `examples/`                            | No change of code. The logged correlations depend on the split, so they change.           |
| `tests/downloads/`                     | New fingerprints; the comparison of the second sources sorts both frames.                 |
| `README.md`, guides                    | The COMPAS feature counts in their examples and tables (step 4).                          |
| guides                                 | `raw_data.md` (order), `storage.md` (one file), `datasets.md` (properties, COMPAS roles). |
| `dev/architecture.md`, `refs/utils.md` | Remove the two modules.                                                                   |

## 7. Changes to reach the target state

One branch and one pull request per step (`CLAUDE.md`). Each step updates the docstrings, the guides,
the properties and the tests.

| Step | Branch                         | Change                     | Findings | Breaking | After | PR  |
| ---- | ------------------------------ | -------------------------- | -------- | -------- | ----- | --- |
| 1    | `refactor/keep-source-order`   | §4.1                       | F1       | yes      |       |     |
| 2    | `bugfix/check-frame-arguments` | §4.2, arguments            | F2       | yes      | 1     |     |
| 3    | `bugfix/check-column-levels`   | §4.2, declarations         | F3       | yes      |       |     |
| 4    | `feat/compas-redundant-bins`   | §4.3                       | F4       | yes      |       |     |
| 5    | `refactor/single-cache-file`   | §4.4                       | F5       | yes      | 1     |     |
| 6    | `docs/split-properties`        | §4.5, properties and index | F6       | no       | 1     |     |
| 7    | `docs/fix-fico-target`         | §4.5, FICO                 | F7       | no       |       |     |

Step 1 comes first: it changes the frames, so it must be done before the first release and before
new datasets. Steps 2 and 5 touch the same files, hence their order.

## 8. Tests and gates

The conventions of `CLAUDE.md` apply. Every step keeps 100% coverage and passes `ruff`, `ty`,
`lint-imports`, `inv test.doctest` and `inv doc.build`. A regression test of each defect fails
without its fix.

- **Order:** a frame built from a source file keeps its row order; `RawData` reorders columns to the
  declaration and not to the names; `DatasetInfo` keeps a declared order that is not sorted; a
  download with a `file://` source gives the rows of the file (integration, no patching).
- **Arguments and declarations:** one test per refused value of §4.2, with a `match`; the registered
  declarations are still accepted.
- **COMPAS:** the 12 feature names as a literal; the three functions on the real file.
- **One file:** after a download the directory contains the Parquet file only; `download_time` is its
  modification time, set with `os.utime` in the test.
- **Downloads:** `inv test.downloads` is run for steps 1 and 4, with the new fingerprints.

## 9. Decisions for the maintainers

**D1. Keep the order of the source?** _Recommended: yes._ It makes "as its source gives it" true,
removes two modules and keeps the order that paper protocols and time series need. Alternative: keep
the sort, which makes equality independent of the order of a source, and then correct the sentence on
scikit-learn and accept that a time series needs an order column.

**D2. Are binned columns redundant?** _Recommended: yes,_ for features that are safe for an
interpretable model. Alternative: keep them as features, which is closer to the source, and say in
the guide that `age` and `age_cat` describe the same quantity. A user can then not leave them out by
role.

**D3. Remove the download time altogether?** _Recommended: no,_ read it from the file system. It
costs a few lines once the JSON file is gone.

**D4. Accept a `RawData` in `split_frame`?** _Recommended: no,_ see §4.2.

## 10. Not covered

- **New datasets.** The package has 4 of the 10 core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md). This is the largest gain in usefulness, one
  pull request each, after step 1: Bike Sharing, Wine Quality, Adult and Telco Customer Churn.
  MIMIC-II and MIMIC-III need credentials, which the package does not support.
- **Variants that papers use.** The COMPAS filter of ProPublica keeps 6172 of the 7214 rows
  **[verified]**. It would be another dataset, when an experiment to reproduce needs it.
- **Preprocessing:** encodings, tensors, other splits.
- **A command line, and removing old cache files.**
- The workflows, `.make/`, `dev/` and `tasks.py` were not reviewed.
