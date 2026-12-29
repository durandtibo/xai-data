# `xaidata`: target state and the changes to reach it

This document defines the properties of `xaidata`, then the design that it should have and the
changes that take `main` (`4c769af`) there. It replaces the previous version, whose nine steps are
merged (#193 to #196 and #198 to #202). The aim is a small package that is easy to maintain: **the
data of the source, a declaration that is enough to build a model, and one implementation of each
rule**. Breaking changes are accepted, and the future state is more important than the past one.

Items marked **[verified]** were reproduced on `main` with the 12 datasets on the disk, or with a
throw-away copy of the repository. Items marked **[reading]** come from the code. This document
changes nothing in `src`, `tests` or `docs`.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, with what is declared about its columns. These are the properties of the
target state. A property that `main` does not fully keep, or that changes, names its finding
(section 3).

### Safe by default

| Property        | Statement                                                                                                                                                                                                     | Enforced by                   |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly, with a `bool` that is a `bool`. | the defaults of each function |

Three exceptions are deliberate: sensitive columns are features, the rows are not shuffled, and the
codes of missing values stay in the frame.

### The data

| Property              | Statement                                                                                                                              | Enforced by                      |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.                             | `read`, the download tests       |
| Source order          | The rows are in the order of the source, and the columns in the declared order, which follows the source. Added columns are last. (F1) | `read`, `DatasetInfo`, `RawData` |
| Reproducible shuffle  | The same data and seed give the same order. Without a seed, the order is random. Two seeds are never silently the same seed. (F4)      | `shuffle_rows`                   |
| One name, one frame   | A dataset name and version give one frame. No option of a dataset changes it: a variant is another dataset.                            | cache name, `BaseDataset`        |
| Pinned                | Every downloaded file is checked against a SHA-256 digest.                                                                             | `RemoteFile`, `download_file`    |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same rows.                                   | `tests/downloads/`               |

### The declarations

| Property                | Statement                                                                                                           | Enforced by                      |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| Declared, not guessed   | Types, roles, levels, positive classes and missing codes are written in the code.                                   | `Column`, `DatasetInfo`          |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                           | `Column`                         |
| Typed columns           | Every column has a type, unless it is an `identifier`, a `date` or a `text`, and every target has a task.           | `DatasetInfo`                    |
| Closed vocabularies     | Every `categorical` or `ordinal` column that is not `redundant` has its levels, so an encoding needs no data.       | `DatasetInfo`                    |
| Ordered levels          | The levels of an `ordinal` column are written from the lowest to the highest. (F5)                                  | `Column`, documented             |
| Stated positive class   | Every binary target has a positive class, so the sign of an explanation is known.                                   | `DatasetInfo`                    |
| Consistent declarations | A contradictory or wrongly typed declaration raises when it is created. It is never silently reinterpreted.         | `Column`, `DatasetInfo`          |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                              | dataclasses, `FrozenDict`        |
| Safe features           | No default feature leaks the target, is constant, or is a copy or a function of one other default feature.          | `feature_names`, a download test |
| Honest about licenses   | `license` states only what the source declares, and every display of it gives the page of the source when declared. | `DatasetInfo`, the displays      |
| Described when known    | A description follows a cited source. Where the match with a column is a judgement, the dataset says so.            | `Column`, the dataset rules      |

### Verification and errors

| Property                 | Statement                                                                                                                     | Enforced by                      |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                                                | one method that reads and checks |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.                               | the same method                  |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                                     | `check_frame`                    |
| No value shown           | A report, a `repr` and an error of `xaidata` give names, types and counts, never a value of the data.                         | `describe_dtype`, `download`     |
| Actionable errors        | A wrong argument raises a `TypeError` or a `ValueError` that names it and says what to give, never an error from inside. (F3) | all public functions             |

### The displays

| Property          | Statement                                                                                         | Enforced by            |
| ----------------- | ------------------------------------------------------------------------------------------------- | ---------------------- |
| Two forms         | Every display has a `format_*` (plain text) and a `print_*` (`rich`).                             | `xaidata.display`      |
| Same content      | Both forms show the same values and notes. Only the layout and colors differ.                     | one `Report`           |
| One way to select | A display of several datasets takes their names. A display of one takes the object that it shows. | `xaidata.display`      |
| Honest statistics | A statistic of a column never counts a code of a missing value as a value. (F2)                   | `make_summary_report`  |
| Complete overview | The overview shows everything that is declared about each column.                                 | `make_overview_report` |
| Readable          | A long text does not widen a table of plain text.                                                 | `Table.below`          |
| No side effect    | `format_*` returns a `str` and writes and logs nothing. A display downloads nothing.              | `xaidata.display`      |

### The disk, the network, the installation and the maintenance

| Property               | Statement                                                                                                         | Enforced by                                 |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.                 | `get_data_dir`, `DatasetInfo`, `RemoteFile` |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it.               | `BaseDataset`                               |
| No partial file        | The Parquet file is moved in place once complete and checked.                                                     | `BaseDataset`                               |
| One file               | After a download, the directory of a dataset has gained one Parquet file and nothing else.                        | `BaseDataset`                               |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.                             | `download_file`, `BaseDataset`              |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                                     | `get_data_dir`                              |
| Light                  | Only `xaidata.display` imports an optional library, and a plain install loads every dataset.                      | lazy imports, package checks                |
| Discoverable           | What is needed to load, describe, check and split a dataset is exported by `datasets`, `core` and `display`. (F6) | the exports                                 |
| Cheap datasets         | A new dataset is one class with `info`, `files` and `read`. It gets the checks and displays for free.             | `BaseDataset`, the registry                 |
| Shared reading         | A delimited file is read by one function. A `read` has only what is particular to its source.                     | `xaidata.utils.csv.read_csv`                |
| Written once           | A number of a dataset in the documentation is in one tested table. The prose repeats none. (F7)                   | the guides, an integration test             |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                                          | `import-linter`                             |

Not guaranteed: the correctness of the declarations, the values of a cached file changed by hand, the
availability of a source, unique rows, rows fit for a model without a shuffle, the immutability of the
frame, functions of several columns (`workingday` of Bike Sharing), and splits other than a random
holdout.

## 2. Constraints

1. **Simple and easy to maintain.** No framework and no new layer. A change fixes a property of
   section 1 or removes code.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola` and `polars`, and `rich` as an option.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors, download or displays.
5. **Versions stay at 1 until the first release,** even though step 1 changes every frame.
6. **`format_*` stays plain text and `rich` stays optional.**
7. **The layering of `import-linter` is kept.**

## 3. What differs today

On `main`, the unit and integration tests pass (1685 passed, 5 skipped) with 100% coverage, and so do
`ruff`, `ty`, `lint-imports`, the doctests and the documentation build **[verified]**. The download
tests were not run. The architecture is sound: one class per dataset, one path that reads and checks,
one `Report` per display. It stays.

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Status         |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **The canonical order costs more than it gives.** `RawData` sorts the columns by name and the rows by all the columns. So the rows are ordered by an arbitrary column (`AveBedrms` for California Housing), which the guide must warn about; a time series loses its order, which needs a rule for custom datasets; headerless datasets keep a `COLUMNS` constant next to their declaration; and sorting is about 125 of the 212 ms of the load of Covertype. The files are pinned, so the order of the source is already reproducible. | **[verified]** |
| F2  | **The statistics of a summary count the codes of missing values.** `format_summary` gives `min = -9` for `MSinceMostRecentDelq` of FICO HELOC and `min = -1` for `pdays` of Bank Marketing, while the mean and standard deviation of the same row leave the codes out. `distinct` counts them too.                                                                                                                                                                                                                                      | **[verified]** |
| F3  | **A name that is not a `str` can fail from inside.** `format_catalog([["a"]])` raises `TypeError: cannot use 'list' as a dict key`, which names no argument.                                                                                                                                                                                                                                                                                                                                                                            | **[verified]** |
| F4  | **A seed and its opposite give the same shuffle.** `random.Random(-1)` is `random.Random(1)`. It is documented, but a sweep over `-5..5` has 6 different splits, not 11.                                                                                                                                                                                                                                                                                                                                                                | **[verified]** |
| F5  | **The order of ordinal levels is not specified.** `ColumnType` says that the levels have an order, and `Column.levels` does not say that the tuple is that order. A custom dataset can declare them in any order.                                                                                                                                                                                                                                                                                                                       | **[reading]**  |
| F6  | **`check_frame` is not exported by `xaidata.core`,** although `CheckReport`, which it returns, is.                                                                                                                                                                                                                                                                                                                                                                                                                                      | **[reading]**  |
| F7  | **The facts of a dataset are written several times.** The number of rows of Adult is in `num_rows`, in the class docstring, in its section of the guide and in the table. Only the table is tested. The `raw.frame.shape` examples of the guide are skipped doctests, and the module docstrings repeat the class docstrings.                                                                                                                                                                                                            | **[reading]**  |

## 4. Target design

The shape does not change:

```text
xaidata.datasets   fetch_dataset(name)    get_dataset_info(name)
xaidata.core       BaseDataset -> RawData -> replace_missing_values, shuffle_rows, split_frame
xaidata.display    make_x_report(obj) -> format_x / print_x
xaidata.utils      read_csv, download_file, read_zip_member, ...
```

```text
download:  download_file -> read -> order_columns -> check_frame -> data-v{version}-{key}.parquet
load:      Parquet file  -> check_frame -> RawData
```

### 4.1 Keep the order of the source (F1)

One rule replaces the two sorts: **a frame has its columns in the order of `info.columns`, and `xaidata`
never moves a row.**

- `DatasetInfo` copies `columns` in the given order, not sorted by name. So `info.schema`,
  `feature_names`, the overview and the summary all follow it.
- A declaration writes the columns in the order of the file, then the added ones (`color` of Wine
  Quality). California Housing, which derives its columns, keeps the order of scikit-learn.
- `xaidata.utils.columns.sort_columns` becomes `order_columns(frame, names)`: the columns of `names`
  that the frame has, in that order, then the others, so that a check can still report them.
  `BaseDataset.download` and `RawData` use it.
- `RawData` orders the columns and keeps the rows. It holds the new frame that the selection returns,
  so adding a column to the frame of the caller does not change the object.
- `xaidata.utils.rows` is removed.

What becomes simpler:

```python
# Abalone, Covertype, Communities and Crime: the declaration is the schema of the headerless file.
content = read_zip_member(paths[FILENAME], MEMBER)
return read_csv(content, self.info.schema, has_header=False)
```

The guide loses the canonical order and its warning about sorted rows, and `custom_datasets.md` loses
the rule "a source whose order has a meaning needs a column". A shuffle is still needed before a
split by slicing, because a source can be ordered too: `split_frame` does it.

Consequences:

- `RawData` equality becomes sensitive to the order of the rows. The second-source test sorts both
  frames before it compares them.
- A seeded split gives other rows than before.
- The cached files of `main` have their columns sorted by name, so they fail the `columns` check.
  The versions stay at 1, so they are built again with `force=True`. The release notes say so.

In a copy of the repository with this order and without the other changes, 30 of 1690 unit and
integration tests fail, in the tests of `RawData`, `DatasetInfo`, the displays and the datasets
whose expected frames are sorted **[verified]**.

### 4.2 Statistics without the codes (F2)

`make_summary_report` filters the codes of missing values once, and computes `distinct`, `min`,
`max`, `mean` and `std` on what is left:

```python
codes = find_missing_codes(series, column.missing_codes)
values = series.filter(~codes).drop_nulls()
```

`nulls` and `missing` do not change. `replace_missing_values` stays the way to get a frame without
codes.

### 4.3 Arguments and declarations (F3 to F5)

| Change                                                                          | Where           |
| ------------------------------------------------------------------------------- | --------------- |
| `validate_isinstance(name, str, name="name")` for each name, before any hashing | `resolve_names` |
| `validate_ge(seed, 0, name="seed")`                                             | `shuffle_rows`  |
| "The levels of an `ordinal` column are written from the lowest to the highest"  | `Column.levels` |

The order of levels cannot be checked, so it stays a documented rule. A test of the ordinal columns
of the registered datasets asserts their levels as literals.

### 4.4 Exports (F6)

`check_frame` joins `xaidata.core.__all__`.

### 4.5 Documentation (F7)

- The section of a dataset in the guide says what it is, links its source, states the declared
  license and gives its warnings and particularities (roles, codes, added columns). It gives no
  count of rows or features and no `shape` example: the table above has them, and is tested.
- The docstring of a dataset module is one sentence, the license paragraph and the references. The
  facts are in the class docstring.
- `properties.md` takes the tables of section 1. `raw_data.md`, `architecture.md` and
  `custom_datasets.md` take the rule of section 4.1.

The license paragraph stays in every module and class, as `CLAUDE.md` requires.

### 4.6 Kept on purpose

- **One class per dataset**, with an abstract `read` and a module of constants. A declaration in a
  data file would need a loader, a schema and its errors, and would lose the type check.
- **The explicit registry and exports.** A new dataset is named in two lists. Discovery by import
  would save two lines and hide what exists.
- **The long declarations** of Communities and Crime, Covertype and SUPPORT2: they are data, and they
  read best next to the code that uses them.
- **`download_file`**, with its retries and redaction: custom datasets can use signed URLs.
- **`RawData.feature_names` and `target_names`**, which select columns of `frame`.
- **`Report`, `Table`, `Cell`** and the five pairs of displays.

## 5. Public API after the change

| Today                                           | Target                                      |
| ----------------------------------------------- | ------------------------------------------- |
| columns sorted by name, rows sorted by all      | declared columns, rows of the source        |
| `utils.columns.sort_columns(frame)`             | `utils.columns.order_columns(frame, names)` |
| `utils.rows.sort_rows`                          | removed                                     |
| summary `min`, `max`, `distinct` with the codes | without them                                |
| `shuffle_rows(frame, seed=-1)`                  | `ValueError`                                |
| `resolve_names([["a"]])` fails on the hash      | `TypeError` that names `name`               |
| `from xaidata.core.check import check_frame`    | also `from xaidata.core import check_frame` |

Unchanged: `fetch_dataset`, `download_datasets`, `get_dataset_class`, `get_dataset_info`,
`list_datasets`, `register_dataset`, `BaseDataset`, `RemoteFile`, `DatasetInfo`, `Column`,
`CheckReport`, `replace_missing_values`, `split_frame`, the signatures of the displays and the values
of every dataset.

## 6. Evidence

| Probe                                                          | Result                                                        |
| -------------------------------------------------------------- | ------------------------------------------------------------- |
| Load of each of the 12 datasets                                | 3 to 212 ms; Covertype 212, of which the sort of its rows 125 |
| Same, without the sort                                         | about 90 ms for Covertype (estimate from the two times)       |
| Parquet file of Bike Sharing before and after `load`           | `instant` is in order in the file, not in the `RawData`       |
| `NaN` or infinite values in the float columns of the 12 frames | none                                                          |
| `shuffle_rows` with the seeds 1 and -1                         | the same frame                                                |
| Widest line of the overview, plain text                        | 440 characters (Adult), the list of levels below the table    |

The long line of the last probe is a list of levels, which the property "Readable" allows.

## 7. Changes to reach the target state

One branch and one pull request per step (`CLAUDE.md`). Each step updates the docstrings, the guides,
`uguide/properties.md` and the tests.

| Step | Branch                          | Change          | Findings | Breaking | PR  |
| ---- | ------------------------------- | --------------- | -------- | -------- | --- |
| 1    | `refactor/keep-source-order`    | §4.1            | F1       | yes      |     |
| 2    | `bugfix/summary-without-codes`  | §4.2            | F2       | yes      |     |
| 3    | `bugfix/check-names-and-seeds`  | §4.3, arguments | F3, F4   | yes      |     |
| 4    | `docs/specify-ordinal-levels`   | §4.3, levels    | F5       | no       |     |
| 5    | `feat/export-check-frame`       | §4.4            | F6       | no       |     |
| 6    | `docs/write-dataset-facts-once` | §4.5            | F7       | no       |     |

Step 1 comes first because it is the largest and changes the expected frames of the tests. Step 6
comes last, after the text about the order is rewritten. Changing the behaviour is the same size of
work in any other order.

Step 1 changes, by place:

| Place                               | Change                                                                                                    |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `utils/columns.py`, `rows.py`       | `order_columns`; `rows.py` and its tests removed; `refs/utils.md`                                         |
| `core/info.py`, `raw.py`, `base.py` | no sort; docstrings                                                                                       |
| `datasets/`                         | declarations in the order of the files; no `COLUMNS` for a headerless file whose columns are all declared |
| `tests/`                            | expected frames; second-source test sorts before it compares                                              |
| `docs/`                             | `raw_data.md`, `properties.md`, `architecture.md`, `custom_datasets.md`, `datasets.md`                    |

## 8. Tests and gates

The conventions of `CLAUDE.md` apply. Every step keeps 100% coverage and passes `ruff`, `ty`,
`lint-imports`, `inv test.doctest` and `inv doc.build`. A regression test of each defect fails
without its fix.

- **Order:** unit tests of `order_columns` (other order, missing name, extra column, no column, input
  unchanged); `RawData` keeps the rows of an unsorted frame; an integration test that a `read` of a
  local file gives its rows in order after `fetch`.
- **Declared order:** a unit test of each headerless `read` with a different value in every column,
  so a declaration in the wrong order fails. A wrong order of two columns of the same type would
  pass the checks, so this test and the download tests are the guard.
- **Downloads:** `inv test.downloads` for step 1, with the sums and counts of each dataset unchanged.
- **Summary:** the whole row of a column with a code, as a literal; a column with only codes.
- **Arguments:** one test for a name that is not a `str`, one for a negative seed and one for 0.

## 9. Decisions for the maintainers

**D1. Keep the source order or the canonical order?** _Recommended: the source order._ It reverses a
property of the previous version. The canonical order makes equality independent of how a source
orders its file, which only the second-source test uses, and it can sort by itself. Alternative: keep
both sorts and drop F1.

**D2. Refuse negative seeds?** _Recommended: yes._ Alternative: map the integers to distinct states,
which changes every seeded split a second time for a rare need.

**D3. Count the codes in `distinct`?** _Recommended: no,_ so that all the statistics of a row are
about the same values.

**D4. Keep a section per dataset in the guide?** _Recommended: yes, without numbers._ Alternative:
remove the sections and rely on the API reference and `format_overview`, which needs a change of
`CLAUDE.md`.

**D5. Declare which columns have missing values?** _Recommended: no._ `replace_missing_values` and the
nulls of the frame tell it, and a declared flag is one more thing to keep true.

**D6. Stratified or fractional splits?** _Recommended: no._ The protocol of a paper belongs to the
experiment.

## 10. Not covered

- **New datasets.** See [the catalog](../knowledge/nam_dataset_catalog.md). Sources that need
  credentials, such as MIMIC, are not supported.
- **Variants that papers use,** such as the white wines alone or the COMPAS filter of ProPublica:
  another dataset, when an experiment needs it.
- **Judgements on single columns,** such as whether `fnlwgt` of Adult or the COMPAS scores should be
  features, and the license of a source.
- **Preprocessing:** encodings, tensors, other splits.
- **A command line, and removing old cache files.**
- The workflows, `.make/`, `dev/`, `tasks.py` and the other documents of `review/` were not reviewed.

## Appendix: size of the package

| Subpackage | Lines | of which docstrings | Effect of the target                                    |
| ---------- | ----: | ------------------: | ------------------------------------------------------- |
| `core`     |  2193 |                1327 | a little smaller: no sort, shorter text about the order |
| `datasets` |  3040 |                1288 | smaller: shorter module docstrings, fewer `COLUMNS`     |
| `display`  |  1367 |                 825 | unchanged                                               |
| `utils`    |   792 |                 418 | one module less (`rows.py`, 41 lines)                   |

The package has 7424 lines and the tests 10661. The target is mainly about behaviour, not size.
