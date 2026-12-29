# `xaidata`: target state and the changes to reach it

This document describes the design that `xaidata` should have, then the changes to make to the
current implementation (`main`, `cee79fb`) to get there. It replaces the previous version, whose plan
(#66 to #72) is merged. The aim is a small package that is easy to maintain: **one kind of dataset,
one place for what is declared, one path that reads and checks the data**. Breaking changes are
accepted, and the future state is more important than the past one.

The overall design is sound and is kept. What remains is to make its properties hold in the cases
where they do not today: a damaged file, an error that shows values, a declaration that is silently
misread, and a default that gives leaking features to a model.

Evidence comes from probes run on 2026-12-28 on `main` (scripts kept outside the repository). Items
marked **[verified]** were reproduced; **[reading]** comes from the code. This document changes
nothing in `src`, `tests` or `docs`. On `cee79fb`, the 654 unit and integration tests pass with 100%
coverage, the 30 download tests pass, and `ruff`, `ty` and `lint-imports` report nothing.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, in a canonical row order, with what is declared about its columns. Every
design choice below exists to make one of these properties true **by construction**, not by the
discipline of each dataset.

### 1.1 Safe by default

This property is the one that the others serve when a user passes no option.

| Property        | Statement                                                                                                                                                  | Enforced by                 | Today           |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | --------------- |
| Safe by default | A call without options uses only verified data, gives no leaking feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function | partly (F3, F4, F7) |

It has three deliberate exceptions, where another property wins. Each one is stated in the guide and
in the docstrings of the datasets that it affects:

- **Sensitive columns are features** (`sex`, `race`, `age` and `age_cat` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased (the first 1000 rows of
  California Housing have the lowest `AveBedrms`). A default shuffle would need a hidden seed. `shuffle_rows` comes first.
- **Codes of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC look like numbers),
  because the values are the ones of the source. `replace_missing_values` replaces them.

`show_summary` is an explicit request to describe the data: it gives ranges and target counts, so it
is not covered by this property.

### 1.2 The data

| Property              | Statement                                                                                                        | Enforced by                     | Today       |
| --------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------- | ----------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.       | `read`, the pinned fingerprints | yes         |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns, so any order gives equal objects. | `RawData`                       | yes         |
| Reproducible shuffle  | A random order comes from an explicit seed only: the same data and seed give the same order.                     | `shuffle_rows`                  | yes         |
| One name, one frame   | A dataset name and version give one frame. No option of a dataset changes it: a variant is another dataset.      | cache name, `BaseDataset`       | partly (F8) |
| Pinned                | Every downloaded file, of the package, of a user's dataset or of a test, is checked against a SHA-256 digest.    | `RemoteFile`, `download_file`   | yes         |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.             | `tests/downloads/`              | yes         |

### 1.3 The declarations

| Property                | Statement                                                                                                              | Enforced by                        | Today       |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ----------- |
| Declared, not guessed   | Types, roles, levels, positive classes and missing codes are written in the code. An undeclared column is `unknown`.   | `Column`                           | yes         |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it is computed by one implementation.        | `Column`, `DatasetInfo`            | yes         |
| Consistent declarations | A declaration that is contradictory or of the wrong type raises when it is created. It is never silently reinterpreted. | `Column`, `DatasetInfo`, `RawData` | partly (F6) |
| Safe features           | The features that a user gets by default do not contain a column declared as leaking the target.                        | `DatasetInfo.feature_names`        | no (F7)     |
| Honest about licenses   | `license` states only what the source declares, and the user is given the page of the original source.                  | `DatasetInfo`, integration tests   | yes         |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                                  | dataclasses, `FrozenDict`          | partly (F10) |

### 1.4 Verification and errors

| Property                | Statement                                                                                                      | Enforced by                     | Today       |
| ----------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------- | ----------- |
| One set of checks       | What `load` refuses is exactly what `check` reports as failed.                                                 | one method that reads and checks | partly (F2) |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.               | the same method                 | no (F1, F2) |
| Complete report         | A failure does not hide another one: every check runs, and a check that cannot run fails.                      | `check_frame`                   | yes         |
| No value shown          | A report, a `repr` and an error raised by `xaidata` give names, types and counts, never a value of the data.   | `describe_dtype`, `download`    | no (F3, F4) |
| Actionable errors       | An error names the dataset and what to do, and what it says to do is possible from the function that was called. | `BaseDataset`, the registry     | partly (F5, F11) |

### 1.5 The disk, the network and the installation

| Property                 | Statement                                                                                        | Enforced by                 | Today |
| ------------------------ | ------------------------------------------------------------------------------------------------ | --------------------------- | ----- |
| Contained                | Nothing is written outside the data directory, whatever the name of a dataset or of a file.      | `DatasetInfo`, `RemoteFile` | yes   |
| Offline after download   | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it. | `BaseDataset`            | yes   |
| No partial file          | The Parquet file is moved in place once complete and checked.                                    | `BaseDataset`               | yes   |
| Parquet only             | After a download, its directory holds no file of the source.                                     | `BaseDataset`               | yes   |
| Visible downloads        | An interactive session shows the progress on the standard error, and `progress=False` turns it off. | `download_file`          | yes   |
| Configurable directory   | The data directory is the argument, else `XAI_DATA_DIR`, else the `.env` file, else the default. | `get_data_dir`              | yes   |
| Light                    | Importing the package imports no optional library, and a plain install loads every dataset.      | lazy imports, package checks | yes  |
| Extensible               | A new dataset is one class with `info`, `files` and `read`. It gets the checks for free.         | `BaseDataset`, the registry | yes   |
| Layered                  | `datasets` uses `core`, which uses `utils`, never the reverse.                                   | import-linter               | yes   |

### 1.6 Not guaranteed, and documented as such

- **The correctness of the declarations.** Types and roles, including `leakage`, are a judgement.
- **The values of a file on the disk.** A changed value that keeps the shape, types, targets and
  levels is not seen. `force=True` builds the file again from the pinned source.
- **That every damaged file is reported.** The Parquet reader of `polars` can abort the process on a
  corrupted file, and Python cannot catch it (**[verified]**, decision D4).
- **That a second source is right.** Two sources can be copies of one wrong file.
- **The availability of a source.**
- **The messages of the code of a dataset.** `read` of a user's dataset raises what it raises, apart
  from the errors of `polars`, which `download` replaces.
- **That a default is fair or fit for a model.** See the exceptions of §1.1.
- **The immutability of the frame.** `RawData` does not copy it.
- **The order of the source.** It is not kept.
- **Splits, encodings and tensors.** They depend on the model and the experiment.

## 2. Constraints

1. **Simple and easy to maintain.** No new layer, class hierarchy, check framework or plugin. A step
   that adds a concept must remove more than it adds, or fix a property of §1.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola`, `polars` and `rich`, plus the `dotenv` extra.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors or download.

## 3. What differs today

| #   | Finding                                                                                                                                                                                                                                                                                                                   | Status        |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| F1  | **A damaged file can crash `load` and `check`.** Some corrupted Parquet files make `polars` raise a `PanicException`, which is not a subclass of `Exception` nor of `PolarsError` (2 of 400 random damages of a small file). Neither method catches it, although `check` promises to raise nothing for bad data.          | **[verified]** |
| F2  | **`load` and `check` read the file in two ways.** `check` catches `OSError` and `PolarsError`; `load` catches `PolarsError` only, so a file without permission raises a `PermissionError` from `load` and a failed report from `check`. The "is it downloaded" test is also written twice.                                 | **[verified]** |
| F3  | **A failed `download` can show values.** The errors of `read` are the ones of `polars`, which quote the values: `conversion from str to i64 failed ... ["secret-value"]`. For COMPAS these can be dates of birth.                                                                                                          | **[verified]** |
| F4  | **`RawData` errors show the categories of an enum**, which can be values of the data: `has the type Enum(categories=['secret']), but String is declared`. `check` counts them instead, for this reason.                                                                                                                    | **[verified]** |
| F5  | **`fetch` cannot do what its error says.** A stale or damaged file raises "call `download(force=True)`", but `fetch` and `fetch_dataset`, the main entry point, have no `force`: the user has to find the class.                                                                                                           | **[reading]**  |
| F6  | **A string is read as a collection.** `Column(missing_codes="-9")` silently declares the codes `'-'` and `'9'`. `feature_names(types="numerical")` raises `'n' is not a valid ColumnType`.                                                                                                                                 | **[verified]** |
| F7  | **Leaking columns are features by default.** `feature_names()` of COMPAS returns 28 columns, 9 of which are declared `leakage` (`is_recid`, `r_charge_degree`, ...). A model trained on the default features is meaningless, and its explanation too.                                                                        | **[verified]** |
| F8  | **The class docstring invites a cache collision.** It says that "the options specific to a dataset are arguments of its constructor", but the name of the Parquet file does not depend on them. No dataset of the package has an option.                                                                                   | **[reading]**  |
| F9  | **`download_file` compares digests with their case.** An upper-case digest of the right file is refused. `RemoteFile` lowers it, a direct caller does not.                                                                                                                                                                 | **[verified]** |
| F10 | **`DatasetInfo` is frozen but not hashable:** `unhashable type: 'FrozenDict'`.                                                                                                                                                                                                                                             | **[verified]** |
| F11 | **`register_dataset` accepts a class that cannot be built** (one without `read`): the error comes at the first use. A class that is not a dataset raises an `AttributeError`.                                                                                                                                               | **[verified]** |
| F12 | **No loading example at the entrance.** Neither `README.md` nor `get_started.md` shows how to load a dataset.                                                                                                                                                                                                              | **[reading]**  |

What is already right and must not regress: raw values; one Parquet file per dataset; SHA-256 checks,
retries and atomic writes of `download_file`; the six checks and their report; the canonical order
and `shuffle_rows`; the frozen declarations; the registry; the comparison with second sources; lazy
imports.

`core/display.py`, `core/missing.py`, `core/data_dir.py`, `utils/csv.py`, `utils/rows.py`, the four
declarations of datasets and the layout need no design change. The workflows other than
`ci-downloads.yaml`, `.make/` and `dev/` were not reviewed.

## 4. Target design

```text
fetch_dataset(name, force=...) -> get_dataset_class(name)(data_dir).fetch(force=...)
                                       |
                    download(force) ---+--- load()                      check()
                          |                   |                            |
                    read(paths)               +------ _read_cache() ------+
                          |                              |
                    check_frame(frame, info)     readable file + check_frame
                          |                              |
                    Parquet file                 (CheckReport, frame or None)
                                              load: raise or RawData    check: report
```

The architecture does not change. `BaseDataset` gets one private method that is the only way to read
the Parquet file.

### 4.1 One path to read the data (F1, F2)

In `core/base.py`:

```python
def _read_cache(self) -> tuple[CheckReport, pl.DataFrame | None]:
    if not self.is_downloaded():
        msg = f"The dataset {self.info.name!r} is not in {self.path}: call download first"
        raise RuntimeError(msg)
    try:
        frame = pl.read_parquet(self.cache_path)
    except (OSError, pl.exceptions.PolarsError, pl.exceptions.PanicException) as error:
        ...  # a report with the failed result "readable file", and no frame
    ...  # "readable file" passed, followed by the results of check_frame


def check(self) -> CheckReport:
    return self._read_cache()[0]


def load(self) -> RawData:
    report, frame = self._read_cache()
    if frame is None or not report.passed:
        ...  # RuntimeError with the path, the failed results and "use force=True"
    return RawData(frame, self.info)
```

The error of `load` is the same for an unreadable and a stale file. `pl.exceptions.PanicException`
is the class that is raised (**[verified]**). The reader still prints its own panic message on the
standard error.

### 4.2 Errors without values (F3, F4)

- `download` replaces a `polars.exceptions.PolarsError` of `read` by a `RuntimeError` that names the
  dataset and the class of the error, raised `from None`. A dataset author who needs the values calls
  `read` on the files (decision D3).
- `utils/dtype.py` gets `describe_dtype(dtype) -> str`, which writes an enum as
  `Enum of 2 categories`. `check_frame` and the errors of `RawData` use it.
- The error of `Column` for the levels of a `pl.Enum` gives the refused levels, not the categories.

### 4.3 Strict declarations (F6, F9, F10, F11)

- `levels`, `missing_codes`, `roles`, `types` and `exclude_roles` must be tuples, checked with
  `coola.validation.validate_isinstance`, as `DatasetInfo.targets` is today. One rule for every
  collection of a declaration.
- `download_file` lowers `sha256` before it compares it.
- `FrozenDict` has a `__hash__`, so `DatasetInfo` is hashable.
- `register_dataset` raises a `TypeError` for an object that is not a subclass of `BaseDataset` or
  that is abstract.

### 4.4 `force` (F5)

```python
fetch_dataset(name, *, data_dir=None, download=True, force=False, progress=True)
BaseDataset.fetch(*, download=True, force=False, progress=True)
```

`force=True` downloads and builds the Parquet file again, as `download` does. With `download=False`
it is a `ValueError`. Nothing is rebuilt without being asked: a silent repair would hide that a file
was damaged and could download 150 MB.

### 4.5 Features without leakage (F7)

```python
def feature_names(
    self,
    *,
    types: tuple[ColumnType | str, ...] | None = None,
    exclude_roles: tuple[ColumnRole | str, ...] = (),
    include_leakage: bool = False,
) -> tuple[str, ...]: ...
```

- The same on `DatasetInfo` and `RawData`. `exclude_roles` adds to what is left out, so
  `exclude_roles=("sensitive",)` cannot bring the leaking columns back.
- `include_leakage=True` gives today's result. The overview counts the leaking columns with it.
- COMPAS gives 19 features instead of 28. The scores of the COMPAS tool have no role and stay.
- The frame is unchanged: it still has every column of the source.

### 4.6 Documentation (F8, F12)

- The `BaseDataset` docstring replaces the sentence on constructor options by the rule "One name, one
  frame": a variant is another class with another `name`.
- `README.md` and `get_started.md` show the three lines that a user needs:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> features = raw.frame.select(raw.feature_names())  # doctest: +SKIP

```

- The Properties section of the guide becomes the tables of §1, without the last column.
- The three exceptions of §1.1 are stated in the guide, and in the docstrings of COMPAS (sensitive
  columns) and FICO HELOC (sorted rows, missing codes).

## 5. Public API after the change

| Today                                                   | Target                                                    |
| ------------------------------------------------------- | --------------------------------------------------------- |
| `fetch_dataset(...)`, `fetch(...)` without `force`      | keyword `force`                                           |
| `feature_names()` includes the leaking columns          | left out; `include_leakage=True` keeps them               |
| lists accepted for `levels`, `roles`, `types`, ...      | tuples only                                               |
| `load`: `PermissionError` or panic for a bad file       | `RuntimeError`                                            |
| `download`: the errors of `polars` for a bad source     | `RuntimeError` without values                             |
| `register_dataset` accepts an abstract class            | `TypeError`                                               |
| `hash(info)` raises                                     | works                                                     |
| none                                                    | `xaidata.utils.dtype.describe_dtype`                      |

Unchanged: `list_datasets`, `get_dataset_class`, `show_overview`, `download`, `is_downloaded`,
`check`, `RawData` and its other members, `replace_missing_values`, `sort_rows`, `shuffle_rows`, the
content and names of the Parquet files (no new dataset version, so nothing is downloaded again).

## 6. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).

| Step | Change                                                                                   | Findings    | Breaking | After | PR    |
| ---- | ---------------------------------------------------------------------------------------- | ----------- | -------- | ----- | ----- |
| 1    | **One read path:** `_read_cache`, `PanicException`, the docstrings and the guide.        | F1, F2      | yes      |       | #76   |
| 2    | **`force`** in `fetch` and `fetch_dataset`, and the error messages that name it.         | F5          | no       | 1     | #77   |
| 3    | **No value in errors:** `describe_dtype`, the errors of `read`, `RawData` and `Column`.  | F3, F4      | yes      | 2     | #78   |
| 4    | **Strict declarations:** tuples, the digest, the hash, the registration.                 | F6, F9-F11  | yes      |       | #79   |
| 5    | **Features without leakage,** the COMPAS docstring and the guide.                        | F7          | yes      | 4     | #81   |
| 6    | **Documentation:** variant rule, loading example, properties, exceptions of §1.1.        | F8, F12     | no       | 1-5   | #82   |

## 7. Tests and gates

The conventions of `CLAUDE.md` apply (unit tests mirroring the source tree, one behaviour per test,
literal expected values, 100% coverage, a regression test that fails without the fix).

- **Read path:** `load` and `check` on a missing, unreadable, truncated and stale file. A patched
  `pl.read_parquet` raises a `PanicException` in the unit tests; an integration test uses a real file
  that makes `polars` panic, stored as bytes in the test. If a `polars` release stops panicking on
  it, the test says so and the file is replaced or the case removed.
- **No value shown:** one test per error of §4.2, with a value that must not appear in the message
  or in the formatted traceback.
- **`force`:** builds again, and `download=False, force=True` raises.
- **Declarations:** a string and a list are refused for each of the five arguments; the hash of two
  equal declarations is equal.
- **Features:** the literal COMPAS names by default, and with `include_leakage=True`.
- **Downloads:** `inv test.downloads` by hand in the pull request of step 5, and weekly after that.

## 8. Decisions for the maintainers

**D1. Leave leaking features out by default?** _Recommended: yes._ The default should be the safe
one, and reproducing a leaky experiment stays one argument. Cost: `feature_names` acts on a
judgement. Alternative: keep the default and repeat the warning.

**D2. Dataset splits (issue #50)?** _Recommended: no split in the package._ Papers use different
protocols (holdout, k-fold, stratified, by time), and supporting them is the job of other libraries.
Document the recipe in the guide, and close the issue:

```python
frame = shuffle_rows(raw.frame, seed=42)
size = int(0.8 * frame.height)
train, test = frame[:size], frame[size:]
```

The recipe is not stratified, which matters for Credit Card Fraud; the guide says so. Alternative: a
`split_rows(frame, *, fraction, seed)` next to `shuffle_rows`. An official split of a source (for
example two files) should instead be kept as a column of the dataset.

**D3. Hide the message of `polars` when `read` fails?** _Recommended: yes._ It is the only way to
keep "No value shown" without parsing messages. Cost: a harder diagnosis of a changed source, which
a pinned digest makes rare. Alternative: keep the message and limit the property to reports.

**D4. Verify a digest of the Parquet file before reading it,** to avoid the abort on a corrupted
file? _Recommended: no._ It needs a second file per dataset and a hash at every load, for a case
that needs a damaged disk. Removing the file and fetching again repairs it.

**D5. `force` on `fetch`, or an automatic rebuild of a bad file?** _Recommended: `force`,_ see §4.4.

**D6. Keep the three exceptions to "Safe by default"?** _Recommended: yes,_ see §1.1. Alternatives:
leave the sensitive columns out unless asked for, or replace the missing codes in `load`, which would
give up "Raw".

## 9. Not covered

- **New datasets.** The package has 4 of the 10 core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md) (§4.1). Bike Sharing, Adult, Wine Quality and
  Telco Customer Churn are the next candidates, one pull request each, after checking the source,
  the terms and a second source. MIMIC needs credentialed access, which a pinned URL cannot provide.
  They need no change of the design.
- **Removing old Parquet files.** They are kept when a version changes and can be removed by hand.
- **Temporary directories left by a killed process** in the directory of a dataset (**[reading]**).
- **Checks of ranges or distributions,** a command line, and a check of all the datasets at once.
