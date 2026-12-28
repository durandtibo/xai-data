# `xaidata`: target state and the changes to reach it

This document describes the design that `xaidata` should have, then the changes to make to the
current implementation (`main`, `9598bca`) to get there. It replaces the previous version, whose plan
(#51 to #62) is merged. The aim is a small package that is easy to maintain: **one kind of dataset,
one place for what is declared, one implementation of the checks that both enforces and reports
them**. Breaking changes are accepted, and the future state is more important than the past one.

It adds two features: a `check` method that shows with `rich` whether the data is the one that the
dataset declares, and weekly tests that compare the sources of a dataset that has several of them.

Evidence comes from probes and a throw-away prototype run on 2026-12-28 on `main` and on the real
downloads (scripts kept outside the repository). Items marked **[verified]** were reproduced;
**[reading]** comes from the code. This document changes nothing in `src`, `tests` or `docs`. On
`9598bca`, the 574 unit and integration tests pass with 100% coverage, the 27 download tests pass,
and `ruff`, `ty` and `lint-imports` report nothing.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI papers, and returns each one as
its source gives it, with what is declared about its columns. Every design choice below exists to
make one of these properties true **by construction**, not by the discipline of each dataset.

| Property                 | Statement                                                                                                                                                             | Enforced by                        | Today       |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ----------- |
| Raw                      | The values and the order of the rows are the ones of the source. A derived column exists only if it is what the dataset is known as.                                  | `read`, the pinned fingerprints    | yes         |
| One name, one frame      | A dataset name and version give one frame. Sources that give different frames are different datasets.                                                                 | cache name, review                 | yes         |
| Pinned                   | Every downloaded file, of the package or of its tests, is checked against a SHA-256 digest.                                                                           | `RemoteFile`, `download_file`      | yes         |
| Contained                | Nothing is written outside the data directory, whatever the name of a dataset or of a file.                                                                           | `DatasetInfo`, `RemoteFile`        | yes         |
| Declared, not guessed    | Types, roles, levels, positive classes and missing codes are written in the code. A column that declares nothing is `unknown`.                                        | `Column`                           | yes         |
| Declared once            | Everything about a column is in its `Column`, and everything derived from it is computed by one implementation.                                                       | `Column`, `DatasetInfo`            | yes         |
| Consistent declarations  | A declaration that contradicts itself or its frame raises when it is created.                                                                                         | `Column`, `DatasetInfo`, `RawData` | yes         |
| One set of checks        | What `download` and `load` refuse is exactly what `check` reports as failed.                                                                                          | `check_frame`                      | no (F1)     |
| Verifiable               | A user can ask at any time whether the data passes the checks, and gets one line per check, passed or failed. Asking changes nothing and raises nothing for bad data. | `check`                            | no (F1)     |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                                                                             | `check_frame`                      | no (F2)     |
| No value shown           | A check report, its error and a `repr` give names, types and counts, never a value of the data.                                                                       | review, tests                      | yes         |
| Cross-checked sources    | When a dataset has several independent sources, a weekly test says if they still give the same data.                                                                  | `tests/downloads/`                 | no (F4)     |
| Offline after download   | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it.                                                                   | `BaseDataset`                      | yes         |
| No partial file          | The Parquet file is moved in place once complete and checked.                                                                                                         | `BaseDataset`                      | yes         |
| Parquet only             | The data directory holds Parquet files. The files of the source are deleted once converted.                                                                           | `BaseDataset`                      | yes         |
| Visible downloads        | An interactive session shows the progress on the standard error, and `progress=False` turns it off.                                                                   | `download_file`                    | yes         |
| Immutable declarations   | `DatasetInfo`, `Column` and the check reports are frozen, and the columns are a read-only mapping.                                                                    | dataclasses, `FrozenDict`          | yes         |
| Light                    | Importing the package imports no optional library, and a plain install loads every dataset.                                                                           | lazy imports, package checks       | yes         |
| Extensible               | A new dataset is one class with `info`, `files` and `read`. It gets `check` for free.                                                                                 | `BaseDataset`, the registry        | yes         |
| Separated                | What builds a dataset is in `core`, the datasets are in `datasets`, and `core` never imports `datasets`.                                                              | import-linter                      | yes         |
| Early, clear errors      | A wrong class or object fails before any download. An error names the dataset, the column and what to do.                                                             | constructors                       | partly (F3) |
| Documented configuration | The data directory comes from the argument, else `XAI_DATA_DIR`, else the `.env` file, else the default.                                                              | `get_data_dir`                     | yes         |
| Honest about licenses    | `license` states only what the source declares, and the user is given the page of the original source.                                                                | `DatasetInfo`, integration tests   | yes         |

Not guaranteed, and documented as such:

- **The correctness of the declarations.** Types and roles are a judgement.
- **The values of a file on the disk.** `check` verifies the shape, the columns, the types, the
  targets and the levels. A changed value that keeps them is not seen; `download(force=True)` builds
  the file again from the pinned source.
- **That a second source is right.** Two sources that agree can both be copies of one wrong file.
- **The availability of a source.** A file that moves or changes makes the download fail.
- **The immutability of the frame.** `RawData` does not copy it.
- **Splits, encodings and tensors.** They depend on the model and the experiment.

## 2. Constraints

1. **Simple and easy to maintain.** The checks stay one function in one module. No check framework,
   no plugin, no severity level.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola`, `polars` and `rich`, plus the `dotenv` extra.
4. **A second source costs the user nothing.** It is test data: the package does not download it.
5. **Adding a dataset stays cheap.** It needs no code for its checks.

## 3. What differs today

| #   | Finding                                                                                                                                                                                                        | Status         |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **No way to verify the data.** `check_frame` runs inside `download` and `load` only. It returns nothing, so a user cannot see what was verified.                                                               | **[reading]**  |
| F2  | **The first failure hides the others.** A frame with a wrong row count, a wrong type and a null target reports the row count only.                                                                             | **[verified]** |
| F3  | **`load` hides the reason.** Every failed check becomes "... is out of date: call download(force=True)". The check that failed is only in `__cause__`.                                                         | **[verified]** |
| F4  | **One source per dataset, never compared.** The download tests compare each dataset with literals recorded from its own source. Three of the four datasets have a second copy that gives the same data (§5.1). | **[verified]** |
| F5  | **Outdated statement.** `datasets/credit.py` says that the OpenML copy (dataset 1597) hides the `Time` column. Its Parquet file has it, with the same 284807 rows and values in the same order.                | **[verified]** |
| F6  | **`check_info` will be ambiguous.** `BaseDataset.check_info` validates the class declaration. Next to a `check` of the data, the two names are easy to confuse.                                                | **[reading]**  |

What is already right and must not regress: raw values; one Parquet file per dataset; SHA-256
checks, retries and atomic writes of `download_file`; checks before saving and after loading; the
fingerprints of the download tests; the frozen declarations; the registry; lazy imports.

The rest of the package (`info.py`, `raw.py`, `missing.py`, `utils/`, the registry, the layout) was
reviewed and needs no design change.

## 4. Target design

```text
                      check_frame(frame, info) -> CheckReport
                          |                |              |
          download, load  |                |              |  RawData.check()
          report.raise_if_failed()         |              |
                                BaseDataset.check()       |
                                           |              |
                                           v              v
                                      report.show()   ->  rich table, ✓ / ✗
```

One function produces the results. `download` and `load` raise on them, and `check` shows them.

### 4.1 The report

In `core/check.py`:

```python
@dataclass(frozen=True)
class CheckResult:
    name: str  # "rows", "column types", ...
    passed: bool
    detail: str = ""  # what was found, and what was expected if it failed


@dataclass(frozen=True)
class CheckReport:
    dataset: str | None
    results: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool: ...
    def raise_if_failed(self) -> None: ...  # RuntimeError with every failed result
    def show(self, *, console: Console | None = None) -> None: ...


def check_frame(frame: pl.DataFrame, info: DatasetInfo) -> CheckReport: ...
```

`check_frame` always returns these results, in this order:

| Check                  | Passes if                                                                              |
| ---------------------- | -------------------------------------------------------------------------------------- |
| rows                   | there is at least one row, and `info.num_rows` rows if it is declared                  |
| number of columns      | the frame has as many columns as `info.columns`                                        |
| column names and order | the names are the ones of `info.columns`, in their order                               |
| column types           | each declared column is present with its `dtype`                                       |
| targets                | each target is present, without null and without `NaN`                                 |
| levels                 | each column with `levels` is present, with no value outside them and the missing codes |

- The checks are independent: each one runs on its own, whatever the others gave. A column that is
  missing or of another type fails the checks that need it, instead of raising.
- A detail has names, types and counts, never a value of the data.
- A new check is one private function and one line of `check_frame`.

### 4.2 `check`

```python
>>> report = get_dataset_class("fico_heloc")().check()  # doctest: +SKIP
>>> report.show()  # doctest: +SKIP
>>> report.passed  # doctest: +SKIP
True
```

- `BaseDataset.check()` reads the Parquet file and checks it against `cls.info`. It downloads and
  writes nothing. It adds a first result, **readable file**: a damaged file gives a failed report
  with this result only. A dataset that is not downloaded raises `RuntimeError`, as `load` does,
  because there is nothing to check.
- `RawData.check()` is `check_frame(self.frame, self.info)`, for a frame that is already in memory,
  for example after a change in place. For a `RawData` built by hand, `info` is completed from the
  frame, so only what the caller declared is really verified.
- `load` raises with the failed results in its message, for example
  `... does not pass the checks (rows: 100, expected 10,459): call download(force=True)` (F3).

### 4.3 Display

`display.py` gets `make_check_report(report) -> Group`, used by `CheckReport.show`, like
`make_summary`. A passed check has a green `✓` and a failed one a red `✗`, so the result does not
depend on the colors. The title gives the number of passed checks. The prototype, on a FICO frame cut
to 100 rows without `MaxDelqEver` (**[verified]**; the title is left out and
the names are the ones of §4.1):

```text
┏━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃   ┃ check                  ┃ detail                                 ┃
┡━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ ✗ │ rows                   │ 100, expected 10,459                   │
│ ✗ │ number of columns      │ 23, expected 24                        │
│ ✗ │ column names and order │ missing ['MaxDelqEver'], unexpected [] │
│ ✗ │ column types           │ MaxDelqEver: None, expected Int64      │
│ ✓ │ targets                │                                        │
│ ✓ │ levels                 │                                        │
└───┴────────────────────────┴────────────────────────────────────────┘
```

The details are written as `Text`, so brackets are not read as markup.

## 5. Consistency between sources

### 5.1 The sources (**[verified]** on 2026-12-28)

| Dataset            | Source of the package | Second source                                                                                | Compared with the package                                                                 |
| ------------------ | --------------------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| California Housing | figshare archive      | [OpenML 537](https://www.openml.org/d/537), census values, derived with the same expressions | equal, same order                                                                         |
| Credit Card Fraud  | TensorFlow bucket     | [OpenML 1597](https://www.openml.org/d/1597)                                                 | equal, same order, once `Class` is cast from text to integer                              |
| FICO HELOC         | GitHub copy           | [OpenML 46932](https://www.openml.org/d/46932), from a Kaggle copy                           | same columns and rows, **in another order**                                               |
| COMPAS             | ProPublica repository | none found                                                                                   | OpenML 42193 is a processed subset (5278 rows, 14 columns): another dataset, not a source |

The files of the second sources, with the digests of the versions that were compared:

| URL                                                            | SHA-256                                                            | Size   |
| -------------------------------------------------------------- | ------------------------------------------------------------------ | ------ |
| `https://data.openml.org/datasets/0000/0537/dataset_537.pq`    | `f00c21ea1819899b50b8aa79363f2df0bd1db237eeab341bb5a8d06b574989fb` | 0.4 MB |
| `https://data.openml.org/datasets/0000/1597/dataset_1597.pq`   | `b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d` | 73 MB  |
| `https://data.openml.org/datasets/0004/46932/dataset_46932.pq` | `65cec2870c8bebfcd83c3923a3486155955faf5d64e3fc5b8e0ff6630eb85531` | 0.2 MB |

`fetch_california_housing` of scikit-learn is not a second source: it downloads the same figshare
file. StatLib, the original host of California Housing, did not answer (`houses.zip`, HTTP and HTTPS),
so it was not compared. OpenML 45554 (FICO, "cleaned") has 9871 rows and is another dataset.

### 5.2 The tests

One module, `tests/downloads/test_consistency.py`:

```python
# name of the dataset: the file of the second source, how to read it, if the order is the same
SECOND_SOURCES = {
    "california_housing": (RemoteFile(...), read_openml_houses, True),
    "credit_card_fraud": (RemoteFile(...), read_openml_creditcard, True),
    "fico_heloc": (RemoteFile(...), read_openml_heloc, False),
}
```

- For each entry, the test fetches the dataset, downloads the second file with `download_file` and
  its digest, converts it to the columns and types of the dataset, then asserts the same height,
  the same columns and equal values. The values are exact, with no tolerance. When the order differs,
  both frames are sorted by all their columns first.
- A new dataset with a second source adds one entry and one reader.
- **The weekly run exists:** `ci-downloads.yaml` runs `tests/downloads/` every Monday, so it picks
  the module up. Only its header comment and `.github/GUIDELINES.md` change.
- A failure has two causes to tell apart: a digest mismatch says that a source changed its file, an
  assertion says that the data differs. In both cases a maintainer looks at it; the package is not
  affected.

## 6. Public API after the change

| Today                                  | Target                                                   |
| -------------------------------------- | -------------------------------------------------------- |
| no way to verify                       | `BaseDataset.check()`, `RawData.check()`                 |
| `check_frame` raises the first failure | `check_frame` returns a `CheckReport`                    |
| none                                   | `CheckReport`, `CheckResult`, exported by `xaidata.core` |
| `BaseDataset.check_info()`             | `BaseDataset.validate_info()`                            |
| `load`: "... is out of date"           | the message names every failed check                     |

Unchanged: `fetch_dataset`, `list_datasets`, `get_dataset_class`, `register_dataset`,
`show_overview`, `download`, `load`, `fetch`, `is_downloaded`, `RawData` and its other members,
`replace_missing_values`, the Parquet files and their names. No `version` changes, and no dataset is
downloaded again.

## 7. Evidence: prototype

| Check                                                                   | Result                  |
| ----------------------------------------------------------------------- | ----------------------- |
| The six checks of §4.1 on the four real datasets                        | all pass                |
| Time of the six checks, per dataset                                     | 0.1 to 2.3 ms           |
| The same on a damaged FICO frame                                        | four failures, no error |
| The comparisons of §5.1 for California Housing, Credit Card Fraud, FICO | equal                   |

The prototype does not cover the `CheckReport` class, the two `check` methods, or a column of another
type in the level check.

## 8. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).

| Step | Change                                                                                                                                            | Findings | Breaking | PR  |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | -------- | --- |
| 1    | **Rename** `check_info` to `validate_info`.                                                                                                       | F6       | yes      |     |
| 2    | **Report:** `CheckResult`, `CheckReport`; `check_frame` returns it; `download` and `load` raise from it.                                          | F2, F3   | yes      |     |
| 3    | **`check`:** `BaseDataset.check`, `RawData.check`, `make_check_report`, the guide, the properties of §1 (without the last column) and the README. | F1       | no       |     |
| 4    | **Second sources:** `tests/downloads/test_consistency.py`, the header of `ci-downloads.yaml`, `GUIDELINES.md`.                                    | F4       | no       |     |
| 5    | **Docstring** of `datasets/credit.py`.                                                                                                            | F5       | no       |     |

Steps 1 to 3 are a stack. Steps 4 and 5 are independent.

## 9. Tests and gates

The conventions of `CLAUDE.md` apply (unit tests mirroring the source tree, one behaviour per test,
literal expected values, 100% coverage).

- **Each check:** one test that passes and one per way to fail (no row, wrong count; missing,
  extra, reordered column; wrong type; null, `NaN` and missing target; value outside the levels,
  missing column with levels). One test asserts a whole report as a literal.
- **Independence:** a frame with several defects gives every failure.
- **No value shown:** a value outside the levels does not appear in the detail or the error.
- **`check`:** not downloaded raises; a damaged file and a stale file give a failed report; the file
  is not changed; no network is used.
- **Display:** `✓` for a passed check and `✗` for a failed one, on a recording console; brackets in
  a name are shown as is.
- **Integration:** `check` on a `file://` dataset, without patching.
- **Sources:** `test_consistency.py`, run by hand with `inv test.downloads` in the pull request of
  step 4, and weekly after that.

## 10. Decisions for the maintainers

**D1. `check` or `validate`?** _Recommended: `check`,_ with `check_frame` as it is named today.
`validate` is kept for arguments and declarations, as in `coola.validation`.

**D2. A `check` on `RawData` too?** _Recommended: yes._ It is one line, and "the raw data" is the
object that a user holds. Cost: on a `RawData` returned by `load` it passes by construction, unless
the frame was changed. Alternative: `BaseDataset.check` only.

**D3. Store a digest of the content, to verify the values?** _Recommended: no._ The hashes of
`polars` are not stable across versions, and a digest of the Parquet bytes depends on the writer. The
pinned source and the fingerprints of the download tests cover the values.

**D4. Second sources in the package, as fallbacks of the download?** _Recommended: no, tests only._ A
fallback would give FICO another row order, against "Raw" and "One name, one frame", and California
Housing and Credit Card Fraud would need a second reader in `src`. Revisit if a source disappears.

**D5. Pin the digests of the second sources?** _Recommended: yes._ It is what "Pinned" says and what
`download_file` requires. Cost: OpenML can write its Parquet files again with the same data, and the
digest is then updated by hand.

**D6. Download the 73 MB second copy of Credit Card Fraud every week?** _Recommended: yes._ The
workflow already downloads 150 MB for this dataset.

## 11. Not covered

- **Checks of ranges, distributions or null counts.** They need values declared per column. Add one
  when a real defect passes the six checks.
- **A check of all the datasets at once,** and a command line: `list_datasets` and
  `get_dataset_class` give a loop of a few lines.
- **A second source for COMPAS.** Only OpenML was searched.
- **New datasets** (Adult, Bike Sharing, ...): each adds its second source when it has one.
- **The licenses of the second sources.** `xaidata` downloads them in its tests only and states
  nothing about them.
