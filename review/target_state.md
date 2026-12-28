# `xaidata`: target state and the changes to reach it

This document describes the design that `xaidata` should have, then the changes to make to the
current implementation (`main`, `57bb169`) to get there. It replaces the previous version, whose plan
(#38 to #46) is merged. The aim is a small package that is easy to maintain: **a `core` that knows no
dataset, one kind of dataset (pinned files and a `read`), one place for what is known about a
column, one set of checks**.
Breaking changes are accepted, and the future state is more important than the past one.

Evidence comes from probes and throw-away prototypes run on 2026-12-28 (Python 3.14.8, `polars` 2,
scikit-learn 1.10.0) on small examples and on the real downloads of the four datasets (scripts kept
outside the repository). Items marked **[verified]** were reproduced; **[reading]** comes from the
code. Nothing in `src`, `tests` or `docs` is changed by this document. On `57bb169`, the 466 unit and
integration tests pass with 100% coverage, and `ruff`, `ty` and `lint-imports` report nothing: the
findings below are about behaviour and design that no test covers.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI papers, and returns each one as
its source gives it, with what is declared about its columns. Every design choice below exists to
make one of these properties true **by construction**, not by the discipline of each dataset. The
last column says if `main` has the property today.

| Property                 | Statement                                                                                                                                                                             | Enforced by                        | Today             |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ----------------- |
| Raw                      | The values **and the order of the rows** are the ones of the source. The loader only names and types the columns. A derived column exists only if it is what the dataset is known as. | `read`, the pinned fingerprints    | no (F1)           |
| One name, one frame      | A dataset name and version give one frame. Sources that give different frames are different datasets.                                                                                 | cache name, review                 | partly (F2)       |
| Pinned                   | **Every** downloaded file is checked against a SHA-256 digest written in `xaidata` or in the user's class.                                                                            | `RemoteFile`, `download_file`      | no (F3)           |
| Contained                | Nothing is written outside the data directory, whatever the name of a dataset or of a file.                                                                                           | `DatasetInfo`, `RemoteFile`        | no (F4)           |
| Declared, not guessed    | Types, roles, levels, positive classes and missing codes are written in the code. A column that declares nothing is `unknown`.                                                        | `Column`                           | yes               |
| Declared once            | Everything about a column is in its `Column`, and everything derived from it (features, tasks, levels) is computed by one implementation.                                             | `Column`, `DatasetInfo`            | partly (F9)       |
| Consistent declarations  | A declaration that contradicts itself or its frame raises when it is created, not later and never silently.                                                                           | `Column`, `DatasetInfo`, `RawData` | no (F5, F6)       |
| Same checks on both ways | A frame that `download` refuses to save is also refused by `load`: columns, types, rows, no null or `NaN` in a target, values within the declared levels.                             | one check function                 | partly (F7)       |
| Offline after download   | A downloaded dataset is loaded without the network, and `download=False` never uses it.                                                                                               | `BaseDataset`                      | yes               |
| No partial file          | The Parquet file is moved in place once complete and checked.                                                                                                                         | `BaseDataset`                      | yes               |
| Parquet only             | The data directory holds Parquet files. The files of the source are deleted once converted.                                                                                           | `BaseDataset`                      | yes               |
| Visible downloads        | An interactive session shows the progress on the standard error. Logs and pipes get nothing, and `progress=False` turns it off.                                                       | `download_file`                    | yes               |
| Immutable declarations   | `DatasetInfo` and `Column` are frozen and the columns are a read-only mapping.                                                                                                        | dataclasses, `FrozenDict`          | yes               |
| Light                    | Importing the package imports no optional library, and a plain install loads **every** dataset.                                                                                       | lazy imports, package checks       | no (F3)           |
| Extensible               | A new dataset is one class with `info`, `files` and `read`. Once registered it works with `fetch_dataset`, `list_datasets` and `show_overview`.                                       | the registry                       | yes               |
| Separated                | What builds a dataset is in `core`, the datasets are in `datasets`, and `core` never imports `datasets`.                                                                              | import-linter                      | no (F13)          |
| Early, clear errors      | A wrong class or object fails before any download. An error names the dataset, the column and what to do.                                                                             | constructors                       | partly (F4 to F6) |
| Documented configuration | The data directory comes from the argument, else `XAI_DATA_DIR`, else the `.env` file of the current directory, else the default. Reading the file changes nothing in `os.environ`.   | `get_data_dir`                     | yes               |
| Honest about licenses    | `license` states only what the source declares, and the user is **given the page of the original source** to check it.                                                                | `DatasetInfo`, integration tests   | partly (F8)       |

Not guaranteed, and documented as such:

- **The correctness of the declarations.** Types and roles are a judgement.
- **The integrity of a file on the disk.** `load` checks the schema and the rules above, not every
  value. Anyone who can write in the data directory (or in a `.env` file that points to it) chooses
  what is loaded.
- **The availability of a source.** A file that moves or changes makes the download fail.
- **The immutability of the frame.** `RawData` does not copy it.
- **Splits, encodings and tensors.** They depend on the model and the experiment.

## 2. Constraints

1. **Simple and easy to maintain.** `src/xaidata` is about 2,600 lines for four datasets. The target
   removes the special cases (a dataset without file, two implementations of the column rules)
   instead of adding code next to them.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no adapter, no
   deprecation period.
3. **Changed data is a new version.** A change of a frame (F1) increments `info.version`.
4. **No new dependency.** `coola`, `polars` and `rich`, plus the `dotenv` extra.
5. **Adding a dataset stays cheap.** The catalog of `knowledge/` has many more datasets: the cost of
   the next one matters more than the cost of the four current ones.

## 3. What differs today

### 3.1 Data

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                       | Status         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **FICO HELOC is not in the order of its source.** `read` sorts the rows by all the columns, to make the OpenML and GitHub sources equal. OpenML was removed (#39), the sort stayed. Only 15 of the 10459 rows are at their published position, and the first 1000 rows have **0% `Bad`, against 49% in the published file**: a split or a batch taken in order is badly wrong. The values are the same.       | **[verified]** |
| F2  | **The cache ignores the files.** The Parquet name is `data-v{version}.parquet`. A new URL or SHA-256 with the same version returns the old data without a word, as does a user dataset registered under the name of a built-in one with the same `version` and schema (same directory, same file name).                                                                                                       | **[verified]** |
| F3  | **California Housing is the only special case.** scikit-learn downloads it: `xaidata` pins nothing, a plain install raises `MissingPackageError`, `info.source` is a function name, and `BaseDataset` needs a spinner, a "no file" branch and an extra for this one dataset. The archive that scikit-learn downloads is one file of 442 kB with a published SHA-256, and the frame can be built from it (§6). | **[verified]** |

### 3.2 Behaviour

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                  | Status         |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F4  | **Names are paths.** `name="../escape"`, `"a/b"` or `"/abs"` puts the directory of the dataset outside the data directory; `""` and `"."` make it the data directory itself. `RemoteFile("../../out.csv", ...)` writes a file outside the temporary directory, and it stays. Two files with the same name silently overwrite each other. An upper-case SHA-256 is refused only after the whole download. | **[verified]** |
| F5  | **Declarations can contradict themselves.** `Column(pl.Enum(["a", "b"]), levels=("x", "y"), positive_class="x")` is accepted. `missing_codes=("-9",)` on an `Int64` column, or `NaN` as a code, replaces nothing without a word. `DatasetInfo(license="", num_rows=-1, version=-1)` is accepted.                                                                                                         | **[verified]** |
| F6  | **`RawData` accepts a wrong `dtype`.** A column declared `String` with `Int64` values is accepted, so `info.schema` and `frame.schema` disagree. A dataset class without `info` fails with `AttributeError`.                                                                                                                                                                                             | **[verified]** |
| F7  | **The checks miss values.** A target declared with `levels=(1, 2)` that holds `0` is saved and loaded, and a `NaN` target passes "no null in a target". The levels are what gives the task and the positive class, so a wrong one is silent in an experiment.                                                                                                                                            | **[verified]** |
| F8  | **The source to check is not shown.** The overview and the summary say "check the original source" and show none. At load, `info.source` is filled with the file URLs: for Credit Card Fraud it is a TensorFlow bucket, not the ULB page. `raw.info` therefore differs from `cls.info`.                                                                                                                  | **[verified]** |
| F9  | **The column rules are written twice.** `info.py` has the free functions `find_levels`, `find_task`, `find_tasks` and `find_feature_names`, because a `DatasetInfo` can lack columns that the frame has. `RawData`, the summary and the overview call them in three ways, and the levels of a `pl.Enum` are looked up on each call.                                                                      | **[reading]**  |
| F10 | **`read_csv` fails on two ordinary types.** `pl.Boolean` and `pl.Time` raise `InvalidOperationError`, because every other type than a number is read as a string then cast. The reader parses both.                                                                                                                                                                                                      | **[verified]** |
| F11 | **The download tests check shapes, not data.** They check shapes, columns and two sums. A change of `read` or of a source that keeps them is not seen, and nothing would have failed on F1.                                                                                                                                                                                                              | **[reading]**  |
| F12 | **The documentation drifts.** The `README` names Bike Sharing and Adult, which are not available. The properties of the package are only written in this review document, not in the user guide.                                                                                                                                                                                                         | **[reading]**  |
| F13 | **The machinery and the datasets are mixed.** `datasets/` has seven modules of machinery next to the four datasets, so the next datasets of the catalog bury it. The import contract cannot say that the machinery knows no dataset. `base.py` (433 lines) also holds the data directory, the `.env` file and the checks of a frame.                                                                     | **[reading]**  |

What is already right and must not regress: raw values; one Parquet file per dataset; SHA-256 checks,
retries and atomic writes of `download_file`; checks before saving and after loading; `FrozenDict`
declarations; the registry; `replace_missing_values` returning a new frame; a `repr` of `RawData`
that shows no value; lazy imports; the license notices; the progress bar; the `.env` rules.

## 4. Target design

```text
fetch_dataset(name)  -->  registry: name -> class
                              |
                              v
                 BaseDataset   info, files (>= 1), read(paths)
                              |   download -> check digests -> read -> check frame -> Parquet
                              |   load     -> Parquet -> check frame
                              v
                 RawData(frame, info)     info declares exactly the columns of the frame
                              |
                              +-->  info.feature_names(), info.tasks, replace_missing_values, summary
```

There is one path: every dataset has pinned files and turns them into a frame.

### 4.1 Layout

```text
src/xaidata/
    core/                 what is needed to define, build and read a dataset
        info.py           ColumnType, ColumnRole, TaskType, Column, DatasetInfo
        raw.py            RawData
        base.py           BaseDataset, RemoteFile
        check.py          check_frame(frame, info)
        data_dir.py       get_data_dir and the .env file
        missing.py        replace_missing_values
        display.py        make_summary, make_overview
    datasets/             the datasets and their names
        california.py  compas.py  credit.py  fico.py
        registry.py       fetch_dataset, list_datasets, get_dataset_class, register_dataset,
                          show_overview
    utils/                helpers that know nothing about datasets
        csv.py  download.py  imports.py  mapping.py
```

```toml
layers = ["(xaidata.datasets)", "(xaidata.core)", "(xaidata.utils)"]
```

- **The rule:** a module goes to `core` if a new dataset needs it and it names no dataset, to
  `datasets` if it names one, and to `utils` if it would be useful without datasets. So the registry,
  which is created with the built-in classes, stays in `datasets`.
- **One import path per name.** `xaidata.core` is for who writes a dataset or handles a `RawData`:
  `BaseDataset`, `RemoteFile`, `Column`, `DatasetInfo`, the three enums, `RawData`,
  `replace_missing_values`, `get_data_dir`. `xaidata.datasets` is for who loads one: the four classes
  and the five functions of the registry. It does not re-export `core`.
- `display.py` is in `core` because `RawData.show_summary` uses it.
- `base.py` is split: `get_data_dir` with the `.env` reading goes to `data_dir.py`, and
  `_check_data` and `_check_schema` become the public function `check_frame`, with its own tests.
- `datasets/` stays flat, one module per dataset. Folders by domain would be a choice to make for
  each dataset, and the names are already the index.

### 4.2 `Column`

```python
@dataclass(frozen=True)
class Column:
    dtype: pl.DataType | type[pl.DataType] | None = None
    type: ColumnType = ColumnType.UNKNOWN
    roles: tuple[ColumnRole, ...] = ()
    levels: tuple[Any, ...] | None = None  # filled from the categories of a pl.Enum
    positive_class: Any = None
    missing_codes: tuple[Any, ...] = ()

    @property
    def task(self) -> TaskType | None: ...  # the task if this column is a target
```

- `levels` of a `pl.Enum` column are set from its categories at construction, so they are read in one
  place and `find_levels` disappears. Other `levels` given for a `pl.Enum` raise.
- With a `dtype`, the `levels` and `missing_codes` must be values of it
  (`pl.Series(values, dtype=dtype, strict=True)` raises for `"-9"` in an `Int64` column, `1000` in an
  `Int8` one or an unknown category, **[verified]**). `NaN` as a code raises.
- `task` replaces `find_task`.

### 4.3 `DatasetInfo`

```python
@dataclass(frozen=True, kw_only=True)
class DatasetInfo:
    license: str
    name: str | None = None
    source: str | None = None  # the page of the original source, to check the license
    targets: tuple[str, ...] = ()
    columns: Mapping[str, Column] = field(default_factory=dict)
    num_rows: int | None = None
    version: int = 1

    @property
    def schema(self) -> dict[str, pl.DataType | type[pl.DataType]]: ...
    @property
    def tasks(self) -> dict[str, TaskType]: ...
    def feature_names(self, *, types=None, exclude_roles=()) -> tuple[str, ...]: ...
```

- `name`, if given, matches `[a-z0-9][a-z0-9_]*`. It is a directory name and a registry key, and the
  four current names match.
- `license` is not empty; `num_rows` and `version` are at least 1.
- `source` is written in each built-in class (the StatLib, ProPublica, ULB and FICO pages). It is
  never filled from the files, so `raw.info == cls.info`. The overview and the summary show it next
  to the license.
- `tasks` and `feature_names` are the only implementation of these rules: `find_feature_names`,
  `find_tasks` and `NON_FEATURE_ROLES` are no longer public.

### 4.4 `RawData`

`RawData(frame, info)` completes `info` when it is created, so that `info.columns` has exactly the
columns of the frame, in its order:

- an undeclared column becomes `Column(dtype=frame.schema[name])`;
- a declared column without `dtype` gets the one of the frame;
- a declared `dtype` that differs from the frame raises (F6);
- a declared column or target that the frame does not have raises, as today.

Then `raw.columns` is `raw.info.columns`, `raw.tasks` is `raw.info.tasks` and `raw.feature_names` is
`raw.info.feature_names`. The API of `RawData` does not change. The change is that `raw.info` is
complete, so it can differ from the partial `info` that was given.

### 4.5 `BaseDataset` and `RemoteFile`

```python
class BaseDataset(ABC):
    info: ClassVar[DatasetInfo]
    files: ClassVar[tuple[RemoteFile, ...]]  # at least one

    @abstractmethod
    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame: ...
```

- `RemoteFile` checks its fields when it is created: `filename` is a plain file name, `sha256` is 64
  hexadecimal characters and is stored in lower case.
- `check_info` also requires `info` and at least one file, with different names (F4, F6).
- **Cache name:** `data-v{version}-{key}.parquet`, where `key` is the first 8 characters of the
  SHA-256 of the digests of the files. A new source file is a new cache file (F2). A change of `read`
  still needs a new `version`; the pinned fingerprints of §8 catch a forgotten one. A change of the
  declared schema is already refused by `load`.
- **One check** of the frame, used by `download` and `load`: columns and types, at least one row,
  `num_rows`, no null and no `NaN` in a target, and, for a column with `levels`, no value outside
  them other than a null or a missing code (F7). The four real frames pass it (**[verified]**).
- `download`, `is_downloaded`, `load`, `fetch` and their arguments do not change.
- Removed: `_show_spinner`, the branch for a dataset without file, and the fill of `source`.

### 4.6 California Housing

```python
files = (
    RemoteFile(
        "cal_housing.tgz",
        url="https://ndownloader.figshare.com/files/5976036",
        sha256="aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681",
    ),
)
```

`read` takes the member `CaliforniaHousing/cal_housing.data` with `tarfile` (read in memory, nothing
is extracted to the disk), reads it with `polars` and derives the three ratios and the target as
scikit-learn does. The frame is **equal to the current one, value for value** (**[verified]**), so
it is the dataset that the papers use. One trap: the target must be divided by a full column of
`100000.0`. `polars` optimises a division by a scalar, and 11727 of the 20640 values then differ in
the last bit. The fingerprint test of §8 guards this.

The `sklearn` extra, `is_sklearn_available` and `check_sklearn` are removed.

### 4.7 Smaller changes

- **FICO HELOC:** no sort, `version = 2` (F1).
- **`read_csv`:** `pl.Boolean` is parsed by the reader like a number, and `pl.Time` with `to_time`
  (F10). Arguments such as `null_values` or `has_header` come with the first dataset that needs them.
- **`replace_missing_values`:** the codes are validated by `Column`, the behaviour does not change.

## 5. Public API after the change

| Today                                                            | Target                                    |
| ---------------------------------------------------------------- | ----------------------------------------- |
| `find_feature_names`, `find_tasks` (`info.py`)                   | `info.feature_names(...)`, `info.tasks`   |
| `xaidata.datasets.base`, `.info`, `.raw`, `.missing`, `.display` | `xaidata.core.*`                          |
| `from xaidata.datasets import BaseDataset, Column, RawData, ...` | `from xaidata.core import ...`            |
| `find_levels`, `find_task` (`info.py`)                           | `column.levels`, `column.task`            |
| `raw.info` as given, plus `source` at load                       | `raw.info` with every column of the frame |
| `info.source`: a file URL or a function name                     | the page of the original source           |
| `data-v{version}.parquet`                                        | `data-v{version}-{key}.parquet`           |
| `xaidata[sklearn]`                                               | removed                                   |
| any `name`, `filename`, `sha256`                                 | checked at construction                   |
| FICO HELOC version 1, sorted                                     | version 2, published order                |

Unchanged, apart from the import path of the names that move to `core`:
`fetch_dataset`, `list_datasets`, `get_dataset_class`, `register_dataset`, `show_overview`, `get_data_dir`, `download`, `load`, `fetch`, `is_downloaded`, `raw.frame`,
`raw.columns`, `raw.tasks`, `raw.feature_names`, `raw.license`, `raw.target_names`,
`raw.show_summary`, `replace_missing_values`, `read_csv`, `download_file`.

A user with a cache from `57bb169` downloads each dataset once more, because of the new file names.
The old files can be deleted.

## 6. Evidence: prototypes

| Check                                                                                                 | Result                        |
| ----------------------------------------------------------------------------------------------------- | ----------------------------- |
| California Housing from the pinned archive with `tarfile` and `polars`, divisor as a column           | equal to today                |
| The same, divided by a scalar                                                                         | 11727 targets differ          |
| FICO HELOC without the sort, then sorted, against today's frame                                       | equal                         |
| `Column` with `levels` from `pl.Enum` and a `task` property, on the declarations of the four datasets | same tasks as today           |
| The same columns with `pickle`, `deepcopy` and `dataclasses.replace`                                  | work                          |
| Level check on the four real frames                                                                   | no violation                  |
| The reader of `polars` with a `Boolean` or `Time` override                                            | parses both                   |
| `base`, `info`, `raw`, `missing`, `display` moved to `core` in a copy of the repository, three layers | contract kept, 466 tests pass |

The move was made without the split of `base.py` and without removing the re-exports.

The prototypes do not cover the completion of `info` in `RawData`, the new cache name or the checks of
the constructors: these are small, and their risk is in the tests to update, not in feasibility.
When writing the level check, pass the levels to `is_in` with `.implode()`: a `Series` of the same
type is deprecated, and the tests turn warnings into errors.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).
Every step keeps the package releasable. The fingerprints come first, then the move, which
should be merged before the other changes to avoid conflicts, then the wrong data.

| Step | Change                                                                                                                                                                                  | Findings   | Breaking | PR  |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- | -------- | --- |
| 1    | **Fingerprints** of the four frames in `tests/downloads/` (§8), recorded on `57bb169`.                                                                                                  | F11        | no       | #51 |
| 2    | **`core` subpackage:** move the modules, split `base.py`, update the imports, the tests (`tests/unit/core/`), the layers and the reference pages (`refs/core.md`). No behaviour change. | F13        | yes      | #52 |
| 3    | **FICO order:** remove the sort, `version = 2`, update its docstrings, the guide and the fingerprint.                                                                                   | F1         | yes      | #53 |
| 4    | **Contained names:** the checks of `name`, `filename`, `sha256`, duplicate files and a missing `info`.                                                                                  | F4, F6     | yes      | #54 |
| 5    | **California Housing from its archive:** delete the `sklearn` extra, the spinner and the "no file" branch; `files` is required.                                                         | F3         | yes      | #56 |
| 6    | **Cache key** in the Parquet name.                                                                                                                                                      | F2         | yes      | #57 |
| 7    | **`Column`:** levels of an enum, validation of the codes and levels, `task`; then `DatasetInfo.tasks` and `feature_names`, and the completion of `info` in `RawData`.                   | F5, F6, F9 | yes      | #58 |
| 8    | **Level and `NaN` checks** of the frame.                                                                                                                                                | F7         | yes      | #59 |
| 9    | **`source`** declared in each dataset, shown by the overview and the summary; checks of `license`, `num_rows`, `version`.                                                               | F5, F8     | yes      |     |
| 10   | **`read_csv`:** `Boolean` and `Time`.                                                                                                                                                   | F10        | no       |     |
| 11   | **Documentation:** a "Properties" section in `uguide/datasets.md` (the table of §1 without its last column), and the list of datasets of the `README`.                                  | F12        | no       |     |

Each step also updates the docstrings, the guide and the reference pages of what it changes. Step 5
also updates `tests/package/checks.py` (`EXTRAS`), `get_started.md`, the markers of
`tests/conftest.py`, `uv.lock` and the package versions of `dev/`. Steps 3, 4, 10 and 11 are
independent of the others.

## 8. Tests and gates

The conventions of `CLAUDE.md` apply (unit tests mirroring the source tree, one behaviour per test,
literal expected values, a regression test for every fix that fails without it, 100% coverage, no
local imports).

- **Fingerprints (the data gate).** For each dataset, `tests/downloads/` asserts literal values: the
  shape, the first and last rows, and the sum of each numeric column (exact for integers,
  `objects_are_allclose` for floats, plus the exact `MedHouseVal` of a few rows for §4.5). Hashes of
  `polars` are not used, since they are not stable across versions. The `Downloads` workflow runs
  them weekly, not on a pull request, so steps 2, 3, 5 and 7 run `inv test.downloads` by hand and say
  so in the pull request.
- **FICO order:** a unit test of `read` with rows that are not sorted.
- **Contained:** each refused name, file name and digest, one test each, and an upper-case digest
  accepted; nothing is created outside the data directory.
- **California Housing:** a unit test of `read` on a small archive built in the test (three rows),
  with the whole frame as literal; a missing member raises.
- **Cache key:** a new digest gives a new path; an integration test downloads a `file://` URL, changes
  the source and its digest, and gets the new values.
- **Declarations:** enum levels filled and conflicting ones refused; codes and levels of another type
  refused; `task` for each type and number of levels; `RawData` completes, orders and refuses a
  wrong `dtype`; the given `info` is not changed.
- **Checks:** a value outside the levels and a `NaN` target are refused by `download` and by `load`;
  a null or a missing code is accepted.
- **Built-in datasets** (integration, parametrised): the license notice, a `source`, a task for every
  target, no `unknown` feature, no `leakage` target, `num_rows`, `pickle`.
- **Plain install:** `tests/package/checks.py` checks the lazy imports.

## 9. Decisions for the maintainers

**D1. Publish FICO HELOC in its published order?** _Recommended: yes._ It is the meaning of "raw",
and the sort hides all the `Bad` rows at the end. Cost: results that depend on the row order change,
which the `version` records. A user who wants the old order sorts the frame.

**D2. Download California Housing directly instead of through scikit-learn?** _Recommended: yes._ It
is pinned, needs no extra and removes the only special case. Costs: about 15 lines that derive the
ratios are now ours, and if figshare moves the file, we update the URL, where scikit-learn would have
done it. It reverses "libraries first" of [`datasets.md`](datasets.md). A future dataset that only a
library can give needs its own design then.

**D3. Refuse values outside the declared levels?** _Recommended: yes._ The levels give the task and
the positive class. A source that adds a level is a changed dataset, which must be reported.
Alternative: check the targets only.

**D4. Complete `info` in `RawData`?** _Recommended: yes._ One object then answers every question about
the columns. Alternative: keep `info` as given and keep the free functions, which keeps F9.

**D5. Classes, or one `Dataset(info, files, read)` object?** _Recommended: keep the classes._ An
object would validate at construction and remove `check_info`, but a dataset with options needs a
constructor, and the change brings no behaviour.

**D6. Delete the old cache files?** _Recommended: no._ `xaidata` does not delete files in a directory
that the user chose. The guide says they can be removed.

**D7. A `core` subpackage?** _Recommended: yes._ The line between the machinery and the datasets is
then checked by `import-linter`, and `datasets/` holds only what grows. Cost: every import of a core
name changes. Alternatives: keep the flat `datasets/`, which costs nothing today and more with each
dataset; or keep the machinery in `datasets/` and move the datasets to `datasets/builtin/`, which
separates the files but gives longer paths and no name for what a dataset author imports.

## 10. Not covered

- **New datasets** (Adult, Bike Sharing, ...). They come after step 7, so each is written once. The
  design takes a zip archive or two files in `read`; a dataset whose source splits train and test
  (Adult) needs a decision on whether the split is a column.
- **Splits, encodings and tensors:** out of the package.
- **Several target choices** for one dataset (FICO as a regression on `ExternalRiskEstimate`, which
  has 598 negative codes): `info.targets` holds one choice, and a user builds another `RawData`.
- **Unregistering a dataset.** The tests use the private registry for it; add a function when a user
  asks.
- **Credentialed sources** (MIMIC): they need a design of their own.
- **Several URLs per file.**
