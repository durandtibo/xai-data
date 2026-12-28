# `xaidata`: target state and the changes to reach it

This document describes the design that `xaidata` should have, then the changes to make to the
current implementation (`main`, `a44809e`) to get there. Its aim is a small package that is easy to
maintain: **one declaration per column, one list of datasets, one set of checks**. Breaking changes
are accepted, and the future state is more important than the past one.

Evidence comes from probes and a throw-away prototype run on 2026-12-28 (Python 3.14, scripts kept
outside the repository). Items marked **[verified]** were reproduced; **[reading]** comes from the
code. Nothing in `src`, `tests` or `docs` is changed by this document. On `a44809e`, the unit and
integration tests pass (414 tests, 100% coverage), and `ruff`, `ty` and `lint-imports` report
nothing: the findings below are about the design and about behaviour that no test covers.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI papers, and returns each one as
its source gives it, with what is declared about its columns. These are the properties of the
target package. Every design choice below exists to make one of them true **by construction**
instead of by the discipline of each dataset.

| Property                 | Statement                                                                                                                                                                                                                                           | Enforced by                             |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| Raw                      | A loader returns the source values. It only sets the column types. Nothing is filtered, imputed, scaled or encoded unless the user asks for it.                                                                                                     | the loaders, the tests of the downloads |
| One name, one frame      | Sources that give the same frame are one dataset with several sources. Sources that give different frames (rows, columns or values) are different datasets, each with its own name.                                                                 | review of each new dataset              |
| Declared, not guessed    | Types, roles, levels, positive classes and missing codes are written in the code. A column that declares nothing is `unknown`.                                                                                                                      | `Column`                                |
| Declared once            | Everything about a column is in one place. A column cannot have a type or a role and be absent from the schema.                                                                                                                                     | `Column`, `DatasetInfo`                 |
| Same checks on both ways | A frame that `download` refuses to save is also refused by `load`: columns, types, number of rows, at least one row, no null in a target.                                                                                                           | one check function                      |
| Pinned                   | A downloaded file is checked against its SHA-256 digest before it is converted. A dataset that comes from a library is checked against its schema and number of rows.                                                                               | `download_file`, the check function     |
| Offline after download   | A downloaded dataset is loaded without the network, and `download=False` never uses it.                                                                                                                                                             | `BaseDataset`                           |
| No partial file          | The Parquet file is moved in place once complete and checked.                                                                                                                                                                                       | `BaseDataset`                           |
| Visible downloads        | An interactive session shows the progress of a download on the standard error. Logs and redirected output get nothing, and `progress=False` turns it off.                                                                                           | `download_file`, `BaseDataset`          |
| Parquet only             | The data directory holds one Parquet file per dataset. The files of the source are downloaded to a temporary directory and deleted once converted.                                                                                                  | `BaseDataset`                           |
| Immutable declarations   | `DatasetInfo` and `Column` are frozen, and the columns are a read-only mapping. A user cannot change what a dataset declares for the rest of the process.                                                                                           | frozen dataclasses, `FrozenDict`        |
| Light                    | Importing the package imports no optional library. A plain install loads every dataset whose source is a file.                                                                                                                                      | lazy imports, `tests/package/checks.py` |
| Extensible               | A new dataset is one class with `info`, `files` and `read`. Once registered it works with `fetch_dataset`, `list_datasets` and `show_overview`.                                                                                                     | the registry                            |
| Early, clear errors      | A wrong declaration fails when the class or the object is created, not after a download. An error names the dataset, the column and what to do.                                                                                                     | the dataclasses, `BaseDataset`          |
| Documented configuration | The data directory comes from the argument, else the environment variable, else the `.env` file of the current directory (`dotenv` extra), else the default. Reading the file changes nothing in `os.environ`, and no parent directory is searched. | `get_data_dir`                          |
| Honest about licenses    | `license` states only what the source declares, and the user is told to check the source.                                                                                                                                                           | `DatasetInfo`, the integration tests    |

Not guaranteed, and documented as such:

- **The correctness of the declarations.** Types and roles are a judgement. A column without the
  `leakage` role can still give the target away.
- **The values of a dataset that comes from a library** (California Housing): the schema and the
  number of rows are checked, not every value.
- **The availability of a source.** A file that moves or changes makes the download fail.
- **Splits, encodings and tensors.** They depend on the model and the experiment.

## 2. Constraints

1. **Simple and easy to maintain.** `src/xaidata` is about 2,800 lines for four datasets. The target
   removes the code that exists to work around the design instead of adding code next to it.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no adapter, no
   deprecation period.
3. **Same data.** The frames of the four datasets do not change, so no cache `version` changes.
4. **No new required dependency.** `coola`, `polars` and `rich`, plus the `sklearn` and `dotenv`
   extras.
5. **Adding a dataset stays cheap.** The catalog of `knowledge/` has many more datasets: the cost of
   the next one matters more than the cost of the four current ones.

## 3. What differs today

### 3.1 Behaviour

| #   | Finding                                                                                                                                                                                                                                                       | Property      | Status         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------------- |
| B1  | `fetch_dataset("fico_heloc")` fails on a plain install with `MissingPackageError`: the default source is OpenML, which needs scikit-learn, although a source pinned by SHA-256 needs only the standard library.                                               | Light         | **[verified]** |
| B2  | `load` checks the schema only. A Parquet file with 1 row instead of `num_rows`, and a null target, is returned without an error.                                                                                                                              | Same checks   | **[verified]** |
| B3  | `show_summary` raises `polars` `DuplicateError` when a classification target is named `count` (`value_counts` adds a column of that name).                                                                                                                    | Clear errors  | **[verified]** |
| B4  | A dataset class without `license` downloads and saves its data, `is_downloaded` is `True`, then every `load` raises `AttributeError`.                                                                                                                         | Early errors  | **[verified]** |
| B5  | A user's `BaseDataset` cannot be used with `fetch_dataset` (`name must be one of ...`) or `list_datasets`. `make_overview([cls])` raises `target must be one of []` when the class declares no `schema`, which `BaseDataset` allows.                          | Extensible    | **[verified]** |
| B6  | `CompasDataset.metadata.column_types["age"] = "ordinal"` succeeds and changes every later load of the process.                                                                                                                                                | Immutable     | **[verified]** |
| B7  | The `.env` file is read by a hand-written parser of about 30 lines, which differs from the usual `.env` format: `XAI_DATA_DIR="/a` (quote not closed) gives the directory `"/a`, without a warning.                                                           | Clear errors  | **[verified]** |
| B8  | The user guide says that two `RawData` are equal if their targets, licenses and frames are equal; the metadata is compared too. A sentence about the `sklearn` extra is in the middle of the description of `RawData`, without saying which datasets need it. | Documentation | **[verified]** |

### 3.2 Design

| #   | Finding                                                                                                                                                                                                                                                                                                                                 | Status         |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| D-A | **A column is declared in up to four places.** COMPAS uses `SCHEMA`, `CATEGORIES`, `DATE_COLUMNS`, `DATETIME_COLUMNS`, three tuples of types, four more tuples of roles, a helper that inverts the roles and a `map(str, ...)` for the type checker: about 200 lines. `sex` is written four times. Integration tests check consistency. | **[reading]**  |
| D-B | **The same facts are spread over six class attributes** (`name`, `license`, `target_names`, `schema`, `num_rows`, `metadata`), and `Metadata` mixes the description of the columns with the provenance (`name`, `source`, `version`), which `load` fills with `replace`.                                                                | **[reading]**  |
| D-C | **The list of datasets is written three times**: `registry._FETCHERS`, `overview.DATASET_CLASSES` and `datasets.__all__`.                                                                                                                                                                                                               | **[reading]**  |
| D-D | **Each dataset has a class and a `fetch_*` function** that only builds the class and calls `fetch`: about 45 lines each, mostly a repeated docstring.                                                                                                                                                                                   | **[reading]**  |
| D-E | **The second source of FICO HELOC costs three private hooks** (`_cache_filename`, `_remote_files`, `_data_source`), `openml.py` (105 lines, used by nothing else), a float-to-integer check, and an option that forces `**kwargs` in `fetch_dataset`. Both sources give the same frame (**[verified]**).                                | **[reading]**  |
| D-F | **The extension point is private.** A subclass implements `_read`, and overrides `_` methods.                                                                                                                                                                                                                                           | **[reading]**  |
| D-G | **`RawData` has 12 column views** (`column_types`, `column_roles`, `feature_types`, `target_types`, five `*_features`, `missing_values`, `positive_classes`, `tasks`) and `columns_with_role`. The recipe of the guide to leave out the leaks and sensitive columns still needs three lines.                                            | **[reading]**  |
| D-H | **The overview builds a `RawData` on an empty frame** to compute the types and tasks of a class, because they cannot be read from the declarations.                                                                                                                                                                                     | **[reading]**  |
| D-I | `make_summary` takes six arguments that all come from one `RawData`.                                                                                                                                                                                                                                                                    | **[reading]**  |
| D-J | **The data is stored twice**: the downloaded CSV file and the Parquet file. For Credit Card Fraud, the CSV takes 151 MB and the Parquet file 62 MB; for COMPAS, 2.5 MB and 0.5 MB. Keeping the CSV needs a second path to build the Parquet file when `download=False`.                                                                 | **[verified]** |

What is already right and must not regress: raw values; the Parquet cache; SHA-256 checks, retries
and atomic writes of `download_file`; the checks before saving; declared types, tasks, roles and missing codes; `replace_missing_values` returning a new
frame; a `repr` of `RawData` that shows no value; lazy import of scikit-learn; the license notices.

## 4. Target design

```text
fetch_dataset(name)  -->  registry: name -> class
                              |
                              v
                 BaseDataset   info (DatasetInfo, Column...), files, read(paths)
                              |   download to a temporary directory -> read -> check -> Parquet
                              |   load     -> Parquet -> check
                              v
                 RawData(frame, info)  -->  replace_missing_values, make_summary
```

### 4.1 Declarations (`datasets/info.py`)

`ColumnType`, `ColumnRole` and `TaskType` keep their values. `Metadata` is replaced by:

```python
@dataclass(frozen=True)
class Column:
    dtype: pl.DataType | type[pl.DataType] | None = None
    type: ColumnType = ColumnType.UNKNOWN
    roles: tuple[ColumnRole, ...] = ()
    levels: tuple[Any, ...] | None = None  # only when the dtype is not a pl.Enum
    positive_class: Any = None
    missing_codes: tuple[Any, ...] = ()


@dataclass(frozen=True, kw_only=True)
class DatasetInfo:
    license: str
    name: str | None = None
    targets: tuple[str, ...] = ()
    columns: Mapping[str, Column] = field(default_factory=dict)  # name -> column, in order
    num_rows: int | None = None
    source: str | None = None  # None: the URLs of the files
    version: int = 1  # of the frame that xaidata builds
```

A dataset then reads as a table, one line per column:

```python
info = DatasetInfo(
    name="compas",
    version=3,
    license="No license declared by ProPublica (https://github.com/propublica/compas-analysis).",
    targets=("two_year_recid",),
    num_rows=7214,
    columns={
        "id": Column(pl.Int64, roles=("identifier",)),
        "sex": Column(pl.Enum(["Female", "Male"]), "categorical", roles=("sensitive",)),
        "age": Column(pl.Int64, "numerical", roles=("sensitive",)),
        ...
    },
)
```

- A column is found by its name, `info.columns["age"]`, and the columns are iterated with
  `info.columns.items()`. The name is the key only, so `Column` has no `name`. The order of the
  mapping is the order of the schema.
- `DatasetInfo` copies the mapping into a `FrozenDict`, a `collections.abc.Mapping` of about 15
  lines in `utils/mapping.py`. A `dict` would stay editable (B6), and `types.MappingProxyType` breaks
  `pickle`, `copy.deepcopy` and `dataclasses.asdict` (**[verified]**). The equality of two mappings
  ignores the order; the order of the frames is still compared by `RawData`.
- A key repeated in a `dict` literal silently keeps the last value. `ruff` reports it (`F601`,
  **[verified]**) for the built-in datasets.
- `levels` and `positive_class` are checked by `Column` (at least two different levels; the positive
  class is one of them), with `coola.validation` where it has a check.
- `DatasetInfo` checks that the targets are not repeated, that the
  targets are declared columns when `columns` is not empty, that a categorical target does not have
  a single level and that a target with a positive class has two.
- A column is a feature if it is not a target and has no `identifier`, `date` or `text` role. Its
  `type` is then meaningful; the built-in datasets have no `unknown` feature (tested).
- The levels of a `pl.Enum` column are its categories, so they are written once.

### 4.2 `RawData`

```python
raw.frame  # pl.DataFrame
raw.info  # DatasetInfo
raw.license, raw.target_names  # shortcuts, the two most used
raw.columns  # name -> Column for each column of the frame, in its order; undeclared ones are unknown
raw.tasks  # {"two_year_recid": TaskType.BINARY_CLASSIFICATION}
raw.feature_names(*, types=None, exclude_roles=())
```

```python
raw.feature_names(exclude_roles=("leakage", "sensitive"))
raw.frame.select(raw.feature_names(types=("ordinal",)))
```

`feature_names` replaces `feature_types`, the five `*_features` properties and the recipe of the
guide. `raw.columns` replaces `column_types`, `column_roles`, `target_types`, `positive_classes`,
`missing_values` and `columns_with_role`, for example
`[name for name, c in raw.columns.items() if "sensitive" in c.roles]`.

`RawData(frame, info)` checks that the declared columns and the targets are columns of the frame.
A user writes `RawData(frame, DatasetInfo(license="CC0 1.0", targets=("y",)))`. Equality (frame
and info), the unhashable object and the `repr` without values stay as today.

### 4.3 `BaseDataset`

```python
class BaseDataset(ABC):
    info: ClassVar[DatasetInfo]
    files: ClassVar[tuple[RemoteFile, ...]] = ()

    def __init__(self, *, data_dir: Path | str | None = None) -> None: ...
    @property
    def cache_path(self) -> Path: ...
    def is_downloaded(self) -> bool: ...
    def download(self, *, force: bool = False, progress: bool = True) -> None: ...
    def load(self) -> RawData: ...
    def fetch(self, *, download: bool = True, progress: bool = True) -> RawData: ...

    @abstractmethod
    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame: ...
```

- `read` is public: it is the extension point. It receives the paths of the downloaded files,
  which are deleted after it returns.
- `download` fetches the files into a temporary directory of the dataset, calls `read`, checks the
  frame and writes the Parquet file, the only file that stays. The sources publish CSV files, so
  they are still read as CSV once. Every dataset then behaves as California Housing does today.
- `fetch(download=False)` is `load`: there are no local files to build from.
- A dataset needs a `name` and `columns`, each with a `dtype`, in its `info`; `__init__` raises
  otherwise, before any download (B4). `license` is a required field of `DatasetInfo`. Today
  `schema` is optional for a user's class: it is no longer.
- `download` and `load` call the same check (B2). Counting the nulls of the targets costs little.
- No hook remains: no option of a current dataset changes the files, the cache name or the source.
  A future dataset with options adds what it needs then.

### 4.4 Registry

One registry, a `coola.registry.Registry[str, type[BaseDataset]]` with the four built-in classes:

```python
fetch_dataset(name, *, data_dir=None, download=True, progress=True) -> RawData
list_datasets() -> tuple[str, ...]
get_dataset_class(name) -> type[BaseDataset]
register_dataset(cls, *, exist_ok=False) -> None  # key: cls.info.name
```

`show_overview` reads the registry and the `info` of each class: no empty frame (D-H), and a
registered user dataset appears in it. The `fetch_*` functions are removed (decision D1): a dataset
by name is `fetch_dataset("compas")`, a typed object is `CompasDataset(data_dir=...).fetch()`.

### 4.5 Reading CSV files (`utils/csv.py`)

```python
read_csv(path, schema) -> pl.DataFrame
```

Integer and float columns are parsed by the reader; the other ones are read as strings then cast, a
`pl.Date` from `%Y-%m-%d` and a `pl.Datetime` from `%Y-%m-%d %H:%M:%S`. COMPAS and Credit Card
Fraud become a one-line `read`, FICO HELOC a `read` and a `sort`. A source with another date format
or with `null_values` adds the argument when it arrives. It takes a schema, not `Column` objects, so
`utils` stays below `datasets`.

### 4.6 The `.env` file

The `.env` file stays supported. `python-dotenv` parses it instead of `_read_env_file_value`, and it
is an optional dependency:

```toml
[project.optional-dependencies]
dotenv = ["python-dotenv>=1.2,<2.0"]
sklearn = ["scikit-learn>=1.8,<2.0"]
```

It is managed as `coola` manages its optional dependencies, and as `xaidata` already does for
scikit-learn: `utils/imports.py` gets `is_dotenv_available` (`availability_cache` and
`module_available`) and `check_dotenv` (`raise_package_missing_error("dotenv",
install="xaidata[dotenv]")`), and the library is imported where it is used.

```python
def _read_env_file_value(path: Path, name: str) -> str | None:
    if not path.is_file():
        return None
    if not is_dotenv_available():
        if name.encode() in path.read_bytes():
            check_dotenv()  # raises MissingPackageError
        return None
    dotenv = importlib.import_module("dotenv")
    return dotenv.dotenv_values(path, interpolate=False, encoding="utf-8-sig").get(name)


def get_data_dir(data_dir: Path | str | None = None) -> Path:
    if data_dir is None:
        data_dir = (
            os.environ.get("XAI_DATA_DIR")
            or _read_env_file_value(Path(".env"), "XAI_DATA_DIR")
            or "~/.cache/xaidata/datasets"
        )
    return sanitize_path(data_dir)
```

Without the extra:

| Current directory and environment       | Result                                                          |
| --------------------------------------- | --------------------------------------------------------------- |
| `data_dir` or `XAI_DATA_DIR` is set     | used; `.env` is not opened                                      |
| no `.env` file                          | the default directory                                           |
| a `.env` file without `XAI_DATA_DIR`    | the default directory: the `.env` of another tool is no problem |
| a `.env` file that names `XAI_DATA_DIR` | `MissingPackageError`, which says to install `xaidata[dotenv]`  |

The last case avoids downloading to the default directory without a word when the user asked for
another one. The test is a search of the name in the file, so a commented line also raises.

`coola` also guards some imports at the top of a module (`if is_..._available()`, with a fallback
module). This is not used here: `CLAUDE.md` and `tests/package/checks.py` require that importing
`xaidata` imports no optional library.

| Choice of the call                 | Reason                                                                                                                                                                                      |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dotenv_values`, not `load_dotenv` | `load_dotenv` writes every variable of the file, secrets included, into `os.environ` of the user's process. A library should not. `dotenv_values` only returns them.                        |
| The path `.env` is given           | Without a path, `dotenv_values` calls `find_dotenv`, which searches from the directory of the calling file (the installed package) and its parents, not from the current directory.         |
| `interpolate=False`                | With interpolation, `${TYPO}/data` becomes `/data`, and `'${HOME}/d'` is expanded although quoted. Without it, the value is literal as today, and `~` is still expanded by `sanitize_path`. |
| `encoding="utf-8-sig"`             | A file with a byte order mark is read, as today.                                                                                                                                            |

These four choices were checked with `python-dotenv` 1.2.5 (**[verified]**, the second one from its
source). A missing `.env`, or a `.env` directory (a common name of a virtual environment), gives no
value, as today.

Behaviour that changes compared with the current parser (**[verified]**):

- A line that cannot be parsed, such as an unclosed quote, logs a warning and is ignored.
- `XAI_DATA_DIR=#c` gives the directory `#c` instead of no value.
- Escapes in double quotes are decoded: `"a\tb"` contains a tab. Unquoted Windows paths are kept.

Only `XAI_DATA_DIR` is read. A user who wants the other variables of the file in the environment
(proxies, ...) calls `dotenv.load_dotenv()` in their script; the environment
variable then has its usual priority.

### 4.7 Progress bar

`rich`, already a core dependency, shows one bar per downloaded file:

```text
creditcard.csv ━━━━━━━━━━━━━━━╸━━━━━━━━━━━━━━━━  73.4/150.8 MB  12.1 MB/s  0:00:06
```

```python
def download_file(url, path, *, sha256, timeout=60.0, retries=2, delay=1.0,
                  console: Console | None = None) -> None: ...  # None: no progress bar

download(*, force=False, progress=True)
fetch(*, download=True, progress=True)
fetch_dataset(name, *, data_dir=None, download=True, progress=True)
```

`download_file` builds the bar, and `_copy_url` replaces `shutil.copyfileobj` with a loop that reads
chunks and advances it:

```python
columns = (
    TextColumn("{task.description}"),
    BarColumn(),
    DownloadColumn(),
    TransferSpeedColumn(),
    TimeRemainingColumn(),
)
disable = console is None or not console.is_interactive
with Progress(*columns, console=console, disable=disable) as progress:
    task = progress.add_task(path.name, total=None)
    ...  # each attempt: progress.reset(task, total=content_length), then advance per chunk
```

- The datasets pass `Console(stderr=True)` when `progress` is `True`, so the standard output of a
  script is unchanged.
- The bar is disabled when the console is not interactive (a pipe, a file, CI): nothing is written
  (**[verified]**, `rich` 15.0.0). `TTY_INTERACTIVE=0` also disables it.
- Without a `Content-Length`, the bar pulses and shows the downloaded size (**[verified]**).
- A retry restarts the same bar. The truncation and SHA-256 checks do not change.
- A download inside a live display of the user does not raise (**[verified]**).
- A dataset without `files` (California Housing) is downloaded by its library, which reports no
  size: `BaseDataset` shows a spinner with the name of the dataset around `read`, with the same
  rule to disable it.
- In Jupyter, `rich` needs `ipywidgets` for a live display and warns without it (**[reading]** of
  `rich/live.py`). It is not added as a dependency.

### 4.8 Layout

```text
src/xaidata/
    datasets/
        info.py        ColumnType, ColumnRole, TaskType, Column, DatasetInfo
        raw.py         RawData
        base.py        BaseDataset, RemoteFile, get_data_dir
        registry.py    fetch_dataset, list_datasets, get_dataset_class, register_dataset
        missing.py     replace_missing_values
        display.py     make_summary(raw), make_overview(infos), show_overview
        california.py  compas.py  credit.py  fico.py
    utils/
        csv.py  download.py  imports.py  mapping.py
```

`metadata.py`, `openml.py`, `summary.py` and `overview.py` disappear. The import layering
(`datasets` above `utils`) does not change.

## 5. Public API after the change

| Today                                                    | Target                                                 |
| -------------------------------------------------------- | ------------------------------------------------------ |
| `fetch_dataset(name, **kwargs)`                          | `fetch_dataset(name, *, data_dir, download, progress)` |
| `fetch_compas`, `fetch_fico_heloc`, ... (4)              | removed                                                |
| `FicoHelocDataset(source=...)`                           | removed, one source                                    |
| `Metadata`                                               | `DatasetInfo`, `Column`                                |
| `RawData(frame, target_names, license, metadata)`        | `RawData(frame, info)`                                 |
| `raw.metadata`                                           | `raw.info`                                             |
| `raw.*_features`, `raw.*_types`, `raw.columns_with_role` | `raw.feature_names(...)`, `raw.columns`                |
| `BaseDataset.name`, `.license`, `.schema`, ...           | `BaseDataset.info`                                     |
| `BaseDataset._read`                                      | `BaseDataset.read`                                     |
| none                                                     | `register_dataset`, `get_dataset_class`                |

Unchanged: `RemoteFile`, `get_data_dir` (same precedence, see section 4.6), `list_datasets`,
`replace_missing_values`, `show_overview`, `raw.show_summary`, `download`, `load`, `fetch`,
`is_downloaded`, `download_file`. With D6, `fetch(download=False)` no longer builds the Parquet
file from local files. `download`, `fetch` and `download_file` gain the argument of section 4.7.

## 6. Evidence: a prototype

A throw-away script built a `Column` table for each of the four datasets from their current
declarations, and read their files with one generic `read_csv`. **[verified]**

| Check                                                             | Result                 |
| ----------------------------------------------------------------- | ---------------------- |
| Columns built per dataset                                         | 9, 53, 31, 24          |
| Schema derived from the columns equals `cls.schema`               | yes, the four datasets |
| Generic reader, COMPAS (7214 x 53) equals the current frame       | yes, values and types  |
| Generic reader, Credit Card Fraud (284807 x 31)                   | yes                    |
| Generic reader plus the sort, FICO HELOC from GitHub (10459 x 24) | yes                    |
| FICO HELOC from OpenML equals the one from GitHub                 | yes                    |

The prototype used a tuple of columns with their names; the mapping holds the same facts. A separate
probe checked that a read-only mapping in a frozen dataclass works with `pickle`, `deepcopy` and
`asdict`.

The prototype does not cover the new `RawData`, `BaseDataset` and registry: their risk is in the
amount of code and tests to rewrite, not in feasibility.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked where a step needs the previous one (`CLAUDE.md`).
Every step keeps the package releasable.

Pull requests, in the order of the stack: step 1 #38, step 2 #39, step 3 #40, step 8 #41 (done
before step 4), step 4 #42, step 5 #43, step 6 #44, step 7 #45, step 9 #46. They follow the
recommended option of each decision of section 9. Two differences with section 4: `show_overview` is
in `registry.py`, because in `display.py` it closes an import cycle, and `DatasetInfo` has a
`schema` property.

| Step | Change                                                                                                                                                                                                                 | Findings                   | Breaking |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | -------- |
| 1    | **Fixes.** `load` runs the checks of `download`; `show_summary` works with a target named `count`; correct the two sentences of the guide. A regression test for each.                                                 | B2, B3, B8                 | no       |
| 2    | **One source for FICO HELOC** (decision D2). Delete `openml.py`, `_check_integers` and the three hooks.                                                                                                                | B1, D-E                    | yes      |
| 3    | **Registry of classes.** `register_dataset`, `get_dataset_class`; remove the `fetch_*` functions, `DATASET_CLASSES` and `**kwargs`. Update the license rule of `CLAUDE.md` (module and class only).                    | B5, D-C, D-D               | yes      |
| 4    | **`Column` and `DatasetInfo`.** Add `FrozenDict`. Port the four datasets, `RawData(frame, info)`, `raw.columns`, `feature_names`, `BaseDataset.info` and `read`. The frames do not change, so no cache `version` does. | B4, B6, D-A, D-B, D-F, D-G | yes      |
| 5    | **`utils.csv.read_csv`**, used by the three CSV datasets.                                                                                                                                                              | D-A                        | no       |
| 6    | **`display.py`**: merge the summary and the overview, `make_summary(raw)`, `make_overview(infos)`.                                                                                                                     | D-H, D-I                   | yes      |
| 7    | **`python-dotenv`** (section 4.6): add the `dotenv` extra, `is_dotenv_available` and `check_dotenv`; add it to `EXTRAS` in `tests/package/checks.py`; replace the parser; document the extra in the user guide.        | B7                         | yes      |
| 8    | **Parquet only** (decision D6): download to a temporary directory, delete `_is_valid` and the local build of `fetch(download=False)`. Can be done before step 4.                                                       | D-J                        | yes      |
| 9    | **Progress bar** (section 4.7): `console` in `download_file`, `progress` in `download`, `fetch` and `fetch_dataset`.                                                                                                   | none                       | no       |

Each step updates the user guide, the reference pages and the docstrings of what it changes.
Step 4 is the largest: it changes `base.py`, the four datasets and their tests at once, because
they share the class attributes.

Expected effect on the size (estimates): step 2 removes about 150 lines, step 3 about 180 lines of
`fetch_*` functions, step 4 about 100 lines of views and COMPAS tuples. The criteria are the
properties of section 1, not the line count.

## 8. Tests and gates

The conventions of `CLAUDE.md` apply (unit tests mirroring the source tree, one behaviour per test,
literal expected values, a regression test for every fix, 100% coverage, no local imports).

- **Same data.** Before step 2 and after steps 4 and 5, the tests of the real downloads
  (`inv test.downloads`) pass, and the four frames are equal to the ones of `a44809e`. This is the
  gate of the data constraint, run by hand in the pull request, since CI does not download.
- **Parquet only**: after `download` and after a failed `download` (wrong digest, wrong data), the
  directory of the dataset holds no file of the source; `download=False` without a Parquet file
  raises, without using the network.
- **`FrozenDict`**: lookup, order, no assignment, a copy of the input, `pickle` and `deepcopy`.
- **`.env`**: the argument, then the environment variable, then the file, then the default; an empty
  value falls through; `os.environ` is unchanged after `get_data_dir`; no parent directory is read;
  `${VAR}` stays literal. The four cases without the extra, with `is_dotenv_available` patched; the
  tests of `is_dotenv_available` and `check_dotenv`; a `dotenv_available` marker in
  `tests/conftest.py`. One integration test with a real file and no patching.
- **Progress bar**: with a `Console` on a `StringIO`, forced interactive, the file name and the size
  are written; a console that is not interactive, and `console=None`, write nothing; a response
  without `Content-Length`; a retry; `progress=False` reaches `download_file` as `None`. One
  integration test downloads a `file://` URL with a real console.
- **Declarations**: for every registered built-in class, one parametrised integration test each for:
  the license notice; no `unknown` feature; no `leakage` target; a task for every target;
  `info.num_rows` is set; `info` can be pickled.
- **Same checks**: `download` and `load` reject the same frames (wrong columns, type, number of
  rows, no row, null target), parametrised over both.
- **Extension**: a dataset defined in a test, registered, is downloaded from a `file://` URL with
  `fetch_dataset`, listed and shown in the overview, without patching. The test restores the
  registry.
- **`feature_names`**: the whole tuple against a literal for each filter and their combination, the
  order of the columns, an unknown type or role, empty results.
- **`read_csv`**: each dtype, leading zeros kept, a wrong date format and an unknown category raise.
- **Plain install**: `tests/package/checks.py` already checks the lazy imports.

## 9. Decisions for the maintainers

Some reverse earlier decisions of [`datasets.md`](datasets.md) and
[`raw_data_loading.md`](raw_data_loading.md), so they need an explicit yes.

**D1. Remove the `fetch_*` functions?** _Recommended: yes._ They were kept for typed options of one
dataset (`datasets.md`, section 2). With one source for FICO no dataset has an option, so
`fetch_compas(...)` adds nothing to `fetch_dataset("compas", ...)`. Cost: every user script
changes, and a future dataset with an option uses its class. Alternative: keep them; then they stay
a fourth place to edit for each new dataset.

**D2. Which source for FICO HELOC?** _Recommended: GitHub, pinned by commit and SHA-256._ It is
exactly one known file, and needs no scikit-learn (B1). Risk: it is the repository of one account,
which can disappear; OpenML is a more durable host, but needs scikit-learn and is not pinned by
`xaidata`. This reverses "libraries first" (section 7) and "keep both" (section 7.3). Alternative:
keep both and only make GitHub the default, which fixes B1 and keeps D-E.
`openml.py` comes back with the first dataset that needs it.

**D3. What happens to a `.env` file without the `dotenv` extra?** _Recommended: raise only if the
file names `XAI_DATA_DIR`_ (section 4.6). Alternatives: ignore the file, simpler, but the data then
goes to the default directory without a word; raise for any `.env` file, which breaks a plain
install in every project that has one.

**D4. Rename `RawData`?** _Recommended: no._ The name says that nothing was preprocessed, and a
rename brings no behaviour.

**D5. Declarations in Python, or in data files (TOML, YAML)?** _Recommended: Python._ The type
checker and the constructors check them, and no parser is needed.

**D6. Keep only the Parquet file?** _Recommended: yes._ One file and one format per dataset, and
less code. Costs: a new cache `version` or a damaged Parquet file needs the network again, and
`download=False` cannot build from a CSV file that is on the disk, which reverses decision 7 of
`raw_data_loading.md` (#29). A CSV file already on a disk is left there, unused.

**D7. Show the progress bar by default?** _Recommended: yes._ It appears only in an interactive
session, where a 150 MB download without any output looks stuck. Alternative: `progress=False` by
default, which nobody discovers.

## 10. Not covered

- **New datasets** (Adult, Bike Sharing, MIMIC-II, ...). The `README` names Bike Sharing and Adult,
  which are not available: the sentence should list the available ones. New datasets come after
  step 4, so each is written once.
- **Splits, encodings and tensors**: out of the package, as decided.
- **Several target choices** for one dataset (FICO as a regression on `ExternalRiskEstimate`): the
  roles depend on the chosen target, and `info.targets` holds one choice. A user can build another
  `RawData` with another `DatasetInfo`. Revisit with the first reproduction that needs it.
- **Several URLs per file.**
- **A progress bar for the reading and the conversion** of a file: they are short.
