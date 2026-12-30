# Properties

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, in a canonical column and row order, with what is declared about its
columns. These are the properties that the package is designed to keep. The
[datasets guide](datasets.md) lists the datasets.

## Safe by default

| Property        | Statement                                                                                                                                                                     | Enforced by                   |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly, with a `bool` that is a `bool`. | the defaults of each function |

It has three deliberate exceptions, where another property wins:

- **Sensitive columns are features** (`sex`, `race` and `age` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased (the first 1000 rows of
  California Housing have the lowest `AveBedrms`). A default shuffle would need a hidden seed.
  `shuffle_rows` and `split_frame` shuffle them, reproducibly when a seed is given.
- **Codes of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC look like numbers),
  because the values are the ones of the source. `replace_missing_values` replaces them.

`format_summary` is an explicit request to describe the data: it gives ranges, means and target counts, so
it is not covered by this property. It is kept wherever you send it.

## The data

| Property              | Statement                                                                                                        | Enforced by                     |
| --------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.       | `read`, the pinned fingerprints |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns. The order of the source is not kept. | `RawData`                       |
| Reproducible shuffle  | The same data and seed give the same order. Without a seed, the order is random. Two seeds are never silently the same seed. | `shuffle_rows`                  |
| One name, one frame   | A dataset name and version give one frame. No option of a dataset changes it: a variant is another dataset.      | cache name, `BaseDataset`       |
| Pinned                | Every downloaded file, of the package, of a user's dataset or of a test, is checked against a SHA-256 digest.    | `RemoteFile`, `download_file`   |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.             | `tests/downloads/`              |

## The declarations

| Property                | Statement                                                                                                               | Enforced by                                      |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Declared, not guessed   | Names, types of `polars`, column types, roles, levels, positive classes and missing codes are written in the code.      | `Column`, `DatasetInfo`                          |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                               | `Column`                                         |
| Typed columns           | Every column has a type, unless it is an `identifier`, a `date` or a `text`, and every target has a task.               | `DatasetInfo`                                    |
| Closed vocabularies     | Every `categorical` or `ordinal` column that is not `redundant` has its levels, so an encoding needs no data.           | `DatasetInfo`                                    |
| Ordered levels          | The levels of an `ordinal` column are written from the lowest to the highest. It cannot be checked.    | `Column`, documented                             |
| Stated positive class   | Every binary target has a positive class, so the sign of an explanation is known.                                        | `DatasetInfo`                                    |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it is computed by one implementation.         | `Column`, `DatasetInfo`                          |
| Consistent declarations | A declaration that is contradictory or of the wrong type raises when it is created. It is never silently reinterpreted. | `Column`, `DatasetInfo`, `RemoteFile`, `RawData` |
| Safe features           | No default feature leaks the target, is constant, or is a copy or a function of one other default feature.              | `feature_names`, a download test                 |
| Honest about licenses   | `license` states only what the source declares, and every display of it gives the page of the source when it is declared. | `DatasetInfo`, the displays                      |
| Stated order            | The targets and their tasks are in the declared order of `targets`; the other columns are sorted by name.              | `DatasetInfo`                                    |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                                  | dataclasses, `FrozenDict`                        |
| Described when known    | A column has the description that a cited source gives. It is never guessed, and it agrees with the rest of the text.   | `Column`, the dataset rules                      |

## Verification and errors

| Property                 | Statement                                                                                                    | Enforced by                      |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ | -------------------------------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                               | one method that reads and checks |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.              | the same method                  |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                    | `check_frame`                    |
| No value shown           | A report, a `repr` and an error raised by `xaidata` give names, types and counts, never a value of the data. | `describe_dtype`, `download`     |
| Actionable errors        | A wrong argument raises a `TypeError` or a `ValueError` that names it and says what to give, never an error from inside. | all public functions             |

## The displays

| Property       | Statement                                                                                  | Enforced by               |
| -------------- | ------------------------------------------------------------------------------------------ | ------------------------- |
| Two forms      | Every display has a `format_*` (plain text) and a `print_*` (`rich`).                      | `xaidata.display`         |
| Same content   | Both forms of a display show the same values and notes. Only the layout and colors differ. | one description, `Report` |
| One way to select | A display of several datasets takes their names. A display of one takes the object that it shows. | `xaidata.display` |
| Honest statistics | A statistic of a column never counts a code of a missing value as a value. | `make_summary_report` |
| Complete overview | The overview shows everything that is declared about each column.                                                      | `make_overview_report`    |
| Readable       | A long text does not widen a table of plain text. | `Table.below` |
| No side effect | `format_*` returns a `str` and writes and logs nothing. A display downloads nothing.       | `xaidata.display`         |

## The disk, the network and the installation

| Property               | Statement                                                                                           | Enforced by                                 |
| ---------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.   | `get_data_dir`, `DatasetInfo`, `RemoteFile` |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it. | `BaseDataset`                               |
| No partial file        | The Parquet file is moved in place once complete and checked.                                       | `BaseDataset`                               |
| One file               | After a download, the directory of a dataset has gained one Parquet file and nothing else.          | `BaseDataset`                               |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.               | `download_file`, `BaseDataset`              |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                       | `get_data_dir`                              |
| Light                  | Only `xaidata.display` imports an optional library, and a plain install loads every dataset.        | lazy imports, package checks                |
| Discoverable           | What is needed to load, describe, check and split a dataset is exported by `datasets`, `core` and `display`. | the exports                                 |
| Extensible             | A new dataset is one class with `info`, `files` and `read`. It gets the checks and displays for free. | `BaseDataset`, the registry                 |
| Shared reading         | A delimited file is read by one function. A `read` has only what is particular to its source.       | `xaidata.utils.csv.read_csv`                |
| Documented once        | A fact of the documentation is written in one place, and a table of datasets gives what they declare. | the guides, an integration test             |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                            | import-linter                               |

## Not guaranteed

- **The correctness of the declarations.** Types and roles, including `leakage`, are a judgement.
- **The values of a file on the disk.** A changed value that keeps the shape, types, targets and
  levels is not seen. `force=True` builds the file again from the pinned source. Anyone who can write
  in the data directory (or in a `.env` file that is loaded and points to it) chooses what is loaded.
- **That every damaged file is reported.** The Parquet reader of `polars` can abort the process on a
  corrupted file, and Python cannot catch it. Removing the file and fetching again repairs it.
- **That a second source is right.** Two sources can be copies of one wrong file. COMPAS has no
  second source.
- **The availability of a source.** A file that moves or changes makes the download fail.
- **The messages of the code of a dataset.** `read` of a user's dataset raises what it raises, apart
  from the errors of `polars`, which `download` replaces.
- **That a default is fair or fit for a model.** See the exceptions above.
- **Unique rows.** Duplicates of the source are kept, see [Splitting a dataset](raw_data.md#splitting-a-dataset).
- **The immutability of the frame.** `RawData` does not copy it. After a column is added in place,
  `format_summary` raises a `KeyError`, and `raw.check()` reports the change.
- **That a cached file matches the current `read`.** The name of the file comes from `version` and the
  digests of the files of the source, so two classes with the same `name`, `version` and files share
  it, see [Defining a new dataset](custom_datasets.md).
- **The order of the source.** It is not kept.
- **Splits, encodings and tensors.** `split_frame` is a random holdout: the protocol of a paper
  belongs to the experiment.
