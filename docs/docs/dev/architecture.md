# Architecture

`xaidata` has four subpackages. Each one uses only the ones below it, which `import-linter` checks
(`lint-imports`):

| Subpackage         | Role                                                                    |
| ------------------ | ----------------------------------------------------------------------- |
| `xaidata.display`  | The displays of the datasets, of their status and of their checks       |
| `xaidata.datasets` | The real-world datasets and the functions to load them by name          |
| `xaidata.core`     | What is needed to define, build and read a dataset. It knows no dataset |
| `xaidata.utils`    | The shared helpers, which know nothing about datasets                   |

## Modules

| Module                  | Contains                                                                                  |
| ----------------------- | ----------------------------------------------------------------------------------------- |
| `core.base`             | `BaseDataset` and `RemoteFile`: download, build, save and load                            |
| `core.info`             | `DatasetInfo`, `Column`, `ColumnType`, `ColumnRole`, `TaskType`                           |
| `core.raw`              | `RawData`, the loaded dataset                                                             |
| `core.check`            | `check_frame` and its report                                                              |
| `core.data_dir`         | `get_data_dir`, the directory of the datasets                                             |
| `core.missing`          | `replace_missing_values`                                                                  |
| `core.split`            | `shuffle_rows` and `split_frame`                                                          |
| `display.report`        | `Report`, `Table` and `Cell`, the description of a display                                |
| `display.stats`         | The values that the displays show, and the builders of the reports                        |
| `display.text`          | The `format_*` functions: the reports in plain text                                       |
| `display.rich`          | The `print_*` functions: the same reports with `rich`, an optional dependency             |
| `datasets.registry`     | The names of the datasets, `get_dataset_info` and `fetch_dataset`                         |
| `datasets.<dataset>`    | One module per dataset: its declaration, its files and its `read`                         |
| `utils.columns`, `rows` | The canonical order of the columns and rows                                               |
| `utils.csv`             | The one reading of a delimited file, on the disk or in memory, with the types of a schema |
| `utils.download`        | The download of a file, with retries and a SHA-256 digest                                 |
| `utils.dtype`           | Exact types, and descriptions of types and schemas without data values                    |
| `utils.mapping`         | `FrozenDict`, a read-only mapping                                                         |
| `utils.table`           | A table in plain text                                                                     |

## Loading a dataset

```text
fetch_dataset(name) -> BaseDataset.fetch
  download: download_file -> read -> sort_columns -> check_frame -> Parquet file
  load:     Parquet file -> check_frame -> RawData
```

- `download` does nothing if the Parquet file exists, unless `force=True`. The files of the source
  are downloaded in a temporary directory, which is deleted afterwards. The Parquet file is moved in
  place only once it is complete and checked.
- `load` and `check` read and check the file the same way, so `load` refuses exactly what `check`
  reports as failed.
- A `DatasetInfo` is enough to build a model: every `categorical` or `ordinal` column that is not
  `redundant` has `levels`, the ones that the source documents, else the observed ones, and every
  binary target has a `positive_class`. It raises otherwise.
- `RawData` sorts the columns and the rows, and refuses a frame whose columns or types are not the
  declared ones.

The properties that this design keeps are listed in
[the properties](../uguide/properties.md).

## Tests

| Directory            | Tests                                                               |
| -------------------- | ------------------------------------------------------------------- |
| `tests/unit/`        | One module each, fast and without network                           |
| `tests/integration/` | Several modules together, without patching                          |
| `tests/downloads/`   | The real sources of the datasets, run weekly (`inv test.downloads`) |
| `tests/package/`     | The checks of the installed package                                 |

To set up a development environment, see the
[contributing guidelines](https://github.com/durandtibo/xai-tabular-data/blob/main/CONTRIBUTING.md).
