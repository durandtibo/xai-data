# Checking a dataset

`check` says whether the data is the one that the dataset declares. It reads the Parquet file, so the
dataset has to be downloaded, and it downloads and writes nothing. `format_check_report` gives one
line per check, with a `✓` if it passed and a `✗` otherwise:

```pycon
>>> from xaidata.datasets import get_dataset_class
>>> from xaidata.display import format_check_report
>>> report = get_dataset_class("fico_heloc")().check()  # doctest: +SKIP
>>> print(format_check_report(report))  # doctest: +SKIP
>>> report.passed  # doctest: +SKIP
True

```

With [`rich`](https://github.com/Textualize/rich) installed (`pip install xaidata[rich]`),
`print_check_report` shows the same report in colors:

```pycon
>>> from xaidata.display import print_check_report
>>> print_check_report(report)  # doctest: +SKIP

```

A dataset that is not downloaded raises a `RuntimeError`, but data that does not pass raises
nothing: the report says what failed. A file that cannot be read gives a report with the failed
check `readable file` only. A damaged file can make `polars` print a panic message on the standard
error, and some corrupted files abort the process, which Python cannot catch. `report.results` has the `name`, `passed` and `detail` of each check, and
`report.raise_if_failed()` raises an error that names every failed check.

| Check         | Passes if                                                                              |
| ------------- | -------------------------------------------------------------------------------------- |
| readable file | the Parquet file can be read (only for the `check` and `load` of a dataset)            |
| rows          | there is at least one row, and `info.num_rows` rows if it is declared                  |
| columns       | the names, types and order of the columns are the ones of `info.schema`                |
| targets       | each target is present, without null and without `NaN`                                 |
| levels        | each column with `levels` is present, with no value outside them and the missing codes |

`raw.check()` runs the same checks, except `readable file`, on a frame that is already in memory,
for example after a change in place. A `RawData` verifies the names and types of the columns when it
is created, but not the number of rows, the targets or the levels, which `check` reports:

```pycon
>>> import polars as pl
>>> from xaidata.core import Column, DatasetInfo, RawData
>>> info = DatasetInfo(
...     license="CC0 1.0", name="toy", columns={"label": Column(pl.Int64, "categorical", levels=(0, 1))}
... )
>>> raw = RawData(pl.DataFrame({"label": [0, 2]}), info)
>>> report = raw.check()
>>> report.passed
False
>>> [result.detail for result in report.results if not result.passed]
['label: 1 values outside the levels (0, 1)']

```

`xaidata.core.check_frame` runs them on any `pl.DataFrame`, such as one that is not yet in a
`RawData`, against a `DatasetInfo`:

```pycon
>>> from xaidata.core import check_frame
>>> check_frame(pl.DataFrame({"label": [0, 1]}), info).passed
True

```

## Loading a damaged or changed file

If the Parquet
file of a dataset cannot be read (damaged, without permission, ...), or does not pass the checks
above, loading it raises a `RuntimeError` that names what failed. `force=True`, in `download`,
`fetch` or `fetch_dataset`, downloads the data and builds the file again. Nothing is built again
without it, and it cannot be used with `download=False`:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc", force=True)  # doctest: +SKIP

```

Each dataset declares its columns and their types (`info.columns`), and the datasets of `xaidata`
their number of rows (`info.num_rows`). `download` does not save data that does not match them, that
has no row, that has a null or a `NaN` in a target or that has, in a column with `levels`, a value
that is not a level, a null or a code of a missing value, so a change of a source is reported
instead of being loaded. `load` reads the Parquet file and runs the same checks, the same way as
`check`, so it refuses exactly what `check` reports as failed. Every check runs, and the
error names each one that failed, with names, types and counts but no value of the data. The
categories of an enum can be values of the data, so the errors of `xaidata` count them instead of
showing them. The errors of `polars` quote values, so `download` replaces an error of `polars` in
`read` by a `RuntimeError` that gives its class only: call `read` on the files to see the message.
