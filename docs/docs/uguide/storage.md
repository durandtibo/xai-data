# Files and logs

## Where the files are stored

The files are stored in the data directory, in one subdirectory per dataset, named after it. There
is no default directory: set the argument `data_dir` or the environment variable `XAI_DATA_DIR`.
Neither can be empty: the current directory is written `"."`.
Otherwise, loading a dataset raises a `ValueError`. The argument has the priority over the
environment variable. The examples of the guide that give no `data_dir` expect `XAI_DATA_DIR` to be
defined.

No `.env` file is read automatically. To define `XAI_DATA_DIR` in a `.env` file:

```text
XAI_DATA_DIR=~/data/xaidata
```

install [`python-dotenv`](https://pypi.org/project/python-dotenv/), which `xaidata` does not depend
on (in a clone of the repository, the `dev` dependency group installs it), and load the file before
the datasets:

```pycon
>>> from dotenv import load_dotenv
>>> load_dotenv(".env")  # doctest: +SKIP

```

It loads all the variables of the file in the environment. A variable that is already in the
environment is kept, unless `override=True`. Give the path: without it, `load_dotenv` does not
necessarily read the file of the current working directory.

## The status of the datasets

`print_status` shows, for each dataset, if it is downloaded, the modification time of its Parquet file
(in UTC), which is when the download was completed, the version and the size of this file and its
path. It needs
[`rich`](https://github.com/Textualize/rich); `format_status` returns the same information as plain
text:

```pycon
>>> from xaidata.display import format_status, print_status
>>> print_status()  # doctest: +SKIP
>>> text = format_status(["compas"], data_dir="~/data/xaidata")  # doctest: +SKIP

```

Nothing is downloaded or read, so a file shown as downloaded can be damaged, see `check`.

## Downloads

`download_datasets` downloads several datasets at once, without loading them. Without names, it
downloads all the registered datasets, including `credit_card_fraud` (about 150 MB). Check the
license and terms of use of each one first.

```pycon
>>> from xaidata.datasets import download_datasets
>>> download_datasets()  # doctest: +SKIP
>>> download_datasets(["compas", "fico_heloc"], data_dir="~/data/xaidata")  # doctest: +SKIP

```

A dataset already on the disk is skipped, unless `force=True`. The first error stops the downloads,
and the datasets saved before it are kept.

A file downloaded from a URL is
checked against its SHA-256 digest, and `download=False` prevents any download. A download that
fails for a temporary reason, such as a timeout or a server error, is tried again twice.

## Logging

`xaidata` reports with the standard `logging` module. At the `INFO` level, it logs:

- the URL and the destination of each download, and the size and duration of the saved file,
- whether a dataset is already in the cache or has to be built, and the path of its Parquet file,
- the reading, checking, saving and loading of the data, with its number of rows and columns.

The displays of `xaidata.display` are not logged: they return a `str`, which can be logged under the
logger of your choice, for example `logger.info("\n%s", format_summary(raw))`.

A failed download attempt that is tried again is logged at the `WARNING` level, so it is shown even
if `logging` is not configured. The `DEBUG` level adds where the data directory comes from, the verified digests, the number of
checks that passed and the registered datasets. The user information and the query of a URL, which
can hold a secret, are not logged.

Nothing else is shown until `logging` is configured, for example with:

```pycon
>>> import logging
>>> logging.basicConfig(level=logging.INFO)

```

## The Parquet file

The directory of a dataset holds its Parquet file, named `data-v{version}-{key}.parquet`, where the
key comes from the SHA-256 digests of the files of the source, so a new file of the source is not
answered by an old Parquet file. `xaidata` deletes no file that an earlier version wrote: the old
Parquet files can be removed by hand. The files of the source are downloaded in a
temporary directory and deleted once converted, so a new version of the Parquet file of a dataset,
or a damaged one, needs the network again.

No other file is written. The modification time of the Parquet file is the download time that
`download_time` and the status display give, so a copy that does not preserve times changes it. An
earlier version of `xaidata` also wrote a JSON file of the same name, which can be removed by hand.
