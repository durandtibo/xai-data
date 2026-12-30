# Raw data

A dataset is loaded as a `RawData`: the source values, in a `polars` DataFrame (`frame`), and what is
declared about them (`info`, a `DatasetInfo`): its `license`, `targets`, `columns`, `num_rows`,
`name`, `source` and `version`. The name and version say which data a result used. `source` is the
page of the original source, where to check the license. What is declared is read on `raw.info`, and
`raw.target_names` and `raw.feature_names` select columns of `raw.frame`. The frame of a `RawData` is
a `pl.DataFrame`: collect a `LazyFrame` first. Two `RawData` are equal if
their declarations and frames are equal, and the representation of a `RawData` shows no value of the
data.

## Order of the columns and rows

The columns of a `RawData` are sorted by their name, compared by code points: uppercase letters come
before lowercase ones, and `V10` before `V2`. Then the rows are sorted by all the columns, the first
column first, in ascending order with the nulls first and `NaN` after the other numbers; an enum sorts in the order of its categories.
So the same data in any order of columns and rows gives equal objects. The orders of the source are
not kept, and this holds for a `RawData` that you build too: do not rely on the order of the frame
that you give. `xaidata.utils.columns.sort_columns` and `xaidata.utils.rows.sort_rows` sort a frame
in these orders. Select a column by its name, not by its position.

`raw.info.columns` is in the same order of names, and so are the columns of the Parquet file of a
dataset.

:warning: A sorted frame can be ordered by its target, so shuffle it before taking a split or a
batch in order. For example, the rows of California Housing are sorted by `AveBedrms`.

`xaidata.core.shuffle_rows` shuffles the rows of a frame. The `seed` is an optional integer, 0 or more: the same
frame and seed give the same order, and without a seed the order is random. Give a seed for a result
that must be reproduced. It takes a `pl.DataFrame`, such as `raw.frame`, not a `RawData`, and it returns a frame, not a
`RawData`, which would sort it again:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> from xaidata.core import shuffle_rows
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> frame = shuffle_rows(raw.frame, seed=42)  # doctest: +SKIP

```

## Column types and tasks

`raw.info.columns` gives a `Column` for each column of the frame, in its order: its `dtype`, its `type`,
its `roles`, its `levels`, its `positive_class`, its `missing_codes` and its `description`. The `type` is `categorical`,
`ordinal`, `numerical` or `mixed`. Every column needs one, except the ones with the role
`identifier`, `date` or `text`, whose `type` can be `None`, so `types` never leaves a feature out by
accident. A target needs a type that gives its task: `numerical`, `ordinal`, or `categorical` with at
least two levels. The types are declared, not
guessed from the values: they are a judgement, to check like the rest of the information.

A `categorical` or `ordinal` column has `levels`, unless it has the role `redundant`, so an encoding
needs no data. The levels of an `ordinal` column are written from the lowest to the highest (for a
`pl.Enum`, the order of its categories). This order cannot be checked, so give it with care. A binary
target has a `positive_class`, so the sign of an explanation is known.

The `description` is one short sentence that says what the column is, after the source that the
[guide of each dataset](datasets.md) cites, or `None` if no source says it. `format_overview` and
`print_overview` show it. It is information only:

```pycon
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> raw.info.columns["NumInqLast6M"].description  # doctest: +SKIP
'Number of credit inquiries in the last 6 months.'

```

A feature is a column that is not a target and is not an identifier, a date, free text, a redundant
column or a column that gives the target away (`leakage`, see below).
`raw.feature_names` gives their names, and `types` keeps some types:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.feature_names(types=("categorical",))  # doctest: +SKIP
>>> raw.frame.select(raw.feature_names(types=("ordinal",)))  # doctest: +SKIP

```

A binary column is `categorical`. A `mixed` column has values of more than one type, see the
dataset. `raw.info.tasks` gives the task of each target (`regression`, `binary_classification`,
`multiclass_classification` or `ordinal_regression`), in the order of `targets`, and the `positive_class` of a column
gives the positive class of a binary target.

A `Column` refuses a declaration that contradicts itself: the levels of a `pl.Enum` are its
categories, the `levels` and `missing_codes` are values of the `dtype`, a null is in neither of them,
a code is not a level and is written once, `NaN` is neither a level nor a code, a `bool` is a level, a
code or the `positive_class` of a boolean column only and a role is written once. The values of a `pl.Enum` are all levels, so it has no
codes: give the column a string type to declare some. The levels, the codes and the positive class are
hashable. A target has no role but `sensitive`, so it cannot be
an identifier, a date, a text, redundant or leaking.
`roles`, `levels`, `missing_codes`, `types` and `exclude_roles` are tuples: a string or a list raises
a `TypeError`, as do a column name or a `source` that is not a string and a `version` or a `num_rows`
that is not an `int`.

The `dtype` of a `Column` matches one type only. A class is stored as its instance with the
defaults of `polars`, so `pl.Datetime` is in microseconds without time zone, and a class that needs a
parameter, such as `pl.Enum` or `pl.List`, raises a `TypeError`. Write the precision and the scale of
a `pl.Decimal`, whose defaults are 38 and 0.

```pycon
>>> import polars as pl
>>> from xaidata.core import Column
>>> Column(pl.Datetime).dtype
Datetime(time_unit='us', time_zone=None)

```

A declaration is complete. A `DatasetInfo` needs a `license`, a `name` and the `columns` of the
frame, at least one, each a `Column` with its `dtype`, a type of `polars`. A `RawData` refuses a
frame whose column names or types are not the ones of `info.schema`, so a `RawData` that you build
declares every column too. `raw.feature_names` is `raw.info.feature_names`:

```pycon
>>> import polars as pl
>>> from xaidata.core import Column, DatasetInfo, RawData
>>> info = DatasetInfo(
...     license="CC0 1.0",
...     name="toy",
...     columns={
...         "age": Column(pl.Int64, "numerical"),
...         "label": Column(pl.Int64, "categorical", levels=(0, 1), positive_class=1),
...     },
...     targets=("label",),
... )
>>> raw = RawData(pl.DataFrame({"age": [20, 30], "label": [0, 1]}), info)
>>> raw.feature_names(types=("numerical",))
('age',)
>>> str(raw.info.tasks["label"])
'binary_classification'

```

## Column roles

A column can have roles: `identifier`, `date`, `text`, `redundant` (it is constant, or a copy or
a function of another column, such as its binning), `leakage` (it gives the target away) and `sensitive` (a personal attribute, such as
the sex or the race). `feature_names` never returns an `identifier`, `date`, `text` or `redundant`
column.

`feature_names` leaves the `leakage` columns out: a model trained on them is meaningless, and its
explanation too. `include_leakage=True` keeps them, for example to reproduce an experiment that used
them. The frame has every column of the source in both cases. `exclude_roles` leaves more roles out;
it adds to what is left out, so it cannot bring the leaking columns back:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> len(raw.feature_names())  # doctest: +SKIP
12
>>> len(raw.feature_names(include_leakage=True))  # doctest: +SKIP
20
>>> features = raw.feature_names(exclude_roles=("sensitive",))  # doctest: +SKIP
>>> [name for name, c in raw.info.columns.items() if "sensitive" in c.roles]  # doctest: +SKIP

```

:warning: The roles are a judgement, like the types. A column without the `leakage` role can still
give the target away, and a column without the `sensitive` role can be a proxy of a sensitive
attribute.

## Missing values

The values of the frame are the ones of the source, so a source that marks a missing value with a
code, such as -9, keeps it in the frame. The codes of a column are its `missing_codes`.
`replace_missing_values` replaces them by nulls in a new frame, whose rows are in the order of
`raw.frame`:

```pycon
>>> import polars as pl
>>> from xaidata.core import Column, DatasetInfo, RawData, replace_missing_values
>>> info = DatasetInfo(
...     license="CC0 1.0",
...     name="toy",
...     columns={"age": Column(pl.Int64, "numerical", missing_codes=(-9,))},
... )
>>> raw = RawData(pl.DataFrame({"age": [30, -9]}), info)
>>> replace_missing_values(raw)["age"].to_list()
[None, 30]

```

The codes of the targets are kept, unless `include_targets=True`. `NaN` is not replaced, and no row
or column is dropped.

## Splitting a dataset

`xaidata` makes no protocol of split: papers use different ones (holdout, k-fold, stratified, by
time), and other libraries support them. For a random holdout split, `split_frame` shuffles the rows,
then slices them in parts of the given sizes. Give a `seed` to get the same split again:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> from xaidata.core import split_frame
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> size = int(0.8 * raw.frame.height)  # doctest: +SKIP
>>> train, test = split_frame(raw.frame, [size, raw.frame.height - size], seed=42)  # doctest: +SKIP

```

This split is not stratified, which matters for a rare class: only 492 of the 284807 transactions of
Credit Card Fraud are frauds.

Some datasets have duplicated rows, which are values of their source: Credit Card Fraud has 1,081
copies and FICO HELOC 587, and `format_summary` counts them. A random split can put copies of a row in
both the train and the test sets, so the test error is then measured partly on rows seen in
training. Nothing is removed by default, because papers report results on all the rows. Drop the
copies before the split if this matters for your experiment:

```pycon
>>> frame = raw.frame.unique(maintain_order=True)  # doctest: +SKIP

```
