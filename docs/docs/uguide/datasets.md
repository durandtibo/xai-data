# Datasets

`xaidata.datasets` downloads real-world datasets. `fetch_dataset` downloads a dataset the first
time, saves it in a Parquet file, then reads that file. It returns a `RawData`: the source values in
a [`polars`](https://pola.rs) DataFrame (`frame`) and what is declared about the data (`info`).

## Available datasets

| Dataset                                         | Name                    |   Rows | Features | Task                      | Declared license    |
| ----------------------------------------------- | ----------------------- | -----: | -------: | ------------------------- | ------------------- |
| [Abalone](#abalone)                             | `abalone`               |   4177 |        8 | regression                | CC BY 4.0           |
| [Adult](#adult)                                 | `adult`                 |  48842 |       13 | binary classification     | CC BY 4.0           |
| [Bank Marketing](#bank-marketing)               | `bank_marketing`        |  45211 |       15 | binary classification     | CC BY 4.0           |
| [Bike Sharing](#bike-sharing)                   | `bike_sharing`          |  17379 |       12 | regression                | CC BY 4.0           |
| [California Housing](#california-housing)       | `california_housing`    |  20640 |        8 | regression                | none                |
| [Communities and Crime](#communities-and-crime) | `communities_and_crime` |   1994 |      122 | regression                | CC BY 4.0           |
| [COMPAS](#compas)                               | `compas`                |   7214 |       12 | binary classification     | none                |
| [Covertype](#covertype)                         | `covertype`             | 581012 |       54 | multiclass classification | CC BY 4.0           |
| [Credit Card Fraud](#credit-card-fraud)         | `credit_card_fraud`     | 284807 |       30 | binary classification     | ODbL 1.0 / DbCL 1.0 |
| [FICO HELOC](#fico-heloc)                       | `fico_heloc`            |  10459 |       23 | binary classification     | none                |
| [SUPPORT2](#support2)                           | `support2`              |   9105 |       34 | binary classification     | none                |
| [Wine Quality](#wine-quality)                   | `wine_quality`          |   6497 |       12 | ordinal regression        | CC BY 4.0           |

The number of features is the one of `feature_names` without options. The licenses may be
inaccurate or out of date, see [Licenses and terms of use](#licenses-and-terms-of-use).

The other pages of the guide describe:

- [the properties that the package is designed to keep](properties.md), and what it does not
  guarantee,
- [the data that is loaded](raw_data.md): `RawData`, column types and roles, missing values and
  splits,
- [the files and the logs](storage.md): where the files are stored, the downloads and what is logged,
- [the checks](checking.md) of the data of a dataset,
- [how to add a dataset](custom_datasets.md).

## Licenses and terms of use

:warning: The information that `xaidata` gives about a dataset (its license, source, terms of use and
description) is provided for convenience only. It may be inaccurate, incomplete or out of date, and
it is not legal advice. The original source is the reference: before you use a dataset, read its
current license, terms and documentation, and make sure that they allow your use case. The datasets
belong to their respective owners and are not covered by the license of `xaidata`.

This applies to the sections below and to the `license` of a `DatasetInfo`. A dataset with no
declared license is not free to use by default.

## Loading a dataset

`fetch_dataset` loads a dataset by its name, and `list_datasets` gives the names:

```pycon
>>> from xaidata.datasets import fetch_dataset, list_datasets
>>> "fico_heloc" in list_datasets()
True
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP

```

`format_catalog` gives what every dataset declares, without downloading anything: its number of
rows and of features (the ones of `feature_names`), its tasks, its license and its source. Give it
names to show some datasets only. A custom dataset is shown once it is registered:

```pycon
>>> from xaidata.display import format_catalog
>>> print(format_catalog())  # doctest: +SKIP
>>> print(format_catalog(["compas", "fico_heloc"]))  # doctest: +SKIP

```

Each dataset also has a class, such as `FicoHelocDataset`, which `get_dataset_class` gives by its
name:

```pycon
>>> from xaidata.datasets import get_dataset_class
>>> get_dataset_class("fico_heloc").__name__
'FicoHelocDataset'

```

`format_summary` gives a summary of a dataset: its size, number of duplicated rows, targets, tasks, license and source and, for each
column, its types, its numbers of nulls, of missing values (nulls and codes) and of distinct values,
the range of the numbers and dates, and the mean and standard deviation of the numerical columns.
The distinct values, the range, the mean and the standard deviation leave out the missing values,
codes included:

```pycon
>>> from xaidata.display import format_summary
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> print(format_summary(raw))  # doctest: +SKIP

```

`format_overview` gives what one dataset declares, with the roles of its columns, their levels, codes
of missing values and descriptions, and the positive classes of its targets, without downloading
anything:

```pycon
>>> from xaidata.datasets import get_dataset_info
>>> from xaidata.display import format_overview
>>> print(format_overview(get_dataset_info("compas")))  # doctest: +SKIP

```

Every `format_*` function has a `print_*` twin, which shows the same values and notes with colors
and tables. A function that is given the wrong object, such as a name instead of a `DatasetInfo`,
raises a `TypeError` that says what to give. They need [`rich`](https://github.com/Textualize/rich), which `pip install xaidata[rich]`
installs, and write to the current console of `rich`, or to the one given by `console`:

```pycon
>>> from xaidata.display import print_catalog, print_overview, print_summary
>>> print_catalog()  # doctest: +SKIP
>>> print_overview(raw.info)  # doctest: +SKIP
>>> print_summary(raw)  # doctest: +SKIP

```

## Abalone

The [Abalone dataset](https://archive.ics.uci.edu/dataset/1/abalone) of the UCI Machine Learning
Repository: physical measurements of abalones, used for example by NAMLSS and NAMformer. It has 4177
rows and 8 features (the sex and 7 measurements, which the source divided by 200), and the target
`Rings` is the number of rings: adding 1.5 gives the age in years.

UCI declares the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("abalone")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(4177, 9)

```

## Adult

The [Adult (Census Income) dataset](https://archive.ics.uci.edu/dataset/2/adult) of the UCI Machine
Learning Repository: adults of the 1994 US census database, used for example by NODE-GAM. It has
48842 rows and 13 features, and the target `income` is `<=50K` or `>50K`. The rows of the published
training and test files are put together, and which file a row comes from is not kept.

`workclass`, `occupation` and `native-country` use `?` for a missing value: it is their
`missing_codes`, and [`replace_missing_values`](raw_data.md#missing-values) replaces it by nulls.
`education` is not a feature, because `education-num` is the same information as an integer.

:warning: The data has sensitive attributes (`age`, `sex`, `race`, `native-country`) and it is known
to be biased. Do not use a model trained on it to make decisions about people.

UCI declares the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("adult")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(48842, 15)

```

## Bank Marketing

The [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) of the UCI
Machine Learning Repository: the phone calls of the marketing campaigns of a Portuguese bank, used
for example by GAMI-Net. It is the file `bank-full.csv`, with 45211 rows and 15 features, and the
target `y` is `yes` if the client subscribed a term deposit.

`duration`, the length of the call, is only known after the call, so it has the `leakage` role and is
not a feature by default. `job`, `education`, `contact` and `poutcome` use `unknown`, and `pdays`
uses -1, for a missing value: they are their `missing_codes`.

UCI declares the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive also
asks to cite Moro et al. (2011).

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("bank_marketing")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(45211, 17)

```

## Bike Sharing

The [Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) of the UCI
Machine Learning Repository, by hour: the bikes rented in the Capital Bikeshare system in 2011 and
2012, used for example by NODE-GAM and GAMI-Net. It has 17379 rows, one per hour, and 12 features,
and the target `cnt` is the number of rented bikes. The daily counts of the archive are not included.

`casual` and `registered` add up to `cnt`, so they have the `leakage` role and are not features by
default. The rows are in the [canonical order](raw_data.md#order-of-the-columns-and-rows), not in the
order of time: sort by `instant` before a split by time.

UCI declares the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The README of
the archive also asks to cite Fanaee-T and Gama (2013) in publications.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("bike_sharing")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(17379, 17)

```

## California Housing

The block groups of the 1990 California census, used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). It has 20640 rows and 8 numerical features, and the
target `MedHouseVal` is the median house value in units of 100,000 dollars. It is downloaded from the
[archive](https://ndownloader.figshare.com/files/5976036) that
[scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
uses, and some features are derived from the census values as scikit-learn does. So the values are
the ones of `fetch_california_housing`, in the
[canonical order](raw_data.md#order-of-the-columns-and-rows): the columns and the rows are sorted, so
neither is in the order of scikit-learn.

[`examples/california_housing.py`](https://github.com/durandtibo/xai-tabular-data/blob/main/examples/california_housing.py)
is a script that loads it, shows the checks of its data, splits it and computes the error that a
model has to do better than.

StatLib, the original host, declares no license, which does not mean that the data is free to use
or to redistribute.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("california_housing")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(20640, 9)

```

The descriptions of the columns follow the
[description of scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/descr/california_housing.rst).

## Communities and Crime

The [Communities and Crime dataset](https://archive.ics.uci.edu/dataset/183/communities+and+crime)
of the UCI Machine Learning Repository: communities of the United States, with the 1990 census, a
survey of law enforcement and the 1995 FBI crime reports, used for example by IGANN Sparse. It has
1994 rows and 122 features, and the target `ViolentCrimesPerPop` is the number of violent crimes per
population. The source normalized the numerical values, the target included, between 0 and 1.

`state`, `county`, `community`, `communityname` and `fold` are not predictive according to the
source, so they are identifiers. The source writes a missing value as `?`, which is read as a null:
many columns of the police survey are mostly missing.

:warning: The data has the racial composition of the communities, in `sensitive` columns, and it is
known to be biased. Do not use a model trained on it to make decisions about people.

UCI declares the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("communities_and_crime")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(1994, 128)

```

## COMPAS

The defendants of Broward County (Florida) that ProPublica studied in
["Machine Bias"](https://github.com/propublica/compas-analysis), used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). The frame has the 7214 rows and the columns of
`compas-scores-two-years.csv`, and the target is `two_year_recid`. No row is filtered and no
column is removed. Some columns, such as `is_recid`, give the target away: `feature_names` leaves
them out by default. `is_recid`, `is_violent_recid`, `event` and `two_year_recid` have the levels
0 and 1, which `check` verifies. The scores of the COMPAS tool have no role and stay features. The dates are
parsed: `dob` and the other date columns are `pl.Date`, and `c_jail_in` and `c_jail_out` are
`pl.Datetime`.

Eight columns are never features, because they have the `redundant` role:
`decile_score_duplicated_0` and `priors_count_duplicated_0` are copies of `decile_score` and
`priors_count`, `type_of_assessment`, `v_type_of_assessment` and `violent_recid` (only nulls) are
constant, and `age_cat`, `score_text` and `v_score_text` are the binnings of `age`, `decile_score`
and `v_decile_score`. A model that had both would split the effect of one quantity between them.
`raw.frame.select` gets them by name.

:warning: The data has sensitive attributes (`sex`, `race`, `age`) and the names and dates of birth
of real people, and it is known to be biased. Do not use a model trained on it to make decisions about
people.

ProPublica declares no license, which does not mean that the data is free to use or to
redistribute.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.frame.select("age", "sex", "priors_count", *raw.target_names).shape  # doctest: +SKIP
(7214, 4)

```

Only some columns have a description: the README of ProPublica describes none, so they follow
section 4.1.1 of [Chen and Zhang](https://arxiv.org/pdf/2301.07060). The paper names the features of
a simplified dataset `x1`, `x2`, ..., so the match with each column is a judgement.

## Covertype

The [Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype) of the UCI Machine Learning
Repository: 30 x 30 meter cells of the Roosevelt National Forest (Colorado), used for example by NBM
and GRAND-SLAMIN. It has 581012 rows and 54 integer features (10 quantitative ones, 4 binary columns
of the wilderness area and 40 of the soil type), and the target `Cover_Type` is one of 7 forest cover
types.

UCI declares the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The file
`covtype.info` of the archive also asks to keep the copyright notice of Jock A. Blackard and Colorado
State University.

The descriptions and units of the columns follow `covtype.info`.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("covertype")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(581012, 55)

```

## Credit Card Fraud

The card transactions of European cardholders collected by the
[Machine Learning Group of ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), used for
example by the [NAM paper](https://arxiv.org/pdf/2004.13912). It has 284807 transactions, of which
492 are frauds, and 30 features: `Time`, `V1` to `V28` and `Amount`. The target `Class` is 1 for a
fraud. The file, about 150 MB, is downloaded from the
[copy that TensorFlow hosts](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).

The data is under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/),
and its contents under the
[Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("credit_card_fraud")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(284807, 31)

```

The descriptions of the columns follow the ones of the
[page of the source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## FICO HELOC

The credit score dataset of the
[FICO Explainable Machine Learning Challenge](https://community.fico.com/s/explainable-machine-learning-challenge),
used for example by [Chen and Zhang (2023)](https://arxiv.org/pdf/2301.07060). It has 10459
applications and 23 features. The target `RiskPerformance` is `Bad` or `Good`.

The data is downloaded from a
[public copy of the challenge data](https://github.com/5teffen/FICO-xML-Challenge), not from FICO.

No license is declared by the authors, which does not mean that the data is free to use or to
redistribute: check the terms of FICO.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(10459, 24)

```

The features use the special values -7 (condition not met), -8 (no usable trade or inquiry) and -9
(no bureau record) to say why a value is not available. They are the `missing_codes` of the columns, and
[`replace_missing_values`](raw_data.md#missing-values) replaces them by nulls in a new frame:

```pycon
>>> from xaidata.core import replace_missing_values
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> frame = replace_missing_values(raw)  # doctest: +SKIP

```

The rows of this frame are in the order of `raw.frame`, so they stay aligned with it.

The three codes become the same null, so the reason is lost. `ExternalRiskEstimate` also has codes:
if you use it as a regression target, drop the rows where it is null.

The descriptions of the columns follow the
[data dictionary](https://github.com/5teffen/FICO-xML-Challenge/tree/056ca9505910db184c10d20457551ab48925e317/xML%20Challenge%20Dataset%20and%20Data%20Dictionary)
of the public copy of the challenge data.

## SUPPORT2

The [SUPPORT2 dataset](https://archive.ics.uci.edu/dataset/880/support2): seriously ill hospitalized
adults of the SUPPORT study, used for example by NODE-GAM. It has 9105 rows and 34 features, and the
target `hospdead` is 1 if the patient died in the hospital. The source writes a missing value as
`NaN`, which is read as a null.

`death`, `d.time`, `slos`, `sfdm2`, `charges`, `totcst`, `totmcst`, `avtisst`, `dnr` and `dnrday` are
only known later or are other outcomes, so they have the `leakage` role and are not features by
default. This is a judgement to check. Survival analysis is not a task that `xaidata` describes.

`dzclass` and `adls` have the `redundant` role, so they are not features either: `dzclass` is a
function of `dzgroup`, and `adls` of `adlsc`, which has its values where it is observed and an
imputed one where it is missing.

:warning: The data describes real patients and has sensitive attributes (`age`, `sex`, `race`, `edu`,
`income`). Do not use a model trained on it to make decisions about people.

No license was seen on the page of UCI. The
[page of Vanderbilt Biostatistics](https://hbiostat.org/data/) gives the permission to use its
datasets, and asks to reference the original paper and to note "Data obtained from
http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics."

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("support2")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(9105, 48)

```

## Wine Quality

The [Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) of the UCI Machine
Learning Repository: physicochemical tests of Portuguese "Vinho Verde" wines, used for example by
NODE-GAM and SIAN. It has 6497 rows and 12 features, and the target `quality` is a score between 0
and 10, so its task is ordinal regression.

The source has one file for the 1599 red wines and one for the 4898 white ones. `xaidata` puts them
together and adds the column `color`. Many papers use the white wines only:

```pycon
>>> import polars as pl
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("wine_quality")  # doctest: +SKIP
>>> white = raw.frame.filter(pl.col("color") == "white")  # doctest: +SKIP

```

UCI declares the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive also
asks to cite Cortez et al. (2009).
