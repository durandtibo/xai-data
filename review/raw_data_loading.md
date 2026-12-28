# Brainstorming: improving the loading of the raw data

This document lists ways to improve how `xaidata.datasets` loads the raw data, with their pros and
cons and the edge cases they must handle.

**The design is final since 2026-12-28:** every decision of section 13 is accepted as proposed.
Section 0 lists the changes made, with their pull requests, and section 12 gives the order of the
work. The fact that was still to check, on two columns of FICO HELOC, is settled in section 10.4:
they are `mixed`.

_Probe_ marks a statement that was run on 2026-12-28 at commit `a536c05`, with polars 2.2.0 and
scikit-learn 1.10.0, on the real downloads or on a small example. Sections 0, 7 and 8 were updated
at commit `ff61ec8`.

The constraint of [`datasets.md`](datasets.md) stays: **a loader returns the raw data**. The ideas
below describe, check or protect the values. None of them imputes, scales or filters by default.

## 0. Where we are

| Change                                                        | Pull request |
| ------------------------------------------------------------- | ------------ |
| `XAI_DATA_DIR` sets the data directory                        | #20          |
| COMPAS dates and datetimes are parsed, cache `version` 2      | #21          |
| The CSV file of FICO HELOC is read with declared integer types | #21          |
| `RawData.show_summary` prints the columns with `rich`         | #22          |
| `RawData` equality, short repr and checks of the targets      | #26          |
| Declared columns and number of rows, checked in `download`    | #27          |
| Column types, tasks and positive classes, in `raw.metadata`   | #28          |
| `fetch(download=False)` builds from the local files           | #29          |
| Provenance of the data in `raw.metadata`                      | #30          |
| `missing_values`, `replace_missing_values` and their count    | #31          |
| Downloads are retried after a temporary failure               | #32          |
| Column roles: `leakage` and `sensitive`                       | #33          |
| Overview of the datasets with `show_overview`                 | #34          |

On the branch of #21, the tests of the real downloads passed, including the equality of the two
sources of FICO HELOC (_probe_).

## 1. Missing values

### 1.1 What the data has (_probe_)

| Dataset            | Nulls                    | How a missing value shows                                  |
| ------------------ | ------------------------ | ---------------------------------------------------------- |
| California Housing | none                     | no missing value seen                                      |
| Credit Card Fraud  | none                     | no missing value seen                                      |
| COMPAS             | 22 of the 53 columns     | nulls; `violent_recid` is null in all 7214 rows            |
| FICO HELOC         | none                     | -7, -8 and -9: 7957 of the 10459 rows have a negative one  |

Four cases differ, and one rule cannot cover them:

- **FICO codes carry a meaning.** -7 (condition not met), -8 (no usable trade or inquiry) and -9
  (no bureau record) are different facts. Replacing all three by null loses that.
- **The FICO target can be a code too.** `ExternalRiskEstimate`, the likely regression target
  ([`datasets.md`](datasets.md), section 6.2), is negative in 598 rows. The recipe of the user
  guide replaces the codes in every integer column, so it also puts nulls in this column.
- **A negative number is not always a code.** In COMPAS, `days_b_screening_arrest` has 5175
  negative values and `r_days_from_arrest` has 6. They are differences of days.
- **A null can be structural.** The `r_*` columns of COMPAS describe a new offense: `r_case_number`
  is null in 3743 rows, the number of rows where `is_recid` is 0. Imputing it would be wrong, and
  its presence gives the target away.

### 1.2 How to tell the user about them

| Idea                                                  | Pros                                             | Cons                                                  |
| ----------------------------------------------------- | ------------------------------------------------ | ----------------------------------------------------- |
| M1. Docstring and user guide only (current)           | No code; the values stay raw                     | A program cannot find the codes                       |
| M2. Metadata: `RawData.missing_values`, per column    | Raw values; one generic helper can use it        | Must be checked for each column of each dataset       |
| M3. Option `missing="null"` on the loader             | One line for the common case                     | Loses the reason; needs a cache per option            |
| M4. Helper `replace_missing_values(raw)` built on M2  | Explicit; loader and cache unchanged             | One more call                                         |
| M5. M4 plus indicator columns, one per column and code | Keeps the reason, which additive models can plot | Many more columns (up to 3 per FICO feature)          |

A possible shape for M2 and M4:

```python
raw.missing_values  # {"MSinceMostRecentDelq": (-9, -8, -7), ...}
frame = replace_missing_values(raw)  # a new frame, raw.frame is unchanged
```

**Proposal: M2 then M4**, with M5 as an option of the helper once a paper needs it. A column that is
not listed is left alone, which protects the COMPAS differences of days. Targets are skipped unless
asked for.

Edge cases for the helper, each one a test:

- a column with only codes, or only nulls (`violent_recid`): it stays, with its type;
- a row with only codes (588 FICO rows have -9 in all the features): it is kept, never dropped;
- a code listed for a column that does not have it: no error;
- a column listed in the metadata but absent from the frame: an error;
- a float column: `NaN` and null are different in polars, and the mean of `[1.0, NaN]` is `NaN`
  while the mean of `[1.0, null]` is 1.0 (_probe_). The helper must say which one it writes (null);
- the user converts to NumPy: an integer column with a null becomes a float column with `NaN`
  (_probe_).

### 1.3 Missing values in the files of a new dataset

`pl.read_csv` with its defaults reads `?` and `NA` as strings, which turns a numerical column into a
string column, and reads an empty field as null (_probe_). The four current datasets have no such
string (_probe_), but other datasets may.

| Idea                                               | Pros                              | Cons                                             |
| -------------------------------------------------- | --------------------------------- | ------------------------------------------------ |
| N1. Each `_read` passes its own `null_values`      | Exact, no surprise                | Easy to forget                                   |
| N2. A shared list of usual strings (`?`, `NA`, ...) | Convenient                        | `NA` can be a value (for example a country code) |
| N3. N1, plus a schema check (section 2)            | A forgotten string fails loudly   | A schema to write                                |

**Proposal: N3.**

## 2. Checking what is loaded

`RawData` only checks that the targets are columns of the frame. The downloaded files are checked by
SHA-256, but the data of scikit-learn and OpenML is not pinned by `xaidata`, and only the tests of
the real downloads check its shape.

| Idea                                                     | Pros                                        | Cons                                    |
| -------------------------------------------------------- | ------------------------------------------- | --------------------------------------- |
| V1. Checks in the tests of the real downloads (current)  | No runtime cost                             | A user can get changed data silently    |
| V2. A declared `schema` per dataset, checked in `download` | Catches changes of names, types and order | 53 columns to write for COMPAS          |
| V3. V2, plus the number of rows                          | Catches a truncated or another copy         | A new release of the source fails       |
| V4. A digest of the frame, checked in `download`         | Exact, for any source                       | Depends on how the digest is computed   |

**Proposal: V3.** It is cheap, its error can name the column, and a changed source should fail.

Edge cases:

- **Casting floats to integers truncates silently.** `[1.5, -7.9]` cast to `Int64` gives `[1, -7]`
  (_probe_). The CSV file of FICO is now read with integer types, so a fraction raises. The OpenML
  copy is still cast this way: a changed copy with fractions would not raise. The cast should check
  that no value changes.
- **Unknown category.** Casting to a `pl.Enum` raises `InvalidOperationError` (_probe_). This is the
  wanted behaviour, but the error names no column. A schema check can give a clearer message.
- **Late type changes.** A column that looks like an integer at the start of a file and has a float
  later raises with the default type inference (_probe_). Credit Card Fraud and FICO declare their
  types; COMPAS still infers them from the whole file.
- **Empty frame.** A source that returns no row should be an error, not a saved Parquet file.
- **Null in a target.** No current target has one. A check should reject it, or the dataset should
  say that it can happen.
- **Repeated column names.** COMPAS gets `decile_score_duplicated_0` and
  `priors_count_duplicated_0`, equal to their first column in every row (_probe_). The names come
  from polars, so a schema check also protects them.

## 3. A robust cache

`is_downloaded` only tests that the Parquet file exists. With an empty or damaged file, it returns
`True`, and every `fetch` raises a `ComputeError` until the user deletes the file or calls
`download(force=True)` (_probe_).

| Idea                                                    | Pros                              | Cons                                        |
| ------------------------------------------------------- | --------------------------------- | ------------------------------------------- |
| C1. A clearer error that names the file and `force=True` | Small; nothing is hidden          | The user acts by hand                       |
| C2. `fetch` rebuilds an unreadable file                 | Self-repairing                    | May download when the disk has a problem    |
| C3. A digest saved next to the Parquet file             | Also finds silent changes         | Hashes the file on every load               |

**Proposal: C1**, then C2 only when `download=True`.

Other edge cases:

- **`version` is not incremented** after a change of `_read`: old caches stay in use. A test can
  compare the schema of section 2 with the loaded frame.
- **`version` is incremented**, as for COMPAS in #21: with `download=False`, the dataset is reported
  as not available, although the valid CSV file is on the disk (see "Offline" below).
- **A schema or target that changes** without a new `version`: `load` should report a stale cache,
  not a missing column.
- **Two processes** download the same dataset: each writes in its own temporary directory and moves
  the file in place, so neither reads a partial file. They do download twice.
- **Offline with the CSV file but no Parquet file**: `download=False` raises, although the data is
  on the disk. Building the Parquet file from a valid local file would need no network.
- **Read-only data directory**: loading an existing Parquet file should work; not checked here.

## 4. Download

| Idea                                             | Pros                           | Cons                                       |
| ------------------------------------------------ | ------------------------------ | ------------------------------------------ |
| W1. Retries with a delay                         | Survives short failures        | Must not retry a wrong digest or a 404     |
| W2. Several URLs per `RemoteFile`                | Survives a dead host           | Mirrors must be byte-identical and allowed |
| W3. A progress bar with `rich`, already required | Useful for the 150 MB file     | Noise in logs; needs a way to turn it off  |

**Proposal: W1, then W3.** W2 when a host fails.

Edge cases: an HTML error page served with status 200 is caught by the digest, but only for files; a
full disk must leave no partial file; a truncated response must be reported as such.

## 5. Describing the data

`RawData` gives the frame, the targets and the license. A user of COMPAS must read the docstring to
know which columns leak the target.

| Idea                                             | Pros                                   | Cons                                   |
| ------------------------------------------------ | -------------------------------------- | -------------------------------------- |
| I1. Task type (`regression`, `binary`, ...)      | Generic evaluation loops               | FICO has two tasks                     |
| I2. Column roles: identifier, leakage, sensitive | A safe default choice of features      | A judgement that can be wrong          |
| I3. A `feature_names` suggestion                 | One line to a first model              | Imposes the choice of one paper        |
| I4. Date columns parsed to `pl.Date`             | Usable dates (COMPAS has them as text) | Changes the raw type; format can vary  |

**Proposal: I2**, documented as information to check, like the license. Leave I3 to the code that
reproduces a paper.

## 6. Duplicated rows

Rows that are equal in all columns (_probe_): 590 in FICO HELOC (counting every copy) and 1854 in
Credit Card Fraud. Ignoring the target, FICO has one group of equal features with both labels.

A loader should not remove them: they may be real, and papers report results with them. A split can
put copies in both the training and the test sets, so the user guide should say that they exist.

## 7. Speed and memory

Credit Card Fraud takes about 67 MB in memory (_probe_). The current datasets do not need more than
`load`. A `pl.scan_parquet` variant, to select columns before reading, can wait for a larger
dataset.

## 8. Column types

The types of the four datasets now come from three places: declared (Credit Card Fraud, the CSV
file of FICO), inferred then cast (COMPAS), and given by a library (California Housing, the OpenML
copy of FICO).

COMPAS has 53 columns: 20 integer, 13 string, 12 date, 2 datetime and 6 enum (_probe_). The string
columns are of four kinds:

| Columns                                        | Distinct values | Possible type         |
| ---------------------------------------------- | --------------- | --------------------- |
| `name`, `first`, `last`, the case numbers      | 819 to 7192     | string (identifiers)  |
| `c_charge_desc`, `r_charge_desc`, `vr_charge_desc` | 83 to 437   | string (free text)    |
| `r_charge_degree`, `vr_charge_degree`          | 9 or 10         | enum                  |
| `type_of_assessment`, `v_type_of_assessment`   | 1               | string, or enum       |

| Idea                                                       | Pros                                   | Cons                                          |
| ---------------------------------------------------------- | -------------------------------------- | --------------------------------------------- |
| T1. Casts in each `_read` (current)                        | Flexible                               | Types are spread in the code, partly inferred |
| T2. A declared `schema` per dataset, for all sources       | One place; also the check of V2        | Long for COMPAS                               |
| T3. Infer, then check against a schema saved in the tests  | Little code in `src`                   | Users are not protected                       |

**Proposal: T2.** `_read` gives the schema to the reader, or casts to it with a check that no value
changes. Enums for `r_charge_degree` and `vr_charge_degree` are part of it.

Edge cases:

- **Dates** are read from one fixed format, and another one raises. A new source with another
  format declares its own.
- **Time zones:** the COMPAS datetimes have none in the file, and none is assumed.
- **Inconsistent values:** in 206 rows, `c_jail_out` is before `c_jail_in` (_probe_). They are
  values of the source, so the loader keeps them. The user guide could mention it.
- **Empty columns:** `violent_recid` has no value. Its `Int64` type is a choice, not something read
  from the file.
- **Booleans written as 0 and 1** (`is_recid`, `event`) stay integers, as in the source.
- **Identifiers that look like numbers** must be declared as strings, or leading zeros are lost.

## 9. Summaries

`show_summary` (#22) summarizes one loaded dataset. It counts nulls only, so FICO HELOC shows 0
missing values: the codes are only visible as a minimum of -9 (_probe_).

| Idea                                                           | Pros                                 | Cons                                                   |
| -------------------------------------------------------------- | ------------------------------------ | ------------------------------------------------------ |
| S1. A `missing` column that counts nulls and codes (needs M2)  | Shows what a user needs to know      | Depends on the metadata being right                    |
| S2. An overview of all datasets, from class attributes         | No download                          | Sizes and tasks must be declared, and can get outdated |
| S3. An overview from the datasets on the disk                  | Real values                          | Loads each file; says nothing about the others         |
| S4. Show the number of duplicated rows                         | Warns about leakage between splits   | Costly on a large frame                                |

**Proposal: S1, then S2** once the schema and the number of rows are declared (V3), since the
overview can use them and `download` checks them.

Edge cases: a column of lists or structs, a very wide frame (a table of hundreds of rows), and a
narrow terminal, where long column names fold.

## 10. Feature types

**Requirement:** each feature is `categorical`, `ordinal` or `numerical`, and these types are easy
to find.

| Type          | Values                        | Examples                                     |
| ------------- | ----------------------------- | -------------------------------------------- |
| `categorical` | Levels with no order          | `sex`, `race`                                |
| `ordinal`     | Levels with an order          | `age_cat`, `score_text`                      |
| `numerical`   | Quantities, where gaps matter | `age`, `priors_count`, `Amount`, `MedInc`    |

### 10.1 Where the types come from

The column type of polars is not enough: a `pl.Enum` has an order whether or not it means
something, and an integer can be a quantity, a level or a flag.

| Idea                                                   | Pros                              | Cons                                              |
| ------------------------------------------------------ | --------------------------------- | ------------------------------------------------- |
| F1. Infer from the polars type                         | Nothing to declare                | Cannot tell `ordinal` from `categorical`          |
| F2. Declared by each dataset                           | Explicit and checked              | One entry per feature, a judgement to document    |
| F3. F2, and F1 as a default for data built by the user | Works on any frame                | A wrong default can go unnoticed                  |

**Decided: F2.** The type of a column is part of the declared schema (T2), so a feature cannot be
added without one. A user who builds a `RawData` gives the types or gets none: no guess.

### 10.2 How to find them

```python
raw.feature_types  # {"sex": "categorical", "age_cat": "ordinal", "age": "numerical", ...}
raw.categorical_features  # ("sex", "race", ...)
raw.ordinal_features  # ("age_cat", "score_text", ...)
raw.numerical_features  # ("age", "priors_count", ...)
raw.frame.select(raw.ordinal_features)
```

- The names follow the order of the columns of the frame.
- The values are a `StrEnum`, `FeatureType`, so `"ordinal"` also works.
- `show_summary` gets a column with the type of each feature.
- The levels of an ordinal column are, from the lowest, the categories of its `pl.Enum` for strings,
  and its sorted values for integers.

### 10.3 Columns that are not features

Targets, identifiers (`id`, `name`), dates and free text are none of the three types. They are left
out of `feature_types`, and listed with their role (I2), so that a test can check that every column
has either a feature type or a role. A date becomes a feature only after a transformation, such as
a duration.

### 10.4 First classification

A proposal, to check against the documentation of each source:

| Dataset            | `categorical`                                                                  | `ordinal`                                                         | `numerical`        |
| ------------------ | ------------------------------------------------------------------------------ | ----------------------------------------------------------------- | ------------------ |
| California Housing | none                                                                           | none                                                              | the 8 features     |
| Credit Card Fraud  | none                                                                           | none                                                              | the 30 features    |
| COMPAS             | `sex`, `race`, `c_charge_degree`, the flags (`is_recid`, `is_violent_recid`)   | `age_cat`, `score_text`, `v_score_text`, the two decile scores    | the counts, `age`  |
| FICO HELOC         | to decide for `MaxDelq2PublicRecLast12M` and `MaxDelqEver`                     | the same two, if their codes are ordered                          | the 21 others      |

**Checked:** the data dictionary of the public copy of the challenge data
(`heloc_data_dictionary-2.xlsx`) gives codes "unknown delinquency" and "all other" for both
columns, and "no such value" for `MaxDelqEver`. They are `mixed` (section 10.5).

Edge cases:

- **FICO delinquency codes.** The catalog describes them as ordinal. From memory, some codes mean
  "unknown delinquency" or "all other", which have no place in the order: check the data dictionary.
  If so, they must be treated as missing or the column as categorical.
- **Missing-value codes** (-7, -8, -9) are not levels, and not quantities. An ordinal or numerical
  column can hold them until `replace_missing_values` is used (section 1).
- **Binary columns** are `categorical` (decided). There is no fourth type, `binary`.
- **A level absent from the data** stays in the enum, so two subsets have the same levels.
- **Some COMPAS flags and scores leak the target** (`is_recid`): a type does not make a column a
  safe feature.

### 10.5 Two more types: `unknown` and `mixed`

| Type      | Meaning                                                  | Example                                |
| --------- | -------------------------------------------------------- | -------------------------------------- |
| `unknown` | The type has not been established                        | A column of a `RawData` built by a user |
| `mixed`   | The values of the column are of more than one type       | Ordered levels, plus "other" codes     |

**`unknown`** gives every column a type, so `column_types` is complete and a missing declaration can
be seen. It fits decision 11: it is declared, or it is the default of a user's data, and nothing is
guessed. `raw.unknown_features` lists these columns, and no other list includes them. A test
requires that the built-in datasets have none, unless the source really does not say, with the
reason in the docstring.

**`mixed`** describes a column that no single type fits, such as the FICO delinquency columns if
their data dictionary confirms the "unknown delinquency" and "all other" codes.

| Idea                                                       | Pros                                   | Cons                                                |
| ---------------------------------------------------------- | -------------------------------------- | --------------------------------------------------- |
| X1. `mixed` as a label only                                | Honest and simple                      | A program cannot tell what to do with the column    |
| X2. `mixed` with its parts: which values are of which type | A program can split the column         | More metadata, which no current paper needs yet     |
| X3. No `mixed`: missing codes, then the remaining type     | Fewer types                            | Does not work when a value is neither               |

**Proposal: X1**, with the parts written in the docstring, and X2 when code needs them.

A numerical column with missing-value codes is **not** `mixed`: the codes are listed in
`missing_values` (section 1). Otherwise most FICO features would be `mixed`.

Edge case: code that treats every feature by its type must handle `mixed` and `unknown`, and should
raise rather than skip the column silently.

### 10.6 Targets

A target needs a type too: it decides the loss and the metric.

| Idea                                                             | Pros                                   | Cons                                        |
| ---------------------------------------------------------------- | -------------------------------------- | ------------------------------------------- |
| G1. The same types for every column, and a task derived from them | One concept; a column can change role  | The task needs the levels to be declared    |
| G2. A separate `TargetType` (`binary`, `multiclass`, ...)        | Says directly what a user looks for    | Two sets of types to keep consistent        |
| G3. No type for targets                                          | Nothing to do                          | Each user finds the task by hand            |

**Proposal: G1.** The types become `ColumnType` and `raw.column_types` covers every typed column.
`raw.feature_types` is the same without the targets, and `raw.target_types` has only them. The task
follows:

| Target type   | Levels | Task                    |
| ------------- | ------ | ----------------------- |
| `numerical`   |        | regression              |
| `categorical` | 2      | binary classification   |
| `categorical` | 3 or more | multiclass classification |
| `ordinal`     |        | ordinal regression      |

The current targets are `MedHouseVal` (numerical), and `two_year_recid`, `Class` and
`RiskPerformance` (categorical, 2 levels). `ExternalRiskEstimate` is numerical, so using it as the
target of FICO gives a regression with no other declaration.

**Decided: binary and multiclass classification are two separate tasks.** The task is readable
directly, one per target, as values of a `StrEnum`, `TaskType`:

```python
raw.tasks  # {"two_year_recid": "binary_classification"}
```

The other values are `multiclass_classification`, `regression` and `ordinal_regression`. None of the
four current datasets is multiclass, so a unit test must cover it.

Edge cases:

- **One level** is not a classification task, and is an error in a declaration.
- **Levels come from the declaration, not the data:** a subset with no fraud is still a binary
  task. Integer targets have no `pl.Enum`, so their levels are declared too.
- **Positive class:** `1` for `Class` and `two_year_recid`, `Bad` for `RiskPerformance`. It should
  be declared, not taken from the order of the levels.
- **Imbalance:** 492 frauds in 284807 transactions. `show_summary` could show the count of each
  level of a categorical target.
- **Several targets** can have different types, so the task is per target.
- **`unknown` or `mixed` target:** no task, and asking for it raises.

## 11. `RawData`

### 11.1 What it is

`RawData` is what every loader returns: `fetch_dataset`, the `fetch_*` functions, and the `load`
and `fetch` methods of the classes. It is a frozen dataclass, in `xaidata.datasets.base`:

| Member         | Type              | Content                                                       |
| -------------- | ----------------- | ------------------------------------------------------------- |
| `frame`        | `pl.DataFrame`    | The source values, one row per example, targets included      |
| `target_names` | `tuple[str, ...]` | The names of the target columns                               |
| `license`      | `str`             | The license, or what is known about it                        |
| `show_summary` | method            | Prints the size, targets, license and columns with `rich`     |

It checks one thing when it is built: each target is a column of the frame. It does not split the
features from the targets, and nothing in it is encoded or imputed.

### 11.2 Limits (_probe_)

- **`==` raises.** Comparing two `RawData`, even built from the same frame object, raises
  `TypeError: the truth value of a DataFrame is ambiguous`.
- **`hash` raises**, since a DataFrame is not hashable.
- **Frozen, but the frame is not.** `raw.frame.drop_in_place("y")` works, and `target_names` then
  names a missing column. The attributes cannot be replaced, but the frame can be changed in place.
- **The type of `target_names` is not checked.** The string `"y"`, a list, `("y", "y")` and `()` are
  accepted. A string with a longer name fails with a message about its first letter.
- **The repr prints the frame**, so rows of real people show up in logs for COMPAS.
- **It does not say where the data comes from:** no dataset name, source or `version`.

### 11.3 Ideas

| Idea                                                               | Pros                                                  | Cons                                                   |
| ------------------------------------------------------------------ | ----------------------------------------------------- | ------------------------------------------------------ |
| R1. Equality with `coola.equality.objects_are_equal`               | Fixes `==`; useful in tests                           | A second method to register, for `coola` itself        |
| R2. A short repr: name, shape, targets                             | Readable; no personal data in logs                    | The frame is one attribute away                        |
| R3. Validate `target_names`: a tuple, no repeated name             | Clear errors                                          | Stricter: a list is rejected or converted              |
| R4. `features()` and `targets()`, returning two frames             | The most common next step                             | `features` would include identifiers and leaks (I2)    |
| R5. Provenance: `name`, `source`, `version`                        | Results can say which data they used                  | More arguments for a user who builds one               |
| R6. Metadata: `missing_values`, column roles, task                 | One place for sections 1 and 5                        | Many fields; better grouped in a `metadata` object     |
| R7. `replace_frame(frame)`, a new `RawData` with the same metadata | Keeps the license and targets through preprocessing   | It is then no longer "raw"                             |
| R8. Return a clone of the frame, or document that it is shared     | A change cannot break another user of the object      | `clone` is cheap, but does not stop a change in place  |

**Proposal:** R1, R2 and R3 first, as they fix what is broken or surprising. Then R5, and R6 when
`missing_values` is added. R4 waits for the column roles, so that it can leave out leaks. For R8,
document only: each call of `load` already reads a new frame.

Edge cases:

- **Equality:** `NaN` values and nulls must compare equal to themselves, and the order of rows and
  the types count.
- **New fields** need a default, so that `RawData(frame=..., target_names=..., license=...)` still
  works.
- **No target:** `()` is accepted today. It can be kept for unsupervised data; the summary then
  shows an empty list of targets.
- **Several targets:** FICO has two possible ones (section 1.1), while `target_names` holds the one
  of the dataset.

## 12. Proposed order

One pull request each:

1. Check the cast of the OpenML copy of FICO, and give a clear error for an unreadable Parquet file
   (bug fixes).
2. Declare the schema and number of rows of each dataset, checked in `download` (T2, V3).
3. Build the Parquet file from a valid local file when `download=False`.
4. `RawData.missing_values` and `replace_missing_values` (M2, M4), count the codes in the summary
   (S1), and correct the FICO recipe of the user guide.
5. Retries (W1).
6. Column roles (I2), then an overview of the datasets (S2).

The column types, the tasks and the positive class (section 10) come with the schema of step 2, and
the provenance and the metadata object (R5, R6) with step 4.

The fixes of `RawData` (R1 to R3, section 11) are independent, and can be done with step 1.

## 13. Decisions

| Question                                                                    | Decision                    |
| --------------------------------------------------------------------------- | --------------------------- |
| 1. How are missing-value codes exposed?                                     | M2 and M4                   |
| 2. Does `replace_missing_values` go in `xaidata.datasets` or `xaidata.utils`? | `datasets`: it takes `RawData` |
| 3. Are the structural nulls of COMPAS listed in the metadata?               | No: they are already nulls  |
| 4. Is the schema declared for every dataset?                                | Yes (T2)                    |
| 5. Is a changed number of rows an error or a warning?                       | Error                       |
| 6. Is a source without pinned content (scikit-learn, OpenML) acceptable?    | Yes, once V3 exists         |
| 7. Does `download=False` allow building the Parquet file from local files?  | Yes                         |
| 8. Is an overview of all the datasets wanted?                               | Yes, after V3 (S2)          |
| 9. Are `==`, the repr and the checks of `RawData` fixed (R1 to R3)?          | Yes                         |
| 10. Does `RawData` get provenance, and metadata in one object (R5, R6)?     | Yes                         |

Added later:

| Question                                                                     | Decision |
| ---------------------------------------------------------------------------- | -------- |
| 13. Are `unknown` and `mixed` column types added, with `mixed` as a label only (X1)? | Yes |
| 14. Do targets use the same types, with a derived task (G1)?                 | Yes      |
| 15. Is the positive class of a binary target declared?                       | Yes      |

All of them were accepted on 2026-12-28, together with the separation of binary and multiclass
classification (section 10.6).
