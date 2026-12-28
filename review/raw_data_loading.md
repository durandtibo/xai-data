# Brainstorming: improving the loading of the raw data

This document lists ways to improve how `xaidata.datasets` loads the raw data, with their pros and
cons and the edge cases they must handle. Nothing here is implemented or decided.

_Probe_ marks a statement that was run on 2026-12-28 at commit `a536c05`, with polars 2.2.0 and
scikit-learn 1.10.0, on the real downloads or on a small example.

The constraint of [`datasets.md`](datasets.md) stays: **a loader returns the raw data**. The ideas
below describe, check or protect the values. None of them imputes, scales or filters by default.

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
  (_probe_). The FICO loader casts every feature this way, for both sources. The current data gives
  the same frame from both, but a changed OpenML copy with fractions would not raise. The cast
  should check that no value changes.
- **Unknown category.** Casting to a `pl.Enum` raises `InvalidOperationError` (_probe_). This is the
  wanted behaviour, but the error names no column. A schema check can give a clearer message.
- **Late type changes.** A column that looks like an integer at the start of a file and has a float
  later raises with the default type inference (_probe_). A declared schema removes the inference.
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

## 8. Proposed order

One pull request each:

1. Check the casts of FICO, and give a clear error for an unreadable Parquet file (bug fixes).
2. Declare the schema and number of rows of each dataset, checked in `download` (V3).
3. `RawData.missing_values` and `replace_missing_values` (M2, M4), and correct the FICO recipe of
   the user guide.
4. Retries (W1).
5. Column roles (I2).

## 9. Open questions

1. Should `replace_missing_values` be in `xaidata.datasets` or in `xaidata.utils`?
2. Are nulls that are structural, as in the `r_*` columns of COMPAS, listed in the metadata?
3. Should a changed number of rows be an error or a warning?
4. Is a source without a pinned content (scikit-learn, OpenML) acceptable once V3 exists?
