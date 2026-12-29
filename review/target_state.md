# `xaidata`: target state and the changes to reach it

This document defines the properties of `xaidata`, then the design that it should have and the
changes that take `main` (`ef8be70`) there. It replaces the previous version, whose seven steps are
merged (#175 to #181) and which was written for 4 datasets: there are now 12. The aim is a small
package that is easy to maintain, **where a model can be built from what a dataset declares, without
looking at its values**. Breaking changes are accepted, and the future state is more important than
the past one.

Items marked **[verified]** were reproduced on `main` with the 12 datasets on the disk and small
scripts kept outside the repository. Items marked **[reading]** come from the code. This document
changes nothing in `src`, `tests` or `docs`.

## 1. Properties of the package

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, in a canonical column and row order, with what is declared about its
columns. These are the properties of the target state. A property that `main` does not fully keep
names its finding (section 3).

### Safe by default

| Property        | Statement                                                                                                                                                                                                          | Enforced by                   |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly, with a `bool` that is a `bool`. (F4) | the defaults of each function |

Three exceptions are deliberate: sensitive columns are features, the rows are sorted and not
shuffled, and the codes of missing values stay in the frame.

### The data

| Property              | Statement                                                                                                           | Enforced by                     |
| --------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.          | `read`, the pinned fingerprints |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns. The order of the source is not kept. | `RawData`                       |
| Reproducible shuffle  | With a seed, the same data and seed give the same order. Without one, the order is random.                          | `shuffle_rows`                  |
| One name, one frame   | A dataset name and version give one frame. A variant is another dataset.                                            | cache name, `BaseDataset`       |
| Pinned                | Every downloaded file is checked against a SHA-256 digest.                                                          | `RemoteFile`, `download_file`   |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.                | `tests/downloads/`              |

### The declarations

| Property                | Statement                                                                                                                  | Enforced by                      |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| Declared, not guessed   | Types, roles, levels, positive classes and missing codes are written in the code.                                          | `Column`, `DatasetInfo`          |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                                  | `Column`                         |
| Typed columns           | Every column has a type, unless it is an `identifier`, a `date` or a `text`, and every target has a task.                  | `DatasetInfo`                    |
| Closed vocabularies     | Every `categorical` or `ordinal` column that is not `redundant` has its levels, so an encoding needs no data. (F1)         | `DatasetInfo`                    |
| Stated positive class   | Every binary target has a positive class, so the sign of an explanation is known. (F2)                                     | `DatasetInfo`                    |
| Consistent declarations | A contradictory or wrongly typed declaration raises when it is created. It is never silently reinterpreted.                | `Column`, `DatasetInfo`          |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                                     | dataclasses, `FrozenDict`        |
| Safe features           | No default feature leaks the target, is constant, or is a copy or a function of one other default feature. (F3)            | `feature_names`, a download test |
| Honest about licenses   | `license` states only what the source declares, and every display of it gives the page of the source when it is declared.  | `DatasetInfo`, the displays      |
| Described when known    | A column has the description that a cited source gives. It is never guessed, and it agrees with the rest of the text. (F8) | `Column`, the dataset rules      |

### Verification and errors

| Property                 | Statement                                                                                                                         | Enforced by                      |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                                                    | one method that reads and checks |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.                                   | the same method                  |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                                         | `check_frame`                    |
| No value shown           | A report, a `repr` and an error of `xaidata` give names, types and counts, never a value of the data.                             | `describe_dtype`, `download`     |
| Actionable errors        | A wrong argument raises a `TypeError` or a `ValueError` that names it and says what to give, never an error from inside. (F4, F5) | all public functions             |

### The displays

| Property          | Statement                                                                                              | Enforced by            |
| ----------------- | ------------------------------------------------------------------------------------------------------ | ---------------------- |
| Two forms         | Every display has a `format_*` (plain text) and a `print_*` (`rich`).                                  | `xaidata.display`      |
| Same content      | Both forms show the same values and notes. Only the layout and colors differ.                          | one `Report`           |
| One way to select | A display of several datasets takes their names. A display of one takes the object that it shows. (F5) | `xaidata.display`      |
| Complete overview | The overview shows everything that is declared about each column.                                      | `make_overview_report` |
| Readable          | A long text does not widen a table of plain text. (F6)                                                 | `Table.below`          |
| No side effect    | `format_*` returns a `str` and writes and logs nothing. A display downloads nothing.                   | `xaidata.display`      |

### The disk, the network, the installation and the maintenance

| Property               | Statement                                                                                                  | Enforced by                                 |
| ---------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.          | `get_data_dir`, `DatasetInfo`, `RemoteFile` |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it.        | `BaseDataset`                               |
| No partial file        | The Parquet file is moved in place once complete and checked.                                              | `BaseDataset`                               |
| One file               | After a download, the directory of a dataset has gained one Parquet file and nothing else.                 | `BaseDataset`                               |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.                      | `download_file`, `BaseDataset`              |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                              | `get_data_dir`                              |
| Light                  | Only `xaidata.display` imports an optional library, and a plain install loads every dataset.               | lazy imports, package checks                |
| Cheap datasets         | A new dataset is one class with `info`, `files` and `read`. It gets the checks and displays for free.      | `BaseDataset`, the registry                 |
| Shared reading         | A delimited file is read by one function. A `read` has only what is particular to its source. (F7)         | `xaidata.utils.csv.read_csv`                |
| Documented once        | A fact of the documentation is written in one place, and a table of datasets gives what they declare. (F9) | the guides, an integration test             |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                                   | `import-linter`                             |

Not guaranteed: the correctness of the declarations, the values of a cached file changed by hand, the
availability of a source, the order of the source, unique rows, the immutability of the frame,
functions of several columns (`workingday` of Bike Sharing), and splits other than a random holdout.

## 2. Constraints

1. **Simple and easy to maintain.** No framework and no new layer. A change fixes a property of
   section 1 or removes code.
2. **Breaking changes are fine.** The package is not published on PyPI: no alias, no deprecation.
3. **No new dependency.** `coola` and `polars`, and `rich` as an option.
4. **Adding a dataset stays cheap.** It needs no code for its checks, errors, download or displays.
5. **Versions stay at 1 until the first release.** No change below alters a value, a type or the
   columns of a frame, so the cached files stay valid.
6. **`format_*` stays plain text and `rich` stays optional.**
7. **The layering of `import-linter` is kept.**

## 3. What differs today

`main` passes its unit and integration tests (1552 passed, 5 skipped) with 100% coverage, `ruff`,
`ty` and `lint-imports` **[verified]**. The doctests, the documentation build and the download tests
were not run. The architecture is sound: one class per dataset, one path that reads and checks, one
`Report` per display. It stays. What did not keep up with 8 new datasets is the content of the
declarations, and the code that each dataset repeats.

| #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                  | Status         |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | **14 categorical or ordinal columns have no levels:** `education-num` (Adult), `day` (Bank Marketing), `yr`, `mnth`, `hr`, `weekday`, `weathersit` (Bike Sharing), `decile_score`, `v_decile_score` (COMPAS), `dzclass`, `dzgroup`, `dnr`, `sfdm2` (SUPPORT2) and the target `quality` (Wine Quality). A model cannot size an encoding without the data, and `check` accepts any value of these columns. | **[verified]** |
| F2  | **A binary target may have no positive class.** `DatasetInfo` accepts it. All the registered ones declare it.                                                                                                                                                                                                                                                                                            | **[verified]** |
| F3  | **Two default features of SUPPORT2 carry the same information.** `dzclass` is a function of `dzgroup` on all 9105 rows, which makes the two shape functions of an additive model arbitrary. No test looks for this.                                                                                                                                                                                      | **[verified]** |
| F4  | **A non-`bool` option is read by its truth value.** `feature_names(include_leakage="no")` of COMPAS returns the 20 features with the leaking ones, not the 12 safe ones. `download`, `force`, `exist_ok` and `include_targets` are not checked either. `split_frame(frame, 1)` raises `'int' object is not iterable`.                                                                                    | **[verified]** |
| F5  | **The catalog takes objects and the status takes names.** `format_status(["compas"])` works and `format_catalog(["compas"])` raises `TypeError`. `resolve_infos` exists only for this.                                                                                                                                                                                                                   | **[verified]** |
| F6  | **The overview in plain text is very wide.** Its longest line has 528 characters for Adult, 233 for Bank Marketing, 206 for COMPAS and Communities and Crime, because `levels` and `description` are cells of the table.                                                                                                                                                                                 | **[verified]** |
| F7  | **The reading of a delimited file is written again in most datasets.** `utils.csv.read_csv` reads only a file on the disk, with a header and commas. Five datasets have no header, two another separator and two a marker of null, so nine `read` methods call `pl.read_csv` by themselves. The rule of `custom_datasets.md` says that such an option enters `utils` when a second dataset needs it.     | **[reading]**  |
| F8  | **Covertype has no description of its 54 features,** while its docstring says that `covtype.info` describes the columns.                                                                                                                                                                                                                                                                                 | **[reading]**  |
| F9  | **The documentation drifted.** The table of datasets is written in `README.md` and in the datasets guide. In the guide, "Loading a dataset" sits between the sections of two datasets, which are in no order. The docstring of `xaidata.utils` says that it shuffles and splits, which `core` does. `storage.md` describes a JSON file of an earlier version that no user has.                           | **[reading]**  |

## 4. Target design

The shape does not change:

```text
xaidata.datasets   fetch_dataset(name)    get_dataset_info(name)
xaidata.core       BaseDataset -> RawData -> replace_missing_values, shuffle_rows, split_frame
xaidata.display    make_x_report(obj) -> format_x / print_x
xaidata.utils      read_csv, download_file, read_zip_member, ...
```

```text
download:  download_file -> read -> check_frame -> data-v{version}-{key}.parquet
load:      Parquet file  -> check_frame -> RawData
```

### 4.1 A declaration is enough to build a model (F1, F2)

`DatasetInfo` gains two rules, next to the ones that require a type and a task:

1. A `categorical` or `ordinal` column without the role `redundant` has `levels` (a `pl.Enum` gets
   them from its categories). Redundant columns are exempt: they are never features, and a constant
   one cannot have the two levels that `Column` requires.
2. A target whose task is `binary_classification` has a `positive_class`.

The levels are the ones that the source documents, else the observed ones:

| Column                               | Levels               |
| ------------------------------------ | -------------------- |
| `education-num`                      | 1 to 16              |
| `day`                                | 1 to 31              |
| `yr`, `mnth`, `hr`, `weekday`        | 0-1, 1-12, 0-23, 0-6 |
| `weathersit`                         | 1 to 4               |
| `decile_score`, `v_decile_score`     | 1 to 10              |
| `quality`                            | 0 to 10              |
| `dzclass`, `dzgroup`, `dnr`, `sfdm2` | the observed strings |

No `dtype` changes. The four columns of SUPPORT2 stay strings: a `pl.Enum` would change the frame.
`check_frame` then accepts all the files on the disk **[verified]** (section 6).

### 4.2 No feature twice (F3)

`dzclass` takes the role `redundant`, and so does `adls`, which is a function of `adlsc` (its values
where it is observed, an imputed one where it is missing). The probe of section 6 missed this second
pair. This gives 34 default features of SUPPORT2 instead of 36. The finer column stays, as the
quantity stays and not its binning for COMPAS.

The property becomes testable, so it is tested: one test in `tests/downloads/`, over
`list_datasets()`, fails if a default feature is a function of one other default feature. A pair of
near-unique columns is skipped, since any column is then a function of the other. A new dataset gets
this check without writing it.

The property is about **one** other column. `workingday` of Bike Sharing is a function of `weekday`
and `holiday` together **[verified]**. It stays a feature, as in the papers that use this dataset.

### 4.3 Arguments (F4)

One `coola.validation.validate_isinstance` per option, no new validator:

| Argument                 | Functions                                               |
| ------------------------ | ------------------------------------------------------- |
| `include_leakage`        | `DatasetInfo.feature_names`                             |
| `include_targets`        | `replace_missing_values`                                |
| `download`, `force`      | `BaseDataset.fetch` and `download`, `download_datasets` |
| `exist_ok`               | `register_dataset`                                      |
| `sizes` is an `Iterable` | `split_frame`                                           |

`fetch_dataset` and `RawData.feature_names` call these, so they need nothing.

### 4.4 Displays (F5, F6)

```python
format_catalog(names=None)  # was: format_catalog(infos=None)
print_catalog(names=None, *, console=None)
format_status(names=None, *, data_dir=None)  # unchanged
```

`make_catalog_report` uses `resolve_names`, as the status does, and `resolve_infos` is removed. A
custom dataset is shown once it is registered. `format_overview` and `format_summary` keep taking an
object, so an unregistered `DatasetInfo` can still be shown.

The overview lists `levels` and `description` in `Table.below`, which plain text writes under the
table and `rich` ignores. `to_text` skips an empty cell. The table of Adult then has 61 characters
**[verified]**. A list of levels stays one long line, under the table.

### 4.5 One reader (F7)

```python
def read_csv(
    source: Path | bytes,  # bytes: a member of an archive
    schema: Mapping[str, pl.DataType],  # without header: the columns, in the order of the file
    *,
    has_header: bool = True,
    separator: str = ",",
    null_values: str | None = None,
) -> pl.DataFrame: ...
```

The `read` of a dataset becomes what is particular to it:

```python
def read(self, paths):
    schema = {name: self.info.schema[name] for name in COLUMNS}
    content = read_zip_member(paths[FILENAME], MEMBER)
    return read_csv(content, schema, has_header=False)
```

Abalone, Bank Marketing, Bike Sharing, California Housing, Communities and Crime, Covertype, SUPPORT2
and Wine Quality use it. Adult keeps its own reading, because it strips spaces and a dot before the
cast. Nothing is added for one dataset. The frames must not change, which the download tests verify.
The class of the error of `polars` for an unreadable number can change, so the `Raises:` sections
are updated.

### 4.6 Declarations and documentation (F8, F9)

- Covertype takes the descriptions and units of `covtype.info`.
- The datasets guide holds the only table. `README.md` links to it, and
  `tests/integration/test_documented_datasets.py` checks one document.
- The guide lists "Loading a dataset" first, then the datasets by name.
- The docstring of `xaidata.utils` and the last sentence of `storage.md` are corrected.
- `docs/dev/architecture.md` and `custom_datasets.md` give the rules of §4.1 and the reader.

### 4.7 Kept on purpose

- **One class per dataset**, with an abstract `read` and a module of constants. A declaration in a
  data file would need a loader, a schema and its errors, and would lose the type check.
- **The explicit registry and exports.** A new dataset is named in two lists. Discovery by import
  would save two lines and hide what exists.
- **The canonical order**, so equality does not depend on a source.
- **`download_file`**, with its retries and redaction: custom datasets can use signed URLs.
- **`RawData.feature_names` and `target_names`**, which select columns of `frame`.
- **`Report`, `Table`, `Cell`** and the five pairs of displays.

## 5. Public API after the change

| Today                                                        | Target                                          |
| ------------------------------------------------------------ | ----------------------------------------------- |
| `DatasetInfo` accepts a categorical without levels           | `ValueError`                                    |
| `DatasetInfo` accepts a binary target without positive class | `ValueError`                                    |
| a truthy string or number is a `True` option                 | `TypeError`                                     |
| `format_catalog(infos)`, `print_catalog(infos)`              | `format_catalog(names)`, `print_catalog(names)` |
| `display.stats.resolve_infos`                                | removed                                         |
| `read_csv(path, schema)`                                     | also `bytes`, no header, separator, nulls       |
| 36 default features of SUPPORT2                              | 34                                              |

Unchanged: `fetch_dataset`, `download_datasets`, `get_dataset_class`, `get_dataset_info`,
`list_datasets`, `register_dataset`, `BaseDataset`, `RawData`, `Column`, `CheckReport`,
`shuffle_rows`, `split_frame`, the frames and the cached files.

## 6. Evidence

Probes on the files of the 12 datasets:

| Probe                                                    | Result                                                         |
| -------------------------------------------------------- | -------------------------------------------------------------- |
| `check_frame` with the levels of §4.1 added              | passes for the 6 datasets concerned                            |
| Function of one other default feature, all datasets      | one pair, near-unique columns apart: `dzgroup` gives `dzclass` |
| Constant default features                                | none                                                           |
| Overview with `levels` and `description` under the table | table of Adult 61, Bank Marketing 56, COMPAS 71 characters     |
| The same, with the current `to_text`                     | 85 empty lines for COMPAS, hence the skip of §4.4              |
| `load` time                                              | at most 267 ms (Covertype), no change needed for performance   |

## 7. Changes to reach the target state

One branch and one pull request per step (`CLAUDE.md`). Each step updates the docstrings, the guides,
`uguide/properties.md` (section 1) and the tests.

| Step | Branch                            | Change                | Findings | Breaking | After | PR   |
| ---- | --------------------------------- | --------------------- | -------- | -------- | ----- |------|
| 1    | `bugfix/check-boolean-options`    | §4.3                  | F4       | yes      |       | #193 |
| 2    | `bugfix/make-dzclass-redundant`   | §4.2, role and test   | F3       | yes      |       | #194 |
| 3    | `feat/declare-all-levels`         | §4.1, levels          | F1       | no       |       | #195 |
| 4    | `feat/require-levels`             | §4.1, the two rules   | F1, F2   | yes      | 3     | #196 |
| 5    | `refactor/share-csv-reader`       | §4.5                  | F7       | no       |       | #198 |
| 6    | `feat/catalog-by-names`           | §4.4, catalog         | F5       | yes      |       | #199 |
| 7    | `feat/readable-overview`          | §4.4, overview        | F6       | no       |       |      |
| 8    | `docs/describe-covertype-columns` | §4.6, descriptions    | F8       | no       |       |      |
| 9    | `docs/simplify-dataset-guide`     | §4.6, the other items | F9       | no       |       |      |

Steps 1 and 2 come first: they fix results that can be wrong without any message.

## 8. Tests and gates

The conventions of `CLAUDE.md` apply. Every step keeps 100% coverage and passes `ruff`, `ty`,
`lint-imports`, `inv test.doctest` and `inv doc.build`. A regression test of each defect fails
without its fix.

- **Declarations:** one test per new rule, with a `match`; a redundant column without levels and a
  multiclass target without positive class are accepted; every registered declaration is accepted.
- **Levels:** the levels of each column of §4.1 as a literal.
- **Features:** the download test of §4.2 fails on `main` for SUPPORT2.
- **Arguments:** one test per function and argument of §4.3, and a check that nothing is downloaded
  for `download="no"`.
- **Reader:** one unit test per option, for a path and for bytes; `inv test.downloads` for step 5.
- **Displays:** the whole text of a small overview as a literal, with an empty description.

## 9. Decisions for the maintainers

**D1. Require levels, or only declare them?** _Recommended: require,_ so a new dataset cannot forget
them. The cost is for a custom dataset with a large vocabulary, which can use `pl.Enum`, or `mixed`.

**D2. Require a positive class?** _Recommended: yes,_ it is one argument. Alternative: keep it
optional and drop the property.

**D3. Is `workingday` redundant?** _Recommended: no,_ see §4.2. A test of functions of several
columns would be slow and would flag chance relations on small datasets.

**D4. Remove the table of `README.md`?** _Recommended: yes._ Alternative: keep both, since the test
checks them, and weaken "Documented once".

**D5. Add `features` and `target` accessors to `RawData`?** _Recommended: no._
`raw.frame.select(raw.feature_names())` is one line and shows which features are used.

**D6. Stratified or fractional splits?** _Recommended: no._ The protocol of a paper belongs to the
experiment.

## 10. Not covered

- **New datasets.** The package has 7 of the 10 core benchmarks of
  [the catalog](../knowledge/nam_dataset_catalog.md). MIMIC-II and MIMIC-III need credentials, which
  are not supported. Telco Customer Churn is the one left, and its license is unclear.
- **Variants that papers use,** such as the white wines alone or the COMPAS filter of ProPublica:
  another dataset, when an experiment needs it.
- **Judgements on single columns,** such as whether `fnlwgt` of Adult or the COMPAS scores should be
  features.
- **Preprocessing:** encodings, tensors, other splits.
- **A command line, and removing old cache files.**
- The workflows, `.make/`, `dev/`, `tasks.py` and the other documents of `review/` were not reviewed.
