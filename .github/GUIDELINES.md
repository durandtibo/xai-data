# GitHub Actions workflows

This directory holds every workflow for the repository. There are no
subdirectories: GitHub only discovers workflows placed directly under
`workflows`, so reusable workflows live here too, alongside the
top-level ones that trigger on events.

## Naming convention

Every file is prefixed by what it does:

| Prefix      | Purpose                                                                                       |
| ----------- | --------------------------------------------------------------------------------------------- |
| `ci-`       | Quality/test checks, most of them reusable workflows called from `workflows/ci.yaml`.         |
| `lib-`      | Reusable workflows that compute an output for other workflows (test matrix, metadata).        |
| `bot-`      | Scheduled automation, mostly opening pull requests as the `ci-bot` GitHub App.                |
| `nightly-`  | Scheduled checks against the _published_ PyPI package (`ci-*` checks the repository source).  |
| `release-`  | Publishing: PyPI package, GitHub release assets, documentation.                               |
| `security-` | Supply-chain/security scanning (Scorecard, dependency review, dependency audit).              |

`workflows/ci.yaml` is the entry point for pull requests and pushes to `main`; it fans out
to the `ci-*.yaml` reusable workflows so each check can also be run on its own.

Two `ci-*` workflows are deliberately _not_ called from `ci.yaml`, each with its own trigger:
`ci-downloads.yaml` runs weekly, because a check that depends on the sources of the datasets would
make pull requests flaky; `ci-verify-workflows.yaml` lints the workflows themselves.

## Catalogue of the workflows

| File                                 | Role                                                     | Trigger                                                  |
| ------------------------------------ | -------------------------------------------------------- | -------------------------------------------------------- |
| `ci.yaml`                            | Entry point of the checks                                | pull request, push to `main`, nightly, manual            |
| `ci-build.yaml`                      | Build, install and check the package, and test the sdist | called by `ci.yaml`                                      |
| `ci-cyclic-imports.yaml`             | Check for cyclic imports                                 | called by `ci.yaml`, manual                              |
| `ci-doctest.yaml`                    | Run the doctests and build the documentation             | called by `ci.yaml`, manual                              |
| `ci-downloads.yaml`                  | Download the datasets and compare their sources          | weekly (Monday), manual                                  |
| `ci-format.yaml`                     | Check the format and lint                                | called by `ci.yaml`, manual                              |
| `ci-pre-commit.yaml`                 | Run the pre-commit hooks                                 | called by `ci.yaml`, manual                              |
| `ci-test.yaml`                       | Run the unit and integration tests                       | called by `ci.yaml`                                      |
| `ci-test-deps.yaml`                  | Test each dependency with its supported versions         | called by `ci.yaml`                                      |
| `ci-test-code-dep.yaml`              | Test the code with the versions of one dependency        | called by `ci-test-deps.yaml`                            |
| `ci-type-checking.yaml`              | Check the types                                          | called by `ci.yaml`, manual                              |
| `ci-verify-workflows.yaml`           | Lint the workflows                                       | pull request, push to `main`, manual                     |
| `lib-get-test-matrix.yaml`           | Compute the Python and OS matrices                       | called by other workflows, manual                        |
| `lib-get-package-extras.yaml`        | Read the name and extras from `pyproject.toml`           | called by other workflows, manual                        |
| `lib-get-package-versions.yaml`      | Read the dependency versions to test                     | called by other workflows, manual                        |
| `nightly-package.yaml`               | Test the package published on PyPI                       | nightly, manual                                          |
| `nightly-test-package.yaml`          | Test the installed PyPI package                          | called by `nightly-package.yaml`                         |
| `nightly-test-package-dep.yaml`      | Test it with the versions of one dependency              | called by `nightly-package.yaml`                         |
| `nightly-test-package-extras.yaml`   | Check that each extra installs                           | called by `nightly-package.yaml`                         |
| `release-pypi.yaml`                  | Sign, attest and publish the package to PyPI             | version tag, manual                                      |
| `release-docs.yaml`                  | Deploy the documentation of the stable version           | version tag, manual                                      |
| `release-docs-dev.yaml`              | Deploy the documentation of the development version      | push to `main`, manual                                   |
| `release-docs-publish.yaml`          | Build and deploy the documentation                       | called by the two previous workflows                     |
| `security-audit.yaml`                | Audit the locked dependencies                            | weekly (Monday), manual                                  |
| `security-dependency-review.yaml`    | Review the dependencies of a pull request                | pull request                                             |
| `security-scorecard.yaml`            | OSSF Scorecard analysis                                  | weekly, push to `main`, branch protection change, manual |
| `bot-cancel-stale-queued-runs.yaml`  | Cancel the runs queued for too long                      | hourly, manual                                           |
| `bot-format-files.yaml`              | Format the files and open a pull request                 | weekly (Friday), manual                                  |
| `bot-generate-package-versions.yaml` | Update `dev/config/package_versions.json`                | weekly (Thursday), manual                                |
| `bot-pin-action.yaml`                | Pin the actions to a commit SHA                          | weekly (Wednesday), manual                               |
| `bot-pre-commit-autoupdate.yaml`     | Update the pre-commit hooks                              | weekly (Tuesday), manual                                 |
| `bot-sync-shared-makefile.yaml`      | Sync the shared Makefile subtree                         | weekly (Wednesday), manual                               |
| `bot-update-deps.yaml`               | Update `uv.lock` and open a pull request                 | weekly (Saturday), manual                                |

## Composite actions vs. reusable workflows

- **`.github/actions/*`** (composite actions): used when the shared unit is a handful of _steps_
  inside a single job: `setup-doc-deploy` (configure git for `mike`) and
  `verify-installed-package` (run `tests/package/checks.py`). Composite actions cannot produce a
  job-level output usable in a `strategy.matrix`.
- **`.github/workflows/lib-*.yaml`** (reusable workflows): used when the output needs to feed a
  matrix, or when the shared logic is naturally a whole job.

When adding new duplication, prefer extending an existing composite action or reusable workflow
over copy-pasting steps.

## Conventions applied to every workflow

- **Header**: a comment that says what the workflow does and when it runs.
- **Action pinning**: every action is pinned to a full commit SHA with a trailing
  `# ratchet:owner/repo@vX.Y.Z` comment, maintained by `workflows/bot-pin-action.yaml`. Local
  composite actions are referenced by path.
- **Permissions**: `permissions: {}` at the workflow level, and the minimum permissions on every
  job.
- **Timeouts**: every job that runs steps sets `timeout-minutes`, sized to what the job does.
- **Runners**: `ubuntu-slim` for lightweight jobs without Python tooling; otherwise
  `ubuntu-latest`, or the OS matrix under test.

## Shared configuration

- The Python versions and OS matrix is the default config of
  `durandtibo/workflow-config-action`, read by `lib-get-test-matrix.yaml`. The test matrices use
  the standard Python versions only, because `polars` has no wheel for the free-threaded builds.
- The name and extras of the package are read from `pyproject.toml` by
  `durandtibo/extract-pyproject-metadata-action` (`lib-get-package-extras.yaml`).
- `dev/config/package_versions.json` holds the dependency versions to test, read by
  `lib-get-package-versions.yaml` and updated by `bot-generate-package-versions.yaml`.

## Validating changes to this directory

`workflows/ci-verify-workflows.yaml` lints the workflows. Locally, run `actionlint` before pushing.

## Setup of the repository

- The `bot-` workflows and `security-scorecard.yaml` use the secrets `TIBOT_CLIENT_ID` and
  `TIBOT_APP_PRIVATE_KEY` of a GitHub App installed on the repository, and `CI_BOT_EMAIL`.
- The documentation is pushed to the `gh-pages` branch: enable GitHub Pages on it to serve it.
- `release-pypi.yaml` needs a GitHub environment `pypi` registered as a PyPI Trusted Publisher.
- `nightly-package.yaml` is skipped until the repository variable `PACKAGE_ON_PYPI` is `true`. Set
  it after the first release.
