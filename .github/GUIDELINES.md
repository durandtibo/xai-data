# GitHub Actions guidelines

## Workflows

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

The composite actions are in `.github/actions/`: `setup-doc-deploy` (configure git for `mike`) and
`verify-installed-package` (run `tests/package/checks.py`).

## Conventions

- The file name starts with a prefix that gives the role of the workflow: `ci-` for the checks,
  `lib-` for the reusable helpers, `nightly-` for the tests of the published package, `release-`
  for publishing, `security-` for supply-chain scanning and `bot-` for the automation that opens
  pull requests.
- Each workflow has a header comment that says what it does and when it runs.
- `permissions: {}` at the workflow level and the minimum permissions on every job.
- `timeout-minutes` on every job.
- Actions are pinned to a commit SHA with a `# ratchet:` comment.
- The Python versions and OS come from `durandtibo/workflow-config-action`, and the name and extras
  of the package from `durandtibo/extract-pyproject-metadata-action`.

## Setup of the repository

- The `bot-` workflows and `security-scorecard.yaml` use the secrets `TIBOT_CLIENT_ID` and
  `TIBOT_APP_PRIVATE_KEY` of a GitHub App installed on the repository, and `CI_BOT_EMAIL`.
- The documentation is pushed to the `gh-pages` branch: enable GitHub Pages on it to serve it.
- `release-pypi.yaml` needs a GitHub environment `pypi` registered as a PyPI Trusted Publisher.
- `nightly-package.yaml` is skipped until the repository variable `PACKAGE_ON_PYPI` is `true`. Set
  it after the first release.
