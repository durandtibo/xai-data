# GitHub Actions guidelines

## Workflows

| File                       | Role                                         | Trigger                               |
| -------------------------- | -------------------------------------------- | ------------------------------------- |
| `ci.yaml`                  | Entry point of the checks                    | pull request, push to `main`, nightly |
| `ci-build.yaml`            | Build, install and check the package         | called by `ci.yaml`, manual           |
| `ci-cyclic-imports.yaml`   | Check for cyclic imports                     | called by `ci.yaml`, manual           |
| `ci-doctest.yaml`          | Run the doctests and build the documentation | called by `ci.yaml`, manual           |
| `ci-downloads.yaml`        | Download every dataset from its source       | weekly (Monday), manual               |
| `ci-format.yaml`           | Check the format and lint                    | called by `ci.yaml`, manual           |
| `ci-pre-commit.yaml`       | Run the pre-commit hooks                     | called by `ci.yaml`, manual           |
| `ci-test.yaml`             | Run the unit and integration tests           | called by `ci.yaml`                   |
| `ci-type-checking.yaml`    | Check the types                              | called by `ci.yaml`, manual           |
| `ci-verify-workflows.yaml` | Lint the workflows                           | pull request, push to `main`, manual  |
| `lib-get-test-matrix.yaml` | Compute the Python and OS matrices           | called by `ci.yaml`, manual           |

## Conventions

- The file name starts with a prefix that gives the role of the workflow: `ci-` for the checks and
  `lib-` for the reusable helpers.
- Each workflow has a header comment that says what it does and when it runs.
- `permissions: {}` at the workflow level and the minimum permissions on every job.
- `timeout-minutes` on every job.
- Actions are pinned to a commit SHA with a `# ratchet:` comment.
