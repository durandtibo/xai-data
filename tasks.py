r"""Define the tasks that are executed with invoke."""

from __future__ import annotations

from invoke import Context, Task
from invoke_tasklib import make_ns

__all__ = ["ns"]

ns = make_ns()


def downloads(c: Context) -> None:
    r"""Download every dataset from its source and check it.

    Args:
        c: The context of ``invoke``, which runs the command.

    Example:
        ```pycon
        >>> from invoke import Context
        >>> from tasks import downloads
        >>> downloads(Context())  # doctest: +SKIP

        ```
    """
    c.run(
        "python -m pytest tests/downloads",
        env={"XAIDATA_TEST_DOWNLOADS": "1"},
        pty=True,
    )


ns.collections["test"].add_task(Task(downloads, name="downloads"))
