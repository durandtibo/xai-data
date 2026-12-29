from __future__ import annotations

from unittest.mock import Mock

from tasks import downloads, ns

###############################
#     Tests for downloads     #
###############################


def test_downloads() -> None:
    context = Mock()
    downloads(context)
    context.run.assert_called_once_with(
        "python -m pytest tests/downloads", env={"XAIDATA_TEST_DOWNLOADS": "1"}, pty=True
    )


def test_downloads_is_a_task_of_the_test_collection() -> None:
    assert ns.collections["test"].tasks["downloads"].body is downloads
