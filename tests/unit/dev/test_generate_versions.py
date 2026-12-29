from __future__ import annotations

import importlib.util
import json
import runpy
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator

SCRIPT = Path(__file__).resolve().parents[3] / "dev" / "generate_versions.py"
SPEC = importlib.util.spec_from_file_location("generate_versions", SCRIPT)
assert SPEC is not None
assert SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

MINORS = ["2.0", "2.1", "2.2", "2.3", "2.4"]


@pytest.fixture
def feu_mocks() -> Generator[dict[str, Mock]]:
    r"""Patch the ``feu`` functions used by
    ``fetch_package_versions``."""
    mocks = {
        "read_pyproject_bounds": Mock(return_value={"bounds": 1}),
        "fetch_feu_package_versions": Mock(return_value={"rich": ["15.0"], "coola": ["2.0"]}),
        "fetch_latest_versions": Mock(return_value=MINORS),
        "get_package_bounds": Mock(return_value=Mock(lower="2.0")),
    }
    with patch.multiple(module, **mocks):
        yield mocks


############################################
#     Tests for fetch_package_versions     #
############################################


@pytest.mark.usefixtures("feu_mocks")
def test_fetch_package_versions(tmp_path: Path) -> None:
    assert module.fetch_package_versions(tmp_path) == {
        "coola": ["2.0"],
        "polars": ["2.0", "2.3", "2.4"],
        "rich": ["15.0"],
    }


@pytest.mark.usefixtures("feu_mocks")
def test_fetch_package_versions_sorted_by_name(tmp_path: Path) -> None:
    assert list(module.fetch_package_versions(tmp_path)) == ["coola", "polars", "rich"]


def test_fetch_package_versions_keeps_latest_when_it_is_sampled(
    tmp_path: Path, feu_mocks: dict[str, Mock]
) -> None:
    feu_mocks["fetch_latest_versions"].return_value = MINORS[:4]
    assert module.fetch_package_versions(tmp_path)["polars"] == ["2.0", "2.3"]


def test_fetch_package_versions_reads_pyproject_of_base_dir(
    tmp_path: Path, feu_mocks: dict[str, Mock]
) -> None:
    module.fetch_package_versions(tmp_path)
    feu_mocks["fetch_feu_package_versions"].assert_called_once_with(
        tmp_path / "pyproject.toml", include_lower_bound=True
    )


def test_fetch_package_versions_fetches_minors_from_lower_bound(
    tmp_path: Path, feu_mocks: dict[str, Mock]
) -> None:
    module.fetch_package_versions(tmp_path)
    feu_mocks["fetch_latest_versions"].assert_called_once_with(
        "polars", group="minor", lower="2.0", include_lower_bound=True
    )


##########################
#     Tests for main     #
##########################


def test_main_saves_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "dev" / "config" / "package_versions.json"
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "dev" / "generate_versions.py"))
    with patch.object(module, "fetch_package_versions", return_value={"rich": ["15.0"]}):
        module.main()
    assert json.loads(path.read_text()) == {"rich": ["15.0"]}


def test_main_overwrites_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "dev" / "config" / "package_versions.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"old": ["0.1"]}')
    monkeypatch.setattr(module, "__file__", str(tmp_path / "dev" / "generate_versions.py"))
    with patch.object(module, "fetch_package_versions", return_value={"rich": ["15.0"]}):
        module.main()
    assert json.loads(path.read_text()) == {"rich": ["15.0"]}


def test_run_as_a_script() -> None:
    with (
        patch("feu.version.read_pyproject_bounds", return_value={}),
        patch("feu.version.fetch_package_versions", return_value={}),
        patch("feu.version.fetch_latest_versions", return_value=MINORS),
        patch("feu.version.get_package_bounds", return_value=Mock(lower="2.0")),
        patch("feu.utils.io.save_json") as save_json,
    ):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    save_json.assert_called_once_with(
        {"polars": ["2.0", "2.3", "2.4"]},
        SCRIPT.parent / "config" / "package_versions.json",
        exist_ok=True,
    )
