from __future__ import annotations

import runpy
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import Mock, patch

import polars as pl
import pytest
from coola.utils.imports import is_rich_available
from examples.datasets_overview import main, show_dataset

from tests.conftest import rich_available
from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

if is_rich_available():
    from rich.console import Console

SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "datasets_overview.py"


class ToyDataset(BaseDataset):
    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64, "numerical")}
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (
        RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),
    )

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        return pl.read_csv(paths["data.csv"])


def make_toy_dataset(data_dir: Path, frame: pl.DataFrame) -> ToyDataset:
    dataset = ToyDataset(data_dir=data_dir)
    dataset.path.mkdir(parents=True)
    frame.write_parquet(dataset.cache_path)
    return dataset


def make_console() -> Console:
    return Console(file=StringIO(), width=200)


def read_output(console: Console) -> str:
    file = console.file
    assert isinstance(file, StringIO)
    return file.getvalue()


##################################
#     Tests for show_dataset     #
##################################


@rich_available
def test_show_dataset_shows_the_check_report(tmp_path: Path) -> None:
    console = make_console()
    show_dataset(make_toy_dataset(tmp_path, pl.DataFrame({"x": [1]})), console=console)
    assert "toy: 5 of 5 checks passed" in read_output(console)


@rich_available
def test_show_dataset_shows_the_summary(tmp_path: Path) -> None:
    console = make_console()
    show_dataset(make_toy_dataset(tmp_path, pl.DataFrame({"x": [1]})), console=console)
    assert "1 rows, 1 columns" in read_output(console)


@rich_available
def test_show_dataset_failed_check_has_no_summary(tmp_path: Path) -> None:
    console = make_console()
    show_dataset(make_toy_dataset(tmp_path, pl.DataFrame({"y": [1]})), console=console)
    assert "duplicated rows" not in read_output(console)


@rich_available
def test_show_dataset_not_downloaded_writes_nothing(tmp_path: Path) -> None:
    console = make_console()
    show_dataset(ToyDataset(data_dir=tmp_path), console=console)
    assert read_output(console) == ""


@pytest.fixture
def mock_download() -> Generator[Mock]:
    with patch("examples.datasets_overview.download_datasets") as mock:
        yield mock


##########################
#     Tests for main     #
##########################


@rich_available
@pytest.mark.usefixtures("mock_download")
def test_main_shows_the_catalog(tmp_path: Path) -> None:
    console = make_console()
    main(data_dir=tmp_path, console=console)
    assert "fico_heloc" in read_output(console)


@rich_available
@pytest.mark.usefixtures("mock_download")
def test_main_shows_the_status(tmp_path: Path) -> None:
    console = make_console()
    main(data_dir=tmp_path, console=console)
    assert "dataset status: 0 of 4 downloaded" in read_output(console)


@rich_available
@pytest.mark.usefixtures("mock_download")
def test_main_shows_the_overview_of_each_dataset(tmp_path: Path) -> None:
    console = make_console()
    main(data_dir=tmp_path, console=console)
    assert "dataset fico_heloc" in read_output(console)


@rich_available
@pytest.mark.usefixtures("mock_download")
def test_main_shows_the_datasets_on_the_disk(tmp_path: Path) -> None:
    make_toy_dataset(tmp_path, pl.DataFrame({"x": [1]}))
    console = make_console()
    with (
        patch("examples.datasets_overview.list_datasets", return_value=("toy",)),
        patch("examples.datasets_overview.get_dataset_class", return_value=ToyDataset),
    ):
        main(data_dir=tmp_path, console=console)
    assert "toy: 5 of 5 checks passed" in read_output(console)


@rich_available
def test_main_downloads_the_datasets(tmp_path: Path, mock_download: Mock) -> None:
    main(data_dir=tmp_path, console=make_console())
    mock_download.assert_called_once_with(data_dir=tmp_path)


@rich_available
def test_run_as_a_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_DATA_DIR", str(tmp_path))
    # The ``.env`` file of the developer must not give the data directory.
    with patch("dotenv.load_dotenv"), patch("xaidata.datasets.download_datasets") as mock:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    mock.assert_called_once_with(data_dir=str(tmp_path))


@rich_available
def test_run_as_a_script_loads_the_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_DATA_DIR")

    def load(path: str) -> None:
        monkeypatch.setenv("XAI_DATA_DIR", f"from-{path}")

    with (
        patch("dotenv.load_dotenv", side_effect=load),
        patch("xaidata.datasets.download_datasets", side_effect=KeyboardInterrupt("stop")) as mock,
        pytest.raises(KeyboardInterrupt, match=r"stop"),
    ):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    mock.assert_called_once_with(data_dir="from-.env")


@rich_available
def test_run_as_a_script_without_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_DATA_DIR")
    with patch("dotenv.load_dotenv"), pytest.raises(KeyError, match=r"XAI_DATA_DIR"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
