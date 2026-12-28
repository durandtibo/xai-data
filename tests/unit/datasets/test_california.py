from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import polars as pl
import pytest
from coola.utils.imports import MissingPackageError

from tests.conftest import sklearn_available
from xaidata.datasets import CaliforniaHousingDataset
from xaidata.utils.imports import is_sklearn_available

if TYPE_CHECKING:
    from pathlib import Path

if is_sklearn_available():
    import numpy as np
    import sklearn.datasets


def make_bunch() -> SimpleNamespace:
    return SimpleNamespace(
        data=np.array([[1.0, 2.0], [3.0, 4.0]]),
        target=np.array([0.5, 1.5]),
        feature_names=["MedInc", "HouseAge"],
    )


##############################################
#     Tests for CaliforniaHousingDataset     #
##############################################


def test_california_housing_dataset_path(tmp_path: Path) -> None:
    assert CaliforniaHousingDataset(data_dir=tmp_path).path == tmp_path / "california_housing"


def test_california_housing_dataset_source() -> None:
    assert CaliforniaHousingDataset.info.source == "sklearn.datasets.fetch_california_housing"


@sklearn_available
def test_california_housing_dataset_read(tmp_path: Path) -> None:
    dataset = CaliforniaHousingDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    with patch.object(sklearn.datasets, "fetch_california_housing", return_value=make_bunch()):
        frame = dataset.read({})
    assert frame.equals(
        pl.DataFrame({"MedInc": [1.0, 3.0], "HouseAge": [2.0, 4.0], "MedHouseVal": [0.5, 1.5]})
    )


@sklearn_available
def test_california_housing_dataset_read_temporary_cache(tmp_path: Path) -> None:
    homes: list[Path] = []

    def fetch(**kwargs: Any) -> SimpleNamespace:
        homes.append(tmp_path.joinpath(kwargs["data_home"]))
        return make_bunch()

    dataset = CaliforniaHousingDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    with patch.object(sklearn.datasets, "fetch_california_housing", side_effect=fetch):
        dataset.read({})
    assert homes[0].parent == dataset.path
    assert not homes[0].exists()


def test_california_housing_dataset_read_without_sklearn() -> None:
    with (
        patch("xaidata.utils.imports.is_sklearn_available", return_value=False),
        pytest.raises(MissingPackageError, match=r"'sklearn' package is required"),
    ):
        CaliforniaHousingDataset().read({})
