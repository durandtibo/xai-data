from __future__ import annotations

import copy
import pickle

import pytest

from xaidata.utils.mapping import FrozenDict

################################
#     Tests for FrozenDict     #
################################


def test_frozen_dict_getitem() -> None:
    assert FrozenDict({"a": 1})["a"] == 1


def test_frozen_dict_missing_key() -> None:
    with pytest.raises(KeyError, match=r"b"):
        FrozenDict({"a": 1})["b"]


def test_frozen_dict_keeps_the_order() -> None:
    assert list(FrozenDict({"b": 1, "a": 2})) == ["b", "a"]


@pytest.mark.parametrize(("data", "length"), [({}, 0), ({"a": 1, "b": 2}, 2)])
def test_frozen_dict_len(data: dict[str, int], length: int) -> None:
    assert len(FrozenDict(data)) == length


def test_frozen_dict_no_assignment() -> None:
    mapping = FrozenDict({"a": 1})
    with pytest.raises(TypeError, match=r"does not support item assignment"):
        mapping["a"] = 2  # ty: ignore[invalid-assignment]
    assert mapping == {"a": 1}


def test_frozen_dict_copies_the_input() -> None:
    data = {"a": 1}
    mapping = FrozenDict(data)
    data["b"] = 2
    assert mapping == {"a": 1}


def test_frozen_dict_equality_ignores_the_order() -> None:
    assert FrozenDict({"a": 1, "b": 2}) == FrozenDict({"b": 2, "a": 1})


def test_frozen_dict_not_equal() -> None:
    assert FrozenDict({"a": 1}) != FrozenDict({"a": 2})


def test_frozen_dict_repr() -> None:
    assert repr(FrozenDict({"a": 1})) == "FrozenDict({'a': 1})"


def test_frozen_dict_pickle() -> None:
    mapping = FrozenDict({"b": 1, "a": 2})
    assert pickle.loads(pickle.dumps(mapping)) == mapping  # noqa: S301


def test_frozen_dict_deepcopy() -> None:
    mapping = FrozenDict({"a": [1]})
    copied = copy.deepcopy(mapping)
    copied["a"].append(2)
    assert mapping == {"a": [1]}


def test_frozen_dict_hash_ignores_the_order() -> None:
    assert hash(FrozenDict({"a": 1, "b": 2})) == hash(FrozenDict({"b": 2, "a": 1}))


def test_frozen_dict_hash_unhashable_value() -> None:
    with pytest.raises(TypeError, match=r"unhashable type: 'list'"):
        hash(FrozenDict({"a": []}))
