r"""Test the real download of Credit Card Fraud.

It needs the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_credit_card_fraud

if TYPE_CHECKING:
    from pathlib import Path

#############################################
#     Tests for fetch_credit_card_fraud     #
#############################################


@downloads_enabled
def test_fetch_credit_card_fraud_frame(tmp_path: Path) -> None:
    frame = fetch_credit_card_fraud(data_dir=tmp_path).frame
    assert frame.shape == (284807, 31)
    assert frame.columns == ["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"]
    assert frame["Class"].sum() == 492
