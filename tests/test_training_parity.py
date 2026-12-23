"""Full training runs, compared step by step with PyTorch."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import compare_pytorch  # noqa: E402


def test_training_matches_pytorch_on_real_digits() -> None:
    result = compare_pytorch.compare(epochs=2)
    assert result.max_loss_gap < 1e-10
    assert result.max_weight_gap < 1e-10
    assert result.same_predictions


def test_comparison_detects_a_slightly_wrong_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    class SlightlyWrong(compare_pytorch.optim.AdamW):
        def __init__(self, params, lr):
            super().__init__(params, lr=lr, eps=1e-7)  # PyTorch uses 1e-8

    monkeypatch.setattr(compare_pytorch.optim, "AdamW", SlightlyWrong)
    assert compare_pytorch.compare(epochs=1).max_loss_gap > 1e-8
