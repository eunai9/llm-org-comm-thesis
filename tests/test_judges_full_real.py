from __future__ import annotations

from thesis.analysis.judges_full_real import _effect, judges_for, shuffled
from thesis.judge.prompt import JudgeItem


def _items(ids: list[str]) -> list[JudgeItem]:
    return [JudgeItem(item_id=i, text="x", is_generated=False, source_id=i) for i in ids]


def test_shuffled_order_does_not_depend_on_input_order() -> None:
    ids = [f"m{i}" for i in range(50)]
    first = [item.item_id for item in shuffled(_items(ids))]
    second = [item.item_id for item in shuffled(_items(list(reversed(ids))))]
    assert first == second
    assert sorted(first) == sorted(ids)
    assert first != sorted(ids)


def test_effect_bolds_only_significant_cells() -> None:
    assert _effect({"coefficient": 0.24, "p": 0.168}) == "+0.24 (p=.168)"
    assert _effect({"coefficient": -0.42, "p": 0.0001}) == "**-0.42 (p<.001)**"


def test_tone_has_two_judges_and_layer1_one() -> None:
    assert len(judges_for("tone")) == 2
    assert judges_for("layer1") == ("openai/gpt-oss-120b@low",)
