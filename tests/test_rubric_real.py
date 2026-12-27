from __future__ import annotations

from pathlib import Path

import pandas as pd

from thesis.analysis.rubric_real import (
    MEASURES,
    REAL,
    REAL_SOURCE,
    build_items,
    compare_with_real,
)


def _pairs(path: Path, model: str, n: int) -> Path:
    pd.DataFrame(
        {
            "cell_id": [f"{model}__p{i}__m{i}" for i in range(n)],
            "stimulus_text": [f"incoming {i}" for i in range(n)],
            "generated_reply": [f"{model} reply {i}" for i in range(n)],
            "real_reply_body_recleaned": [f"real reply {i}" for i in range(n)],
        }
    ).to_parquet(path)
    return path


def test_build_items_adds_real_replies_once_with_context(tmp_path: Path) -> None:
    writers = {
        REAL_SOURCE: _pairs(tmp_path / "a.parquet", "llama", 3),
        "other": _pairs(tmp_path / "b.parquet", "other", 2),
    }
    items = build_items(writers)
    sources = [item.source_id for item in items]
    assert sources.count(REAL) == 3
    assert sources.count(REAL_SOURCE) == 3
    assert sources.count("other") == 2
    assert all(item.context is not None for item in items)
    real_ids = {item.item_id for item in items if item.source_id == REAL}
    other_ids = {item.item_id.split("::")[1] for item in items if item.source_id == "other"}
    assert other_ids <= {i.split("::")[1] for i in real_ids}


def test_compare_with_real_uses_only_shared_pairs() -> None:
    rows = []
    for key, source, value in [
        ("k1", REAL, 3.0),
        ("k2", REAL, 4.0),
        ("k3", REAL, 5.0),
        ("k1", "w", 4.0),
        ("k2", "w", 5.0),
        ("k9", "w", 1.0),
    ]:
        rows.append({"pair_key": key, "source": source, **{m: value for m in MEASURES}})
    result = compare_with_real(pd.DataFrame(rows), "w")
    assert result["n_pairs"] == 2
    assert result["score_overall"]["real"] == 3.5
    assert result["score_overall"]["writer"] == 4.5
    assert result["score_overall"]["difference"] == 1.0
