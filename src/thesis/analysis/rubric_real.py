"""Q2: the six-item rubric on Design A, real and generated replies to the same email.

Section 3.4 of the results overview scored only the judge-swap set: 60
generated replies per writer, no real replies. So it could say that judges
rate the replies high, not whether they rate them like real email. This
module scores the Design A pairs instead: the 183 real replies and each
writer's reply to the same real email (paired by persona and message, as in
:func:`thesis.analysis.mirroring.compare_runs`). The judge sees the incoming
message too, because two rubric items ask about it (overview section 4.2).

Groq's free tier allows about 100 requests a day per model. ``score`` runs
until that cap and exits with code 75; ``scripts/run_rubric_real.sh``
restarts it later. Items are scored in a fixed random order, so a partial run
is a random subset. ``report`` and ``status`` read the cache only.

Run with ``python -m thesis.analysis.rubric_real score|report|status``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Final

import pandas as pd

from thesis.analysis.fidelity import paired_wilcoxon, tost_equivalence
from thesis.analysis.judge_swap import client_for_model
from thesis.analysis.mirroring import pair_key
from thesis.judge.prompt import JudgeItem
from thesis.judge.rubric import RUBRIC_BY_KEY
from thesis.judge.run import build_judge_request, results_to_rows, score_items
from thesis.llm.base import CompletionRequest, CompletionResponse, Provider
from thesis.llm.cache import ResponseCache, cache_key
from thesis.llm.cost import CostLedger
from thesis.llm.openai_compatible import FreeTierUnavailableError
from thesis.logging_setup import configure_logging, get_logger
from thesis.paths import (
    CACHE_DIR,
    COST_LEDGER,
    DOCS_DIR,
    INTERIM_DIR,
    MANIFESTS_DIR,
    ensure_dirs,
)

log = get_logger(__name__)

PROVIDER: Final[Provider] = "groq"
JUDGES: Final = ("openai/gpt-oss-20b@low", "openai/gpt-oss-120b@low")
VARIANT: Final = "neutral"
REAL: Final = "real"
# Writer label -> Design A pairs file. Llama's file also carries the real replies.
WRITERS: Final[dict[str, Path]] = {
    "Llama 3.2 3B": INTERIM_DIR / "real_vs_generated_pairs_act.parquet",
    "gpt-oss-20b": INTERIM_DIR / "pairs_gpt_oss.parquet",
    "gpt-oss-120b": INTERIM_DIR / "pairs_gpt_oss_120b.parquet",
    "qwen3.8-27b": INTERIM_DIR / "pairs_qwen.parquet",
}
REAL_SOURCE: Final = "Llama 3.2 3B"
ORDER_SEED: Final = 20261227
EXIT_DAILY_CAP: Final = 75
MEASURES: Final = ("score_overall", *(f"score_{key}" for key in RUBRIC_BY_KEY))
MANIFEST_PATH: Final = MANIFESTS_DIR / "rubric_real.json"
REPORT_PATH: Final = DOCS_DIR / "rubric_real.md"
# Report runs read the cache only; their cache hits are not new calls to log.
_NO_LEDGER: Final = Path("/dev/null")


class _CacheOnlyClient:
    """Stands in for a judge client when every item is already cached."""

    provider: Provider = PROVIDER

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        raise RuntimeError("cache-only client: this item should have been cached")


def item_id(key: str, source: str) -> str:
    return f"{source}::{key}"


def build_items(writers: dict[str, Path] = WRITERS) -> list[JudgeItem]:
    """One item per real reply and per generated reply, each with its incoming email."""
    items: list[JudgeItem] = []
    for writer, path in writers.items():
        pairs = pd.read_parquet(path).assign(pair_key=lambda f: pair_key(f["cell_id"]))
        for row in pairs.itertuples():
            items.append(
                JudgeItem(
                    item_id=item_id(row.pair_key, writer),
                    text=str(row.generated_reply),
                    is_generated=True,
                    source_id=writer,
                    context=str(row.stimulus_text),
                )
            )
            if writer == REAL_SOURCE:
                items.append(
                    JudgeItem(
                        item_id=item_id(row.pair_key, REAL),
                        text=str(row.real_reply_body_recleaned),
                        is_generated=False,
                        source_id=REAL,
                        context=str(row.stimulus_text),
                    )
                )
    return shuffled(items)


def shuffled(items: list[JudgeItem], seed: int = ORDER_SEED) -> list[JudgeItem]:
    """Items in a fixed random order."""
    ordered = sorted(items, key=lambda item: item.item_id)
    random.Random(seed).shuffle(ordered)
    return ordered


def split_cached(
    items: list[JudgeItem], model: str, cache: ResponseCache
) -> tuple[list[JudgeItem], list[JudgeItem]]:
    """(already in the cache, not yet scored)."""
    cached: list[JudgeItem] = []
    missing: list[JudgeItem] = []
    for item in items:
        request = build_judge_request(item, VARIANT, model)
        hit = cache.get(cache_key(request, PROVIDER)) is not None
        (cached if hit else missing).append(item)
    return cached, missing


def score(model: str) -> int:
    """Score the items not yet in the cache. Returns the exit code."""
    cache = ResponseCache(CACHE_DIR)
    items = build_items()
    cached, missing = split_cached(items, model, cache)
    log.info("%s: %d of %d cached, %d to score", model, len(cached), len(items), len(missing))
    if not missing:
        return 0
    try:
        score_items(
            missing,
            client_for_model(model, provider=PROVIDER),
            variant=VARIANT,
            model=model,
            cache=cache,
            ledger=CostLedger(COST_LEDGER),
            run_id="rubric_real",
            progress_every=20,
        )
    except FreeTierUnavailableError as exc:
        log.warning("stopped, most likely the daily cap: %s", exc)
        return EXIT_DAILY_CAP
    return 0


def cached_scores(model: str, cache: ResponseCache) -> pd.DataFrame:
    """One row per scored item: pair key, source, the six items and their mean."""
    cached, _ = split_cached(build_items(), model, cache)
    results, _ = score_items(
        cached,
        _CacheOnlyClient(),
        variant=VARIANT,
        model=model,
        cache=cache,
        ledger=CostLedger(_NO_LEDGER),
        run_id="rubric_real_report",
    )
    frame = pd.DataFrame(results_to_rows(results))
    if frame.empty:
        return pd.DataFrame(columns=["pair_key", "source", *MEASURES])
    frame["source"] = frame["item_id"].str.split("::", n=1).str[0]
    frame["pair_key"] = frame["item_id"].str.split("::", n=1).str[1]
    frame["score_overall"] = frame[[f"score_{key}" for key in RUBRIC_BY_KEY]].mean(axis=1)
    return frame[["pair_key", "source", *MEASURES]]


def compare_with_real(scores: pd.DataFrame, writer: str) -> dict[str, Any]:
    """Paired comparison of one writer with the real replies, on pairs both have."""
    real = scores[scores["source"] == REAL].set_index("pair_key")
    generated = scores[scores["source"] == writer].set_index("pair_key")
    shared = real.index.intersection(generated.index)
    out: dict[str, Any] = {"n_pairs": len(shared)}
    if len(shared) < 2:
        return out
    for measure in MEASURES:
        r, g = real.loc[shared, measure], generated.loc[shared, measure]
        wilcoxon = paired_wilcoxon(r.tolist(), g.tolist(), measure)
        tost = tost_equivalence(r.tolist(), g.tolist(), measure)
        out[measure] = {
            "real": round(float(r.mean()), 3),
            "writer": round(float(g.mean()), 3),
            "difference": round(float((g - r).mean()), 3),
            "wilcoxon_p": round(wilcoxon.p_value, 4),
            "equivalent_within_0.4": tost.equivalent,
        }
    return out


def build_report_data() -> dict[str, Any]:
    cache = ResponseCache(CACHE_DIR)
    data: dict[str, Any] = {}
    for model in JUDGES:
        scores = cached_scores(model, cache)
        real = scores[scores["source"] == REAL]
        data[model] = {
            "n_scored": {
                source: int((scores["source"] == source).sum()) for source in (REAL, *WRITERS)
            },
            "real_mean": {
                measure: round(float(real[measure].mean()), 3) if len(real) else None
                for measure in MEASURES
            },
            "vs_real": {writer: compare_with_real(scores, writer) for writer in WRITERS},
        }
    return data


def _p(p: float) -> str:
    return "p<.001" if p < 0.001 else f"p={p:.3f}".replace("0.", ".")


def _cell(comparison: dict[str, Any], measure: str) -> str:
    if measure not in comparison:
        return "n/a"
    c = comparison[measure]
    text = f"{c['writer']:.2f} ({c['difference']:+.2f}, {_p(c['wilcoxon_p'])})"
    return f"**{text}**" if c["wilcoxon_p"] < 0.05 else text


def render_report(data: dict[str, Any]) -> str:
    lines = [
        "# Rubric on Design A: real vs. generated replies to the same email",
        "",
        "Built by `python -m thesis.analysis.rubric_real report` from the cache only.",
        "Each cell: writer's mean (writer minus real, paired Wilcoxon). Bold: p < .05.",
        "The judge sees the incoming email and the reply, not who wrote it.",
        "",
    ]
    for model, judge in data.items():
        counts = judge["n_scored"]
        lines += [
            f"## Judge {model}",
            "",
            "Scored: " + ", ".join(f"{source} {n}" for source, n in counts.items()),
            "",
            "| Measure | Real | " + " | ".join(WRITERS) + " |",
            "|---|---:|" + "---:|" * len(WRITERS),
        ]
        for measure in MEASURES:
            mean = judge["real_mean"][measure]
            real = "n/a" if mean is None else f"{mean:.2f}"
            cells = [_cell(judge["vs_real"][writer], measure) for writer in WRITERS]
            label = measure.removeprefix("score_")
            lines.append(f"| {label} | {real} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def report() -> None:
    data = build_report_data()
    MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(render_report(data), encoding="utf-8")
    log.info("wrote %s and %s", MANIFEST_PATH, REPORT_PATH)


def status() -> None:
    """How many items each judge has scored. Makes no API call."""
    cache = ResponseCache(CACHE_DIR)
    items = build_items()
    for model in JUDGES:
        cached, missing = split_cached(items, model, cache)
        print(f"rubric  {model:26s} cached {len(cached):5d}  missing {len(missing):5d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score_parser = sub.add_parser("score", help="Score items until done or capped.")
    score_parser.add_argument("--judge-model", choices=JUDGES, required=True)
    sub.add_parser("report", help="Compare with real replies, from the cache only.")
    sub.add_parser("status", help="Count scored items, from the cache only.")
    args = parser.parse_args()

    configure_logging()
    ensure_dirs()
    if args.command == "score":
        sys.exit(score(args.judge_model))
    elif args.command == "report":
        report()
    else:
        status()


if __name__ == "__main__":
    main()
