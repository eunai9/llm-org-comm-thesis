"""Q1: Layer 1 and the tone judges on the full strict real-email benchmark.

Sections 2.4 and 2.5 used only the real emails the judges had scored before
the hand matching: 1,074 for Layer 1 and 720 for tone, partly from the loose
benchmark. This module scores every email of the strict benchmark and
compares the results with those smaller sets.

Groq's free tier now allows 100 requests a day per model. ``score`` runs
until that cap and exits with code 75; ``scripts/run_full_real_judges.sh``
restarts it later. Every answer is cached, so a restart repeats nothing.
``report`` reads the cache only and makes no API call, so it can be run at
any time on the emails scored so far.

Run with ``python -m thesis.analysis.judges_full_real score|report``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import pandas as pd

from thesis.analysis.hierarchy import fit_direction_fixed_effects, fit_direction_mixed_model
from thesis.analysis.judge_swap import client_for_model
from thesis.analysis.q1_real import EMAILS_PATH, load_bodies
from thesis.analysis.role_inference import (
    JUDGED_REAL_PATH,
    build_absolute_items_from_real_email,
    build_absolute_request,
    run_role_inference_absolute,
    summarize_absolute,
)
from thesis.analysis.tone_judge import _contrasts, build_tone_request, score_tone
from thesis.judge.prompt import JudgeItem
from thesis.llm.base import CompletionRequest, CompletionResponse, Provider
from thesis.llm.cache import ResponseCache, cache_key
from thesis.llm.cost import CostLedger
from thesis.llm.openai_compatible import FreeTierUnavailableError
from thesis.logging_setup import configure_logging, get_logger
from thesis.paths import CACHE_DIR, COST_LEDGER, DOCS_DIR, MANIFESTS_DIR, ensure_dirs

log = get_logger(__name__)

PROVIDER: Final[Provider] = "groq"
LAYER1_JUDGE: Final = "openai/gpt-oss-120b@low"
TONE_JUDGES: Final = ("openai/gpt-oss-120b@low", "openai/gpt-oss-20b@low")
TASKS: Final = ("tone", "layer1")
# Emails are scored in a fixed random order, so a partial run is a random
# subset of the benchmark and not, say, the emails with the lowest ids.
ORDER_SEED: Final = 20261215
EXIT_DAILY_CAP: Final = 75
MANIFEST_PATH: Final = MANIFESTS_DIR / "judges_full_real.json"
REPORT_PATH: Final = DOCS_DIR / "full_benchmark_judges.md"
ROLE_INFERENCE_MANIFEST: Final = MANIFESTS_DIR / "role_inference.json"
DIRECTION_ORDER: Final = ("down", "lateral", "up")
# Report runs read the cache only; their cache hits are not new calls to log.
_NO_LEDGER: Final = Path("/dev/null")

RequestBuilder = Callable[[JudgeItem, str], CompletionRequest]
_BUILDERS: Final[dict[str, RequestBuilder]] = {
    "tone": lambda item, model: build_tone_request(item, model),
    "layer1": lambda item, model: build_absolute_request(item, model),
}


class _CacheOnlyClient:
    """Stands in for a judge client when every item is already cached."""

    provider: Provider = "groq"

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        raise RuntimeError("cache-only client: this item should have been cached")


def benchmark_emails() -> pd.DataFrame:
    """One row per email of the strict and loose benchmarks; strict wins on overlap."""
    return pd.read_parquet(EMAILS_PATH).drop_duplicates(subset="message_uid")


def strict_emails(emails: pd.DataFrame) -> pd.DataFrame:
    """The strict benchmark only."""
    return emails[emails["sample"] == "strict"].reset_index(drop=True)


def earlier_emails(emails: pd.DataFrame, task: str) -> pd.DataFrame:
    """The emails sections 2.4 and 2.5 used: the frozen already-judged list."""
    uids = set(json.loads(JUDGED_REAL_PATH.read_text(encoding="utf-8"))[task])
    return emails[emails["message_uid"].isin(uids)].reset_index(drop=True)


def shuffled(items: list[JudgeItem], seed: int = ORDER_SEED) -> list[JudgeItem]:
    """Items in a fixed random order."""
    ordered = sorted(items, key=lambda item: item.item_id)
    random.Random(seed).shuffle(ordered)
    return ordered


def real_items(emails: pd.DataFrame) -> tuple[list[JudgeItem], dict[str, str]]:
    """Judge items for the given emails, in the fixed scoring order."""
    items, truth = build_absolute_items_from_real_email(
        load_bodies(emails["message_uid"]), emails[["message_uid", "direction"]]
    )
    return shuffled(items), truth


def split_cached(
    items: list[JudgeItem], task: str, model: str, cache: ResponseCache
) -> tuple[list[JudgeItem], list[JudgeItem]]:
    """(already in the cache, not yet scored)."""
    build = _BUILDERS[task]
    cached: list[JudgeItem] = []
    missing: list[JudgeItem] = []
    for item in items:
        hit = cache.get(cache_key(build(item, model), PROVIDER)) is not None
        (cached if hit else missing).append(item)
    return cached, missing


def judges_for(task: str) -> tuple[str, ...]:
    return TONE_JUDGES if task == "tone" else (LAYER1_JUDGE,)


def score(task: str, model: str) -> int:
    """Score the strict emails not yet in the cache. Returns the exit code."""
    cache = ResponseCache(CACHE_DIR)
    items, truth = real_items(strict_emails(benchmark_emails()))
    cached, missing = split_cached(items, task, model, cache)
    log.info(
        "%s, %s: %d of %d cached, %d to score", task, model, len(cached), len(items), len(missing)
    )
    if not missing:
        return 0
    client = client_for_model(model, provider=PROVIDER)
    ledger = CostLedger(COST_LEDGER)
    try:
        if task == "tone":
            score_tone(missing, client, model=model, cache=cache, ledger=ledger)
        else:
            run_role_inference_absolute(
                missing,
                client,
                model=model,
                cache=cache,
                ledger=ledger,
                run_id="layer1_full_real",
                true_directions=truth,
            )
    except FreeTierUnavailableError as exc:
        log.warning("stopped, most likely the daily cap: %s", exc)
        return EXIT_DAILY_CAP
    return 0


def _direction_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["direction"].value_counts()
    return {d: int(counts.get(d, 0)) for d in DIRECTION_ORDER}


def tone_result(emails: pd.DataFrame, model: str, cache: ResponseCache) -> dict[str, Any]:
    """Tone contrasts on the cached part of ``emails``."""
    items, _ = real_items(emails)
    cached, _ = split_cached(items, "tone", model, cache)
    scores, summary = score_tone(
        cached, _CacheOnlyClient(), model=model, cache=cache, ledger=CostLedger(_NO_LEDGER)
    )
    frame = pd.DataFrame({"message_uid": list(scores), "tone": list(scores.values())})
    frame = frame.merge(emails, on="message_uid")
    return {
        "n": len(frame),
        "n_invalid": summary.n_invalid,
        "n_by_direction": _direction_counts(frame),
        "n_senders": int(frame["sender_id"].nunique()),
        "mixed": _contrasts(
            fit_direction_mixed_model(
                frame, "tone", cluster_col="sender_id", covariates=("sender_rank_level",)
            )
        ),
        "fixed_effects": _contrasts(
            fit_direction_fixed_effects(frame, "tone", cluster_col="sender_id")
        ),
        "mean_by_direction": {
            d: round(float(frame.loc[frame["direction"] == d, "tone"].mean()), 3)
            for d in DIRECTION_ORDER
        },
    }


def layer1_result(emails: pd.DataFrame, cache: ResponseCache) -> dict[str, Any]:
    """Layer 1 balanced accuracy on the cached part of ``emails``."""
    items, truth = real_items(emails)
    cached, _ = split_cached(items, "layer1", LAYER1_JUDGE, cache)
    results, summary = run_role_inference_absolute(
        cached,
        _CacheOnlyClient(),
        model=LAYER1_JUDGE,
        cache=cache,
        ledger=CostLedger(_NO_LEDGER),
        run_id="layer1_full_real_report",
        true_directions=truth,
    )
    metrics = summarize_absolute(results)
    recall = {
        d: round(metrics.confusion[d][d] / max(sum(metrics.confusion[d].values()), 1), 4)
        for d in DIRECTION_ORDER
    }
    return asdict(metrics) | {"n_invalid": summary.n_invalid, "recall": recall}


def build_report_data() -> dict[str, Any]:
    """Every comparison, from the cache only."""
    cache = ResponseCache(CACHE_DIR)
    emails = benchmark_emails()
    strict = strict_emails(emails)
    sets: dict[str, dict[str, pd.DataFrame]] = {}
    for task in TASKS:
        earlier = earlier_emails(emails, task)
        sets[task] = {
            "earlier": earlier,
            "earlier_strict_only": earlier[earlier["sample"] == "strict"],
            "full_strict": strict,
        }
    data: dict[str, Any] = {"n_strict": len(strict), "tone": {}, "layer1": {}}
    for model in TONE_JUDGES:
        data["tone"][model] = {
            name: tone_result(frame, model, cache) for name, frame in sets["tone"].items()
        }
    data["layer1"] = {name: layer1_result(frame, cache) for name, frame in sets["layer1"].items()}
    models = json.loads(ROLE_INFERENCE_MANIFEST.read_text(encoding="utf-8"))["accuracy_by_label"]
    data["layer1_models"] = {
        label: entry for label, entry in models.items() if label != "real email"
    }
    return data


SET_LABELS: Final = {
    "earlier": "Earlier sample (sections 2.4, 2.5)",
    "earlier_strict_only": "Earlier sample, strict emails only",
    "full_strict": "Full strict benchmark (updated)",
}


def _effect(cell: dict[str, float]) -> str:
    p = cell["p"]
    p_text = "p<.001" if p < 0.001 else f"p={p:.3f}".replace("0.", ".")
    text = f"{cell['coefficient']:+.2f} ({p_text})"
    return f"**{text}**" if p < 0.05 else text


def render_report(data: dict[str, Any]) -> str:
    """The markdown report."""
    n_strict = data["n_strict"]
    lines = [
        "# Layer 1 and tone judges on the full strict benchmark",
        "",
        "Generated by `python -m thesis.analysis.judges_full_real report`. Do not edit by hand.",
        "",
        "Sections 2.4 and 2.5 of the results overview used only the real emails the judges had "
        "scored before the hand matching. Part of those came from the loose benchmark. Here every "
        f"email of the strict benchmark ({n_strict:,}) is scored, and the results are compared.",
        "",
        "Three email sets are compared:",
        "",
        "- *Earlier sample*: the emails used in sections 2.4 and 2.5.",
        "- *Earlier sample, strict emails only*: the same, without the loose-only emails. "
        "This shows how much of any change comes from dropping the loose emails.",
        "- *Full strict benchmark*: all strict emails scored so far. "
        "Groq allows 100 requests a day per model, so this set grows day by day. "
        "Emails are scored in a fixed random order, so a partial set is a random subset.",
        "",
        "## Progress",
        "",
        "| Judge | Task | Scored | Strict emails |",
        "|---|---|---:|---:|",
    ]
    for model, by_set in data["tone"].items():
        lines.append(f"| {model} | Tone | {by_set['full_strict']['n']:,} | {n_strict:,} |")
    lines.append(
        f"| {LAYER1_JUDGE} | Layer 1 | {data['layer1']['full_strict']['n']:,} | {n_strict:,} |"
    )
    lines += [
        "",
        "## Tone (section 2.5)",
        "",
        "Score 1-7, 7 = writes as the one in charge. Effects are against writing to a peer. "
        "Main fit, as in section 2.5: sender fixed effects with sender-clustered errors. "
        "Check: mixed model with a random intercept per sender and sender rank as a control. "
        "Bold = p < .05.",
    ]
    for model, by_set in data["tone"].items():
        lines += [
            "",
            f"### Judge {model}",
            "",
            "| Email set | n (down / peer / up) | Senders | Down vs. peer | Up vs. peer "
            "| Down, mixed model | Up, mixed model | Mean down / peer / up |",
            "|---|---|---:|---|---|---|---|---|",
        ]
        for name, label in SET_LABELS.items():
            r = by_set[name]
            counts = r["n_by_direction"]
            means = r["mean_by_direction"]
            lines.append(
                f"| {label} | {r['n']:,} ({counts['down']} / {counts['lateral']} / "
                f"{counts['up']}) | {r['n_senders']} | {_effect(r['fixed_effects']['down'])} "
                f"| {_effect(r['fixed_effects']['up'])} | {_effect(r['mixed']['down'])} "
                f"| {_effect(r['mixed']['up'])} | {means['down']:.2f} / "
                f"{means['lateral']:.2f} / {means['up']:.2f} |"
            )
    lines += [
        "",
        "## Layer 1 (section 2.4)",
        "",
        f"Judge {LAYER1_JUDGE} guesses up, peer or down from one email. "
        "Balanced accuracy: the mean of the three per-direction hit rates; chance = 33.3%. "
        "Hit rate: the share of emails of that direction the judge labels correctly.",
        "",
        "| Email set | n | Balanced accuracy | 95% interval | Kappa | Hit rate down / peer / up |",
        "|---|---:|---:|---|---:|---|",
    ]
    for name, label in SET_LABELS.items():
        r = data["layer1"][name]
        rc = r["recall"]
        lines.append(
            f"| {label} | {r['n']:,} | {100 * r['accuracy']:.1f}% "
            f"| [{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}] | {r['kappa']:.3f} "
            f"| {100 * rc['down']:.1f}% / {100 * rc['lateral']:.1f}% / {100 * rc['up']:.1f}% |"
        )
    lines += [
        "",
        "For comparison, the same judge on generated replies (unchanged, from "
        "`role_inference.json`):",
        "",
        "| Writer | n | Balanced accuracy |",
        "|---|---:|---:|",
    ]
    for label, entry in data["layer1_models"].items():
        lines.append(f"| {label} | {entry['n']:,} | {100 * entry['accuracy']:.1f}% |")
    lines.append("")
    return "\n".join(lines)


def report() -> None:
    data = build_report_data()
    MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(render_report(data), encoding="utf-8")
    log.info("wrote %s and %s", MANIFEST_PATH, REPORT_PATH)


def status() -> None:
    """How many strict emails each judge has scored. Makes no API call."""
    cache = ResponseCache(CACHE_DIR)
    items, _ = real_items(strict_emails(benchmark_emails()))
    for task in TASKS:
        for model in judges_for(task):
            cached, missing = split_cached(items, task, model, cache)
            print(f"{task:7s} {model:26s} cached {len(cached):5d}  missing {len(missing):5d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score_parser = sub.add_parser("score", help="Score strict emails until done or capped.")
    score_parser.add_argument("--task", choices=TASKS, required=True)
    score_parser.add_argument("--judge-model", required=True)
    sub.add_parser("report", help="Fit and compare, from the cache only.")
    sub.add_parser("status", help="Count scored emails, from the cache only.")
    args = parser.parse_args()

    configure_logging()
    ensure_dirs()
    if args.command == "score":
        if args.judge_model not in judges_for(args.task):
            parser.error(f"{args.task} uses {', '.join(judges_for(args.task))}")
        sys.exit(score(args.task, args.judge_model))
    elif args.command == "report":
        report()
    else:
        status()


if __name__ == "__main__":
    main()
