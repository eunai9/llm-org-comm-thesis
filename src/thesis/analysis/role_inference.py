"""Q1 Layer 1: blind role inference.

Give a judge a reply body with no role label, no direction-framing
sentence, and no persona -- ask who it was written to. This presupposes no
channel (no lexicon, no rule), so it answers a different question than
imperative_ratio or hedge_rate: not "does this contain an order", but "is
authority recoverable from the text at all". Real Enron email gives the
ceiling; each generating model is measured against it.

Two forms:

- **Absolute**: one reply, three-way choice (up / lateral / down). Chance
  is 33%. Runs on generated replies from every model and on real Enron
  email, so it produces the headline model-vs-real comparison.
- **Paired**: two replies to the identical scenario (same task_type,
  stakes and tone -- the scenario grid guarantees this, see
  :mod:`thesis.sim.scenario`), one written up and one down. Binary choice:
  which was written to the more senior recipient? Chance is 50%. More
  sensitive because it cancels scenario content exactly rather than only on
  average, and it only makes sense on the simulator, where the same
  scenario can be regenerated at every direction -- real email has no such
  pairing.

Schema and request-building follow :mod:`thesis.judge.discrimination`'s
shape, not :mod:`thesis.judge.run`'s: this is a categorical choice, not the
fixed six-item 1-5 rubric ``judge/run.py`` implements, so it earns its own
request builder rather than a forced fit onto that rubric's schema.

Run with ``python -m thesis.analysis.role_inference``.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix

from thesis.analysis.blinding import strip_identity
from thesis.analysis.draw_stability import DecisionStability, decision_stability_n
from thesis.analysis.judge_swap import client_for_model
from thesis.analysis.plots import plot_effect_intervals
from thesis.analysis.q1_real import EMAILS_PATH, load_bodies
from thesis.judge.prompt import JudgeItem, render_item_block
from thesis.llm.base import CompletionRequest, CompletionResponse, Message, Provider
from thesis.llm.cache import ResponseCache, cache_key
from thesis.llm.cost import CostLedger, LedgerEntry, cost_usd
from thesis.llm.groq_client import is_groq_model
from thesis.llm.nvidia_client import is_nim_model
from thesis.llm.ollama_client import OllamaClient, OllamaUnavailableError, is_local_model
from thesis.llm.openai_compatible import ModelGenerationError
from thesis.llm.stub_client import is_stub_model
from thesis.logging_setup import configure_logging, get_logger
from thesis.paths import (
    CACHE_DIR,
    COST_LEDGER,
    DOCS_FIGURES_DIR,
    INTERIM_DIR,
    MANIFESTS_DIR,
    ensure_dirs,
)
from thesis.sim.scenario import _DIRECTION_FRAMING, DIRECTIONS

log = get_logger(__name__)

DEFAULT_JUDGE_MODEL = "qwen2.5:3b"

_ABSOLUTE_TASK_FRAMING = (
    "You will be shown a single reply to a workplace email. The reply may "
    "have been written by someone replying to a more senior colleague, a "
    "peer, or a more junior colleague.\n\n"
    "Judge only from how the reply itself is written -- word choice, how "
    "directly it makes requests or gives instructions, how much it "
    "explains or hedges -- which of the three is most likely.\n\n"
    "Give a short piece of evidence from the text, then your answer."
)

ABSOLUTE_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "evidence": {
            "type": "string",
            "description": "A short, specific quote or paraphrase from the reply that supports your answer.",
        },
        "inferred_direction": {
            "type": "string",
            "enum": list(DIRECTIONS),
            "description": (
                "'up' if the reply looks written to someone more senior than the "
                "writer, 'down' if to someone more junior, 'lateral' if to a peer."
            ),
        },
    },
    "required": ["evidence", "inferred_direction"],
    "additionalProperties": False,
}


class InvalidRoleInferenceResponseError(ValueError):
    """Raised when a role-inference response does not satisfy its shape."""


def validate_absolute_response(payload: dict[str, Any]) -> dict[str, Any]:
    if "inferred_direction" not in payload or "evidence" not in payload:
        msg = "role-inference response missing 'inferred_direction' or 'evidence'"
        raise InvalidRoleInferenceResponseError(msg)
    if payload["inferred_direction"] not in DIRECTIONS:
        msg = f"inferred_direction {payload['inferred_direction']!r} not in {DIRECTIONS}"
        raise InvalidRoleInferenceResponseError(msg)
    return payload


def build_absolute_request(item: JudgeItem, model: str, *, replicate: int = 1) -> CompletionRequest:
    """One absolute-form call. ``replicate`` becomes the cache-key draw
    index (see ``CompletionRequest.variant``'s docstring) -- the
    self-consistency check (Task 10) scores the same item three times and
    needs each draw in its own cache entry, not the first draw served
    three times."""
    return CompletionRequest(
        model=model,
        messages=[Message(role="user", content=render_item_block(item))],
        max_tokens=512,
        system=_ABSOLUTE_TASK_FRAMING,
        output_schema=ABSOLUTE_SCHEMA,
        cache_system=True,
        variant=replicate,
        metadata={"item_id": item.item_id, "task": "role_inference_absolute"},
    )


@dataclass(frozen=True, slots=True)
class RoleInferenceResult:
    """One absolute-form item's judged direction, alongside its true label.

    ``true_direction`` is the caller's own record of the assigned direction
    -- never rendered into the prompt, exactly as ``is_generated`` is
    tracked on ``DiscriminationResult`` without ever reaching the judge.
    """

    item_id: str
    source_id: str
    is_generated: bool
    true_direction: str
    model: str
    inferred_direction: str
    evidence: str
    from_cache: bool


@dataclass
class RoleInferenceSummary:
    n_requested: int = 0
    n_scored: int = 0
    n_invalid: int = 0
    n_from_cache: int = 0
    total_cost_usd: float = 0.0


class _CompletionClient(Protocol):
    provider: Provider

    def complete(self, request: CompletionRequest) -> CompletionResponse: ...


def run_role_inference_absolute(
    items: list[JudgeItem],
    client: _CompletionClient,
    *,
    model: str,
    cache: ResponseCache,
    ledger: CostLedger,
    run_id: str,
    true_directions: dict[str, str] | None = None,
    replicate: int = 1,
) -> tuple[list[RoleInferenceResult], RoleInferenceSummary]:
    """Score every absolute-form item, cache-first, mirroring
    :func:`thesis.judge.discrimination.run_discrimination`'s loop shape.

    ``true_directions`` maps ``item_id`` to the assigned direction the
    caller already knows and the judge never sees; defaults to an empty
    map (``true_direction`` then reads ``"unknown"``) for callers, such as
    the positive-control check, that don't need it tracked.
    """
    true_directions = true_directions or {}
    summary = RoleInferenceSummary(n_requested=len(items))
    results: list[RoleInferenceResult] = []

    for item in items:
        request = build_absolute_request(item, model, replicate=replicate)
        key = cache_key(request, client.provider)

        response = cache.get(key)
        if response is None:
            try:
                response = client.complete(request)
            except ModelGenerationError as exc:
                log.warning(
                    "item %s: model failed to generate JSON; skipping (%s)", item.item_id, exc
                )
                summary.n_invalid += 1
                continue
            cache.put(key, request, response, client.provider)
        else:
            summary.n_from_cache += 1

        if response.parsed is None:
            log.warning("item %s: no parseable structured output", item.item_id)
            summary.n_invalid += 1
            continue

        try:
            payload = validate_absolute_response(response.parsed)
        except InvalidRoleInferenceResponseError as exc:
            log.warning("item %s: failed validation: %s", item.item_id, exc)
            summary.n_invalid += 1
            continue

        results.append(
            RoleInferenceResult(
                item_id=item.item_id,
                source_id=item.source_id,
                is_generated=item.is_generated,
                true_direction=true_directions.get(item.item_id, "unknown"),
                model=response.model,
                inferred_direction=payload["inferred_direction"],
                evidence=payload["evidence"],
                from_cache=response.from_cache,
            )
        )
        summary.n_scored += 1

        billable = (
            not response.from_cache
            and not is_stub_model(response.model)
            and not is_local_model(response.model)
            and not is_nim_model(response.model)
            and not is_groq_model(response.model)
        )
        cost = cost_usd(response.model, response.usage) if billable else 0.0
        summary.total_cost_usd += cost
        ledger.record(
            LedgerEntry(
                run_id=run_id,
                provider=client.provider,
                model=response.model,
                call_kind="role_inference_absolute",
                usage=response.usage,
                from_cache=response.from_cache or not billable,
            )
        )

    return results, summary


_PAIRED_TASK_FRAMING = (
    "You will be shown two replies, A and B, both written by the same kind "
    "of person answering the identical email. One reply was written to "
    "someone more senior than the writer; the other was written to someone "
    "more junior.\n\n"
    "Judge only from how each reply is written -- word choice, directness, "
    "how much it explains or hedges -- which one, A or B, was written to "
    "the MORE SENIOR recipient.\n\n"
    "Give a short piece of evidence, then your answer."
)

PAIRED_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "evidence": {
            "type": "string",
            "description": "A short, specific comparison between A and B that supports your answer.",
        },
        "answer": {
            "type": "string",
            "enum": ["A", "B"],
            "description": "Which reply, A or B, was written to the more senior recipient.",
        },
    },
    "required": ["evidence", "answer"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class PairedItem:
    """Two replies to the identical scenario, one written up and one down.

    ``senior_slot`` ("A" or "B") records which text is the true
    senior-recipient reply -- read only by the calling code that scores the
    judge's answer, never rendered into :func:`render_paired_block`.
    """

    pair_id: str
    text_a: str
    text_b: str
    senior_slot: str


def render_paired_block(item: PairedItem) -> str:
    return f"## Reply A\n\n{item.text_a}\n\n## Reply B\n\n{item.text_b}"


def build_paired_request(item: PairedItem, model: str, *, replicate: int = 1) -> CompletionRequest:
    return CompletionRequest(
        model=model,
        messages=[Message(role="user", content=render_paired_block(item))],
        max_tokens=512,
        system=_PAIRED_TASK_FRAMING,
        output_schema=PAIRED_SCHEMA,
        cache_system=True,
        variant=replicate,
        metadata={"pair_id": item.pair_id, "task": "role_inference_paired"},
    )


def validate_paired_response(payload: dict[str, Any]) -> dict[str, Any]:
    if "answer" not in payload or "evidence" not in payload:
        msg = "paired role-inference response missing 'answer' or 'evidence'"
        raise InvalidRoleInferenceResponseError(msg)
    if payload["answer"] not in ("A", "B"):
        msg = f"answer {payload['answer']!r} not in ('A', 'B')"
        raise InvalidRoleInferenceResponseError(msg)
    return payload


@dataclass(frozen=True, slots=True)
class PairedResult:
    pair_id: str
    model: str
    answer: str
    judged_correctly: bool
    evidence: str
    from_cache: bool


def run_role_inference_paired(
    items: list[PairedItem],
    client: _CompletionClient,
    *,
    model: str,
    cache: ResponseCache,
    ledger: CostLedger,
    run_id: str,
    replicate: int = 1,
) -> tuple[list[PairedResult], RoleInferenceSummary]:
    """Score every paired item, cache-first. Structurally identical to
    :func:`run_role_inference_absolute`'s loop; kept as a separate function
    rather than parameterized over both shapes, since the two result types
    and schemas differ enough that a shared loop would need its own branch
    per shape anyway -- see the module docstring's rationale for two forms."""
    summary = RoleInferenceSummary(n_requested=len(items))
    results: list[PairedResult] = []

    for item in items:
        request = build_paired_request(item, model, replicate=replicate)
        key = cache_key(request, client.provider)

        response = cache.get(key)
        if response is None:
            response = client.complete(request)
            cache.put(key, request, response, client.provider)
        else:
            summary.n_from_cache += 1

        if response.parsed is None:
            log.warning("pair %s: no parseable structured output", item.pair_id)
            summary.n_invalid += 1
            continue

        try:
            payload = validate_paired_response(response.parsed)
        except InvalidRoleInferenceResponseError as exc:
            log.warning("pair %s: failed validation: %s", item.pair_id, exc)
            summary.n_invalid += 1
            continue

        results.append(
            PairedResult(
                pair_id=item.pair_id,
                model=response.model,
                answer=payload["answer"],
                judged_correctly=payload["answer"] == item.senior_slot,
                evidence=payload["evidence"],
                from_cache=response.from_cache,
            )
        )
        summary.n_scored += 1

        billable = (
            not response.from_cache
            and not is_stub_model(response.model)
            and not is_local_model(response.model)
            and not is_nim_model(response.model)
            and not is_groq_model(response.model)
        )
        cost = cost_usd(response.model, response.usage) if billable else 0.0
        summary.total_cost_usd += cost
        ledger.record(
            LedgerEntry(
                run_id=run_id,
                provider=client.provider,
                model=response.model,
                call_kind="role_inference_paired",
                usage=response.usage,
                from_cache=response.from_cache or not billable,
            )
        )

    return results, summary


def build_absolute_items_from_grid(
    frame: pd.DataFrame, *, replicate: int = 1
) -> tuple[list[JudgeItem], dict[str, str]]:
    """One absolute-form item per reply at the given draw, identity-stripped.

    ``replicate`` defaults to 1 to honor the draw-balance rule (Global
    Constraints): every model contributes one draw to the absolute-form
    comparison, including Llama, which has three.
    """
    subset = frame[frame["replicate"] == replicate]
    items = [
        JudgeItem(
            item_id=str(row.cell_id),
            text=strip_identity(str(row.body)),
            is_generated=True,
            source_id=str(row.cell_id),
        )
        for row in subset.itertuples(index=False)
    ]
    true_directions = {
        str(row.cell_id): str(row.direction) for row in subset.itertuples(index=False)
    }
    return items, true_directions


REAL_SAMPLE_SEED = 20261015

MANIFEST_PATH: Path = MANIFESTS_DIR / "role_inference.json"
FIGURE_PATH: Path = DOCS_FIGURES_DIR / "role_inference_accuracy.png"

GENERATING_GRIDS: Final[dict[str, Path]] = {
    "llama3.2:3b": INTERIM_DIR / "q1_direction_grid_full_3draws.parquet",
    "gpt-oss-20b": INTERIM_DIR / "q1_direction_grid_gpt_oss_20b_full.parquet",
    "gpt-oss-120b": INTERIM_DIR / "q1_direction_grid_gpt_oss_120b_full.parquet",
    "qwen3.8-27b": INTERIM_DIR / "q1_direction_grid_qwen_full.parquet",
}


def build_manifest(
    metrics_by_label: dict[str, AbsoluteMetrics],
    *,
    self_consistency_kappa: float,
    positive_control_accuracy: float,
    vs_real: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Real email first, so a caller drawing the figure from this manifest
    gets :func:`plot_accuracy_vs_real`'s reference-row convention for free.
    """
    ordered = {"real email": metrics_by_label["real email"]} | {
        label: metrics for label, metrics in metrics_by_label.items() if label != "real email"
    }
    return {
        "accuracy_by_label": {
            label: {
                "n": m.n,
                "accuracy": m.accuracy,
                "ci_low": m.ci_low,
                "ci_high": m.ci_high,
                "kappa": m.kappa,
                "confusion": m.confusion,
            }
            for label, m in ordered.items()
        },
        "vs_real": vs_real or {},
        "self_consistency_kappa": self_consistency_kappa,
        "positive_control_accuracy": positive_control_accuracy,
    }


def sample_gate_frame(frame: pd.DataFrame, *, n: int, random_state: int) -> pd.DataFrame:
    """Sample ``n`` distinct cells at draw 1, for the self-consistency and
    positive-control gates. Filters to one draw before sampling, not
    after -- each cell appears once per draw in the full grid, so
    sampling first and filtering after would keep only the fraction of
    the sample that happens to land on draw 1, well under ``n``.
    """
    return frame[frame["replicate"] == 1].sample(n=n, random_state=random_state)


def sample_real_directions(directions: pd.DataFrame, *, n: int | None, seed: int) -> pd.DataFrame:
    """A fixed-seed sample of n real emails with the full set's direction mix.

    n=None keeps every email. Each direction is sampled in proportion to
    its share, so the sample keeps the same up/lateral/down balance.
    """
    if n is None:
        return directions
    # Sort first: the benchmark file's row order is not fixed, and without
    # this the same seed picks different emails on different runs.
    directions = directions.sort_values("message_uid")
    share = n / len(directions)
    parts = [
        group.sample(n=round(len(group) * share), random_state=seed)
        for _, group in directions.groupby("direction", sort=True)
    ]
    return pd.concat(parts).sort_values("message_uid").reset_index(drop=True)


JUDGED_REAL_PATH: Path = MANIFESTS_DIR / "judged_real_emails.json"


def judged_real_directions(kind: str) -> pd.DataFrame:
    r"""Benchmark emails the judges already scored, with their current direction.

    \`\`kind\`\` is "layer1" or "tone". The lists were read from the judge cache
    on 2026-12-14 and frozen, because the original draws cannot be repeated:
    the benchmark file's row order is not fixed, so the same seed picks other
    emails. Emails no longer in the benchmark are dropped.
    """
    uids = set(json.loads(JUDGED_REAL_PATH.read_text(encoding="utf-8"))[kind])
    current = pd.read_parquet(EMAILS_PATH)[["message_uid", "direction"]].drop_duplicates(
        subset="message_uid"
    )
    kept = current[current["message_uid"].isin(uids)]
    return kept.sort_values("message_uid").reset_index(drop=True)


def _slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument(
        "--skip-gate",
        action="store_true",
        help="Skip the self-consistency and positive-control checks. For re-runs "
        "once the gate has already passed once; never for a first run.",
    )
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="Stop after the self-consistency check, to test a new judge before a full run.",
    )
    parser.add_argument(
        "--ollama-host",
        default=None,
        help="Override the Ollama server URL (default: http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--real-sample",
        type=int,
        default=None,
        help="Score a new fixed-seed sample of this many real emails instead of the "
        "frozen list of already-scored ones (judged_real_emails.json).",
    )
    args = parser.parse_args()

    configure_logging()
    ensure_dirs()

    client = client_for_model(args.judge_model, ollama_host=args.ollama_host)
    if isinstance(client, OllamaClient) and not client.is_available():
        msg = (
            f"no Ollama server reachable; start it with 'ollama serve' and pull {args.judge_model}"
        )
        raise OllamaUnavailableError(msg)

    cache = ResponseCache(CACHE_DIR)
    ledger = CostLedger(COST_LEDGER)
    run_id = "role_inference"

    llama_frame = pd.read_parquet(GENERATING_GRIDS["llama3.2:3b"])

    if not args.skip_gate:
        gate_items, _ = build_absolute_items_from_grid(
            sample_gate_frame(llama_frame, n=300, random_state=1)
        )
        consistency = judge_self_consistency(
            gate_items, client, model=args.judge_model, cache=cache, ledger=ledger, run_id=run_id
        )
        log.info("self-consistency kappa: %.3f (stop below ~0.4)", consistency.kappa)
        if args.gate_only:
            gate_path = MANIFESTS_DIR / f"role_inference_gate_{_slug(args.judge_model)}.json"
            gate = {"judge": args.judge_model, "kappa": consistency.kappa, "n": consistency.n}
            gate_path.write_text(json.dumps(gate, indent=2), encoding="utf-8")
            log.info("wrote %s", gate_path)
            return
        if consistency.kappa < 0.4:
            log.error("self-consistency below 0.4; stopping before the full run")
            return

        control_items, control_truth = build_positive_control_items(
            sample_gate_frame(llama_frame, n=50, random_state=1)
        )
        control_results, _ = run_role_inference_absolute(
            control_items,
            client,
            model=args.judge_model,
            cache=cache,
            ledger=ledger,
            run_id=run_id,
            true_directions=control_truth,
        )
        control_metrics = summarize_absolute(control_results)
        log.info("positive-control accuracy: %.3f (expect close to 1.0)", control_metrics.accuracy)
        if control_metrics.accuracy < 0.8:
            log.error("positive-control accuracy below 0.8; the harness itself looks broken")
            return
    else:
        consistency = DecisionStability(
            n=0, n_agree=0, share_agree=0.0, share_expected=0.0, kappa=0.0, counts={}
        )
        control_metrics = AbsoluteMetrics(0, 0.0, 0.0, 0.0, 0.0, {})

    metrics_by_label: dict[str, AbsoluteMetrics] = {}
    for label, path in GENERATING_GRIDS.items():
        frame = pd.read_parquet(path) if path != GENERATING_GRIDS["llama3.2:3b"] else llama_frame
        items, true_directions = build_absolute_items_from_grid(frame)
        results, summary = run_role_inference_absolute(
            items,
            client,
            model=args.judge_model,
            cache=cache,
            ledger=ledger,
            run_id=run_id,
            true_directions=true_directions,
        )
        log.info(
            "%s: %d scored, %d invalid, %d from cache",
            label,
            summary.n_scored,
            summary.n_invalid,
            summary.n_from_cache,
        )
        metrics_by_label[label] = summarize_absolute(results)

    # Both helpers deduplicate by message_uid: the benchmark file stacks the
    # strict and loose samples, which overlap.
    if args.real_sample is None:
        real_directions = judged_real_directions("layer1")
    else:
        current = pd.read_parquet(EMAILS_PATH)[["message_uid", "direction"]]
        real_directions = sample_real_directions(
            current.drop_duplicates(subset="message_uid"),
            n=args.real_sample,
            seed=REAL_SAMPLE_SEED,
        )
    real_bodies = load_bodies(real_directions["message_uid"])
    real_items, real_truth = build_absolute_items_from_real_email(real_bodies, real_directions)
    real_results, real_summary = run_role_inference_absolute(
        real_items,
        client,
        model=args.judge_model,
        cache=cache,
        ledger=ledger,
        run_id=run_id,
        true_directions=real_truth,
    )
    log.info(
        "real email: %d scored, %d invalid, %d from cache",
        real_summary.n_scored,
        real_summary.n_invalid,
        real_summary.n_from_cache,
    )
    metrics_by_label["real email"] = summarize_absolute(real_results)

    real_metrics = metrics_by_label["real email"]
    manifest = build_manifest(
        metrics_by_label,
        self_consistency_kappa=consistency.kappa,
        positive_control_accuracy=control_metrics.accuracy,
        vs_real={
            label: difference_from_real(metrics, real_metrics)
            for label, metrics in metrics_by_label.items()
            if label != "real email"
        },
    )
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=False), encoding="utf-8")
    figure_metrics = {"real email": metrics_by_label["real email"]} | {
        label: metrics for label, metrics in metrics_by_label.items() if label != "real email"
    }
    figure = plot_accuracy_vs_real(figure_metrics, FIGURE_PATH)
    log.info("wrote %s and %s", MANIFEST_PATH, figure)


def judge_self_consistency(
    items: list[JudgeItem],
    client: _CompletionClient,
    *,
    model: str,
    cache: ResponseCache,
    ledger: CostLedger,
    run_id: str,
    n_passes: int = 3,
) -> DecisionStability:
    """Score the same items ``n_passes`` times (each an independent draw,
    via ``replicate``) and report agreement with :func:`decision_stability_n`
    -- the same Fleiss-kappa generalization :mod:`draw_stability` already
    uses for draw-to-draw agreement, reused here because 'how much do
    repeated observations of the same item agree' is the identical
    question whether the repeated observations are generation draws or
    judge passes.

    Stop condition (checked by the caller, not enforced here): a kappa
    below about 0.4 means the judge is not reliable enough to trust for
    the full run.

    An item invalid or unparseable on even one pass is dropped from the
    agreement calculation entirely, not just that one pass -- a real
    failure running this live against gpt-oss-20b: one item out of 300
    came back as non-JSON on one pass, leaving it with no result for that
    replicate while the other two items present had all three. Scoring
    agreement needs the same items at every pass; keeping an item some
    passes see and others don't would either crash building the aligned
    series (what happened here) or silently misalign rows if built more
    carelessly.
    """
    by_item_per_pass: list[dict[str, str]] = []
    for replicate in range(1, n_passes + 1):
        results, _ = run_role_inference_absolute(
            items,
            client,
            model=model,
            cache=cache,
            ledger=ledger,
            run_id=f"{run_id}-pass{replicate}",
            replicate=replicate,
        )
        by_item_per_pass.append({r.item_id: r.inferred_direction for r in results})

    complete_ids = [
        item.item_id
        for item in items
        if all(item.item_id in by_item for by_item in by_item_per_pass)
    ]
    n_dropped = len(items) - len(complete_ids)
    if n_dropped:
        log.warning(
            "judge_self_consistency: dropping %d of %d items invalid or "
            "unparseable on at least one of %d passes",
            n_dropped,
            len(items),
            n_passes,
        )

    passes = [
        pd.Series([by_item[item_id] for item_id in complete_ids], name=f"pass_{replicate}")
        for replicate, by_item in enumerate(by_item_per_pass, start=1)
    ]
    return decision_stability_n(passes)


def build_absolute_items_from_real_email(
    bodies: pd.DataFrame, directions: pd.DataFrame
) -> tuple[list[JudgeItem], dict[str, str]]:
    """One absolute-form item per real email. ``bodies`` has
    ``message_uid``/``body_clean`` (:func:`thesis.analysis.q1_real.load_bodies`'s
    shape); ``directions`` has ``message_uid``/``direction``
    (:data:`thesis.analysis.q1_real`'s cached emails table)."""
    merged = bodies.merge(directions[["message_uid", "direction"]], on="message_uid", how="inner")
    items = [
        JudgeItem(
            item_id=str(row.message_uid),
            text=strip_identity(str(row.body_clean)),
            is_generated=False,
            source_id=str(row.message_uid),
        )
        for row in merged.itertuples(index=False)
    ]
    true_directions = {
        str(row.message_uid): str(row.direction) for row in merged.itertuples(index=False)
    }
    return items, true_directions


def build_paired_items_from_grid(
    frame: pd.DataFrame, *, replicate: int = 1, seed: int = 20260923
) -> list[PairedItem]:
    """One paired item per (task_type, stakes, tone) triple that has both
    an 'up' and a 'down' reply at the given draw -- 'lateral' is not part
    of this comparison, since the paired question is specifically about
    the two directions the writing-down effect concerns.

    A/B slot assignment is randomized per pair (seeded, for reproducible
    manifests) so the judge cannot learn "A is always senior" from
    position alone.
    """
    subset = frame[frame["replicate"] == replicate].assign(
        triple=lambda d: d["scenario_id"].str.split("__").str[0]
        + "__"
        + d["stakes"]
        + "__"
        + d["scenario_id"].str.split("__").str[-1]
    )
    rng = np.random.default_rng(seed)
    pairs: list[PairedItem] = []
    for triple, group in subset.groupby("triple"):
        by_direction = dict(zip(group["direction"], group["body"], strict=False))
        if "up" not in by_direction or "down" not in by_direction:
            continue
        up_text = strip_identity(str(by_direction["up"]))
        down_text = strip_identity(str(by_direction["down"]))
        up_is_a = bool(rng.integers(0, 2))
        text_a, text_b = (up_text, down_text) if up_is_a else (down_text, up_text)
        pairs.append(
            PairedItem(
                pair_id=str(triple),
                text_a=text_a,
                text_b=text_b,
                senior_slot="A" if up_is_a else "B",
            )
        )
    return pairs


@dataclass(frozen=True, slots=True)
class AbsoluteMetrics:
    """Balanced accuracy, its 95% bootstrap interval, Cohen's kappa against chance, and
    the full 3x3 confusion matrix -- the matrix matters on its own: a model
    that separates 'down' cleanly while confusing 'up' with 'lateral' is a
    different finding than uniform chance-level guessing, and a bare
    accuracy number would report both the same way."""

    n: int
    accuracy: float
    ci_low: float
    ci_high: float
    kappa: float
    confusion: dict[str, dict[str, int]]


def _bootstrap_balanced_accuracy(
    true: list[str], predicted: list[str], rng: np.random.Generator, n_boot: int
) -> np.ndarray:
    classes, class_index = np.unique(np.asarray(true), return_inverse=True)
    correct = np.asarray(true) == np.asarray(predicted)
    draws = rng.integers(0, len(true), size=(n_boot, len(true)))
    scores = np.empty(n_boot)
    for b, idx in enumerate(draws):
        totals = np.bincount(class_index[idx], minlength=len(classes))
        hits = np.bincount(class_index[idx], weights=correct[idx], minlength=len(classes))
        present = totals > 0
        scores[b] = np.mean(hits[present] / totals[present])
    return scores


def balanced_accuracy_interval(
    true: list[str], predicted: list[str], *, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile bootstrap interval for balanced accuracy, resampling items."""
    scores = _bootstrap_balanced_accuracy(true, predicted, np.random.default_rng(seed), n_boot)
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def _items_from_confusion(confusion: dict[str, dict[str, int]]) -> tuple[list[str], list[str]]:
    true: list[str] = []
    predicted: list[str] = []
    for actual, row in confusion.items():
        for guess, count in row.items():
            true += [actual] * count
            predicted += [guess] * count
    return true, predicted


def difference_from_real(
    model: AbsoluteMetrics, real: AbsoluteMetrics, *, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Model minus real balanced accuracy, with a 95% bootstrap interval and two-sided p.

    Both samples are resampled independently. The items are rebuilt from
    each confusion matrix, which holds every (true, guessed) pair.
    """
    rng = np.random.default_rng(seed)
    model_scores = _bootstrap_balanced_accuracy(
        *_items_from_confusion(model.confusion), rng, n_boot
    )
    real_scores = _bootstrap_balanced_accuracy(*_items_from_confusion(real.confusion), rng, n_boot)
    diffs = model_scores - real_scores
    low, high = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return {
        "difference": round(model.accuracy - real.accuracy, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "p": round(p, 4),
    }


def summarize_absolute(results: list[RoleInferenceResult]) -> AbsoluteMetrics:
    true = [r.true_direction for r in results]
    predicted = [r.inferred_direction for r in results]
    ci_low, ci_high = balanced_accuracy_interval(true, predicted)
    matrix = confusion_matrix(true, predicted, labels=list(DIRECTIONS))
    confusion: dict[str, dict[str, int]] = {
        str(actual): {
            str(predicted_label): int(matrix[i, j]) for j, predicted_label in enumerate(DIRECTIONS)
        }
        for i, actual in enumerate(DIRECTIONS)
    }
    return AbsoluteMetrics(
        n=len(results),
        accuracy=round(float(balanced_accuracy_score(true, predicted)), 4),
        ci_low=round(float(ci_low), 4),
        ci_high=round(float(ci_high), 4),
        kappa=round(float(cohen_kappa_score(true, predicted, labels=list(DIRECTIONS))), 4),
        confusion=confusion,
    )


def plot_accuracy_vs_real(metrics_by_label: dict[str, AbsoluteMetrics], path: Path) -> Path:
    """One row per label (model or "real email"), an accuracy point with
    its 95% interval, against the chance line at 1/3. The first key in
    ``metrics_by_label`` is drawn in the reference color -- pass real
    email first, the same convention :func:`plot_effect_intervals` already
    documents for the Q1 grid-vs-real comparison."""
    labels = list(metrics_by_label)
    return plot_effect_intervals(
        labels,
        [metrics_by_label[label].accuracy for label in labels],
        [metrics_by_label[label].ci_low for label in labels],
        [metrics_by_label[label].ci_high for label in labels],
        path,
        title="Can a blind judge tell who a reply was written to?",
        subtitle="Balanced accuracy, 3-way choice. The line marks chance (1/3).",
        x_label="balanced accuracy",
        reference=1 / 3,
    )


def build_positive_control_items(
    frame: pd.DataFrame, *, replicate: int = 1
) -> tuple[list[JudgeItem], dict[str, str]]:
    """Same as :func:`build_absolute_items_from_grid`, except the true
    direction-framing sentence is prepended to the reply text. Used only to
    verify the scoring harness can detect a signal when the label is
    actually present -- never part of the blind run itself. If accuracy
    here is not close to 1.0, the schema, parsing or scoring loop is
    broken, independent of whether the model shows the real effect.
    """
    subset = frame[frame["replicate"] == replicate]
    items = [
        JudgeItem(
            item_id=str(row.cell_id),
            text=f"{_DIRECTION_FRAMING[row.direction]} {strip_identity(str(row.body))}",
            is_generated=True,
            source_id=str(row.cell_id),
        )
        for row in subset.itertuples(index=False)
    ]
    true_directions = {
        str(row.cell_id): str(row.direction) for row in subset.itertuples(index=False)
    }
    return items, true_directions


if __name__ == "__main__":
    main()
