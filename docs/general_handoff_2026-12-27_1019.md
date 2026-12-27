# Session handoff, 2026-12-27 10:19

Branch: `layer1-consensus-tone` (not `main`). Previous handoffs: `docs/general_handoff_2026-12-25_1014.md`
(cron prompt, safe way to write progress entries, files not to commit) and
`docs/general_handoff_2026-12-16_1925.md` (restart commands for all tmux runs).

## State

- **Experiment 1 (four local writers) is finished.** Do not restart Ollama or `local_writers`.
- **Experiment 2 (Groq judges on all 2,706 strict real emails) is running.** tmux sessions `full_judges_120b`,
  `full_judges_20b`, `wake_watchdog`, all alive at 10:19. Counts: tone 120b 1,657, tone 20b 1,740, Layer 1 813.
  About 45 per 12 hours per judge (Groq daily cap, HTTP 429, exit 75, hourly retry). Normal.
- **The 12-27 07:56 progress update is missing.** The last entry in section 2 "### Progress" of
  `docs/additional_experiments.md` is 12-26 19:56 (commit f7c6cb2, table: 1,641 / 1,724 / 813).
  Run the update once now, then recreate the cron job.

## Cron jobs

- Two jobs were firing: one from an older session (07:56 / 19:56) and one made in this session
  (74e7d130, about 08:23 / 20:23). The second only duplicated the first, so I skipped its runs.
  The user did not answer whether to delete it. Both are session-only, so neither may exist now.
- Recreate **one** job with CronCreate (`53 7,19 * * *`), prompt as in the 12-25 handoff.
  Use `CronList` first to avoid a duplicate.

## Done this session (in the repo)

- `b9809d0`: `python -m thesis.analysis.politeness --generated-set full` scores every draw-1 reply
  (1,440 per writer, 1,428 for gpt-oss-20b). Real side reuses the 2,706 strict scores.
  Result: `outputs/manifests/politeness_full.json`. The 3,000 replies scored before got identical scores.
- `41cb173`: `plot_politeness_by_direction` in `src/thesis/analysis/plots.py` draws
  `docs/figures/politeness_by_direction.png` from that manifest.
- Progress entries 12-25 19:56, 12-26 07:56, 12-26 19:56.

## Done this session (OneDrive, `Results overview.md`, not in the repo)

- 2.4 Layer 1 table: per-direction hit rates (Down / Peer / Up) and correct/all counts inside the
  balanced accuracy cell, plus a note that correct/all is not balanced accuracy.
- 2.5: table of tone means (SD) per direction for both judges; a line that effects are within
  sender/persona, so they can differ from raw mean differences (real email up vs. peer: +0.14 vs. −0.12).
- 2.6: rewritten for the full politeness run (new table, old run as comparison, new figure copied to
  `results_overview_figures/`, Meaning bullets). Section 1 table: first politeness run used 750, not 720.
- 2.7: table of raw tone and order-share means by stakes level (routine / high), model and direction,
  from `outputs/manifests/stakes_tone_*.json` (`means`).
- 2.8: two decision tables (all scenarios pooled; approve_or_decline only), computed from the
  draw-1 grids' `decision` field, with chi-square p.

## Open items (user has not answered)

- 2.4 Meaning bullet still says "qwen's down replies are spotted 76.5% of the time, real ones 25.2%".
  This overstates: the judge says "down" for 51% of all qwen replies. Suggested rewrite: qwen's replies
  are called "down" 34 points more often when written down than to a peer; real email 4 points.
- Step 4: local measures for the four new writers (overview 2.1-2.3, 2.6-2.8, 3.1-3.3, 3.5).
- When the judges finish: commit `docs/full_benchmark_judges.md` and `outputs/manifests/judges_full_real.json`,
  update overview 2.4, 2.5 and section 0. Never commit `cost_ledger.csv` before then.

## Useful facts

- Direction effects everywhere are `measure ~ direction + C(cluster)` with peer ("lateral") as reference
  (`fit_direction_fixed_effects`, `src/thesis/analysis/hierarchy.py`), so coefficients are down − peer
  and up − peer within sender (real) or persona (models).
- The tone sample: 250 per direction per writer (`balanced_sample`, seed 20261030), real side 720 frozen
  emails (`judged_real_directions`). Balancing was only to save Groq calls.
- WSL files can be edited from Windows via `\\wsl.localhost\Ubuntu\home\eunai9\projects\thesis\...`.

## Suggested skills

- `superpowers:verification-before-completion` before reporting numbers or saying a run is done.
- `superpowers:systematic-debugging` if a judge run dies or counts stop moving for more than a day.
- `dataviz` before drawing or changing any figure.
- `thesis-english-polisher:thesis-english-polisher` if the user pastes thesis text for wording help.
