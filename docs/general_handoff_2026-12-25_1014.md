# Session handoff, 2026-12-25 10:14

Branch: `layer1-consensus-tone` (not `main`). Previous handoffs: `docs/general_handoff_2026-12-18_1302.md`,
`docs/general_handoff_2026-12-16_1925.md` (restart commands for all tmux runs are there).

## State

- **Experiment 1 (four local writers) is finished.** See section 1 of `docs/additional_experiments.md`.
  Ollama and the `local_writers`/`ollama_capped` sessions are stopped on purpose. Do not restart them.
- **Experiment 2 (Groq judges on all 2,706 strict real emails) is running.** tmux sessions
  `full_judges_120b`, `full_judges_20b`, `wake_watchdog`. Progress is logged in section 2
  "### Progress" of `docs/additional_experiments.md` (last entry 2026-12-25 07:56, commit 275b62e).
  Latest counts: tone 120b 1,508, tone 20b 1,591, Layer 1 813 (of 2,706). Pace is about 45 per 12 hours
  per judge, because Groq stops at its daily cap (HTTP 429, exit 75) and retries every hour. This is normal.
  Tone should finish around Jan 7, Layer 1 around Jan 28.
- If WSL shut down (laptop sleep), `tmux ls` fails. Restart the three sessions with the commands
  in the 12-16 handoff. The cache keeps all progress.

## The 12-hour update job must be recreated

The cron job (`53 7,19 * * *`) lived only in the old session. Recreate it with CronCreate. Its prompt:

> 12-hour update for the thesis Groq judge runs. Check tmux sessions and logs
> (`logs/full_judges_120b.log`, `logs/full_judges_20b.log`; `python -m thesis.analysis.judges_full_real status`).
> Restart any dead run. Rebuild the report (`python -m thesis.analysis.judges_full_real report`) and read
> the effects from the "Full strict benchmark (updated)" rows of `docs/full_benchmark_judges.md`.
> Append a short dated entry under section 2 "### Progress" of `docs/additional_experiments.md`.
> Only the newest entry has a table; delete tables from older entries, keep their text.
> Rows: tone gpt-oss-120b, tone gpt-oss-20b, Layer 1 gpt-oss-120b. Cell: "finished/total (+N update: mm.dd hh:mm)",
> N = scored since the previous table; when complete "2,706/2,706 (finished: mm.dd hh:mm)" and stop updating that row.
> When all three are finished, write a last entry, tell the user, and CronDelete the job.
> Commit only `docs/additional_experiments.md` by name, push. Tell the user the table plus 1-3 lines.

How to write the entry safely: use a Python script file (not inline shell with backticks).
The pattern: partition the file on `"## 2. Judges on all"` and then `"### Progress"`, remove all lines
starting with `|` from the progress part, append the new entry. Read the script file before overwriting it
(a failed Write once re-ran the old script and duplicated an entry, fixed in 1e9f24a). Add an
`assert` that the new date is not already in the file.

## Do not commit yet

`outputs/manifests/cost_ledger.csv`, `docs/full_benchmark_judges.md`, `outputs/manifests/judges_full_real.json`
(commit the last two only when the judge runs are done). The untracked `docs/figures/embedding_*` files
belong to other sessions; leave them.

## Work done this session outside the repo (OneDrive folder)

- `Results overview.md`: section 3.1 got four Llama mirroring examples. Section 2.1, robustness check 1, got a
  table of order share, effect and p-value for real email cut to each model's reply length
  (numbers from `outputs/manifests/q1_models_full.json`, `vs_real_length_matched`; cut shares computed with
  `truncate_sentences`). Key point: cutting explains the effect gap, not the level gap.
- `project_instructions.md` and `thesis_writing_instructions.md`: Chapter 4 is now "Measures" only;
  Ch. 5-7 open with a setup paragraph (setting, measure, toolkit, then results); no repetition of tools,
  HC3/Holm to the appendix if space is tight.
- `Reference papers (md)/`: markitdown conversions of all reference PDFs (Cotterill 2014 is image-only, empty).

## Open offers (user has not answered)

- Step 4: local measures for the four new writers (overview sections 2.1-2.3, 2.6-2.8, 3.1-3.3, 3.5).
  Check how the existing writers' measures were run first.
- When the judges finish: commit the report files and update overview sections 2.4, 2.5 and section 0.

## Suggested skills

- `superpowers:verification-before-completion` before reporting numbers or claiming a run is done.
- `superpowers:systematic-debugging` if a judge run dies or the status counts stop moving for more than a day.
- `thesis-english-polisher:thesis-english-polisher` if the user pastes thesis text for wording help.
