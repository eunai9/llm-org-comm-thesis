# Session handoff, 2026-12-18 13:02

Branch: `layer1-consensus-tone`. Previous handoff: `docs/general_handoff_2026-12-16_1925.md`.
The user reads results in `Results overview.md` (OneDrive Thesis folder, Windows side).

## Main record: `docs/additional_experiments.md`

New this session. It holds the plan and a dated progress log for two experiments:
1. Four more local writers (llama3.1:8b, qwen2.5:7b, qwen3:8b, qwen3.5:4b).
2. gpt-oss-20b / gpt-oss-120b judges on all 2,706 strict real emails (Groq).

Read it first. It has the counts, speeds, Ollama command and expected end dates.
The user wants it kept SIMPLE and CLEAR and updated every 12 hours.

## 12-hour updates

The update was a session-only cron job (07:53 / 19:53). It dies with this session. Recreate it
with CronCreate in the new session if the user still wants it. The prompt used: check tmux and
logs for both experiments, restart dead runs, append a short dated entry under each experiment's
"### Progress", commit only `docs/additional_experiments.md` (plus own new outputs) and push,
tell the user in 3-5 lines.

## Running now (WSL tmux)

- `ollama_capped`: Ollama with a 6 GB cap and `LLAMA_ARG_CACHE_RAM=0`. The prompt cache must
  stay off: without it Ollama grew past the cap and was killed (Dec 16 21:39).
- `local_writers`: `scripts/run_local_writers.sh full ...`. llama3.1:8b done (05:01 Dec 18).
  qwen2.5:7b in Design B. Then qwen3:8b, qwen3.5:4b. All done around Dec 22. Log
  `logs/local_writers.log`. Steps retry 20 times; replies are cached.
- `full_judges_120b`, `full_judges_20b`, `wake_watchdog`: Groq judge runs, unchanged order
  (user said keep it). Restart commands in the previous handoff.
- Windows: a hidden PowerShell keep-awake process (started Dec 17 00:06, PID 29564, script in the
  old session's scratchpad) stops idle sleep. The screen was turned off. Lid close can still sleep.

## Outputs per new writer (data/interim, not in git)

`pairs_<slug>.parquet` (A), `q1_direction_grid_<slug>_full.parquet` (B),
`q1_persona_grid_<slug>_pilot.parquet` (C), slug = model with `:` and `.` replaced by `_`.
Design B also writes `outputs/manifests/q1_full_grid_<model>.json` and a figure; commit those.
The Design A reply column is `generated_reply`.

## Next work

1. When each model finishes: commit its manifest/figure, note it in the progress log.
2. After all four: step 4 local measures (overview sections 2.1-2.3, 2.6-2.8, 3.1-3.3, 3.5).
   Check how the existing writers' measures were run before writing new code.
3. Open user decision: Groq judging for the new writers (300 or 750 per model, or none). It only
   starts after the full-benchmark judge runs finish (late January).
4. When the judge runs finish: commit `docs/full_benchmark_judges.md` and
   `outputs/manifests/judges_full_real.json`, update overview sections 2.4, 2.5 and section 0.

## Answered in chat this session (no file change unless noted)

- Free tiers: Groq about 100 calls/day/model in practice; NVIDIA about 40 requests/min, no
  credits. NVIDIA does not list gpt-oss-120b on our key (33 models).
- DeepSeek on NVIDIA: 410 Gone (end of life). It stays removed from the project.
- Why rank 6 was dropped but Managing Director kept: rank 6 has no Trading/Legal people and the
  highest memorization risk; rank 5 passes the 3-person floor only because the floor counts
  addresses (2 people, 3 addresses). Offered: state as a limitation. User has not decided.
- Persona memory: the Memory paragraph in overview section 1.1 was rewritten (how events and
  habits are generated, retrieval, prompt block, made once by Llama 3.2 3B and shared by all
  writers).

## Do not commit

`outputs/manifests/cost_ledger.csv`, the judge report/manifest until done, and other sessions'
untracked files. Commit own files by name.

## Suggested skills

- `superpowers:verification-before-completion` before reporting new numbers.
- `superpowers:writing-plans` before planning step 4 (local measures for the new writers).
- `dataviz` if figures for the new writers are made.
- `superpowers:systematic-debugging` if a run dies again.
