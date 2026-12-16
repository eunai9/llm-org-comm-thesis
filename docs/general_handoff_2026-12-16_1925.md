# Session handoff, 2026-12-16 19:25

Branch: `layer1-consensus-tone`. Previous handoff: `docs/general_handoff_2026-12-14_2135.md`.
The user reads results in `Results overview.md` (OneDrive Thesis folder, Windows side).

## What was done this session (already committed and pushed)

- `0e06364`: new `src/thesis/analysis/judges_full_real.py` (+ `scripts/run_full_real_judges.sh`,
  `tests/test_judges_full_real.py`). It scores all 2,706 strict real emails with the Layer 1 judge
  (gpt-oss-120b@low) and the tone judges (gpt-oss-120b@low, gpt-oss-20b@low) on Groq, and writes
  the comparison report `docs/full_benchmark_judges.md`. Also `politeness.py --real-set strict`
  and the docstring fix in `src/thesis/sim/real_stimuli.py` (183 replies from 121 threads).
- `c9f4645`: politeness on all 2,706 strict emails (`outputs/manifests/politeness_strict.json`).
- `Results overview.md` (not in git): section 0 got two funnel tables (114,636 -> 2,706, and
  the S_shots funnel), and a per-measure sample-size table with down/peer/up columns.
  Section 2.6 now uses the 2,706 politeness result. "183 threads" wording fixed in 3 places.

## Running now (WSL tmux)

- `full_judges_120b`: tone, then layer1. `full_judges_20b`: tone. `wake_watchdog`.
- Logs: `logs/full_judges_120b.log`, `logs/full_judges_20b.log`. Progress:
  `python -m thesis.analysis.judges_full_real status`. At 19:00: tone 120b 720/2706,
  tone 20b 803/2706, layer1 813/2706. Groq cap is 100 calls/day/model. Expected: 20b tone
  done ~early January; 120b tone + layer1 done ~late January.
- Restart command (if tmux is gone), from the repo root:
  `tmux new-session -d -s full_judges_120b 'bash scripts/run_full_real_judges.sh openai/gpt-oss-120b@low tone layer1 >> logs/full_judges_120b.log 2>&1'`
  and the same with `openai/gpt-oss-20b@low tone` into `full_judges_20b`, plus
  `tmux new-session -d -s wake_watchdog 'bash ~/wake_watchdog.sh'`.
- When done: commit `docs/full_benchmark_judges.md` + `outputs/manifests/judges_full_real.json`,
  then update overview sections 2.4, 2.5 and the section 0 sample-size rows.

## Incident today (important for any local-model run)

Loading llama3.1:8b while another model was loaded ran WSL out of memory (8 GB). The kernel
killed Ollama, then systemd failed `init.scope` and killed tmux and the runners; WSL shut down.
Nothing was lost (cache). Safe way to run Ollama, used for the Qwen 7B timing:
```
tmux new-session -d -s ollama_capped 'OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 ~/.local/bin/ollama serve > /tmp/ollama.log 2>&1'
```
Run benchmarks/generation inside tmux too. Do not run the politeness model or spaCy while a
7-8B model is loaded. Kill `ollama_capped` when finished.

## Next work: four more local writers (planned, NOT started, user has not decided yet)

User wants to try llama3.1:8b, qwen2.5:7b, qwen3:8b, qwen3.5:4b as writers.
Measured on this CPU laptop (no GPU): llama3.2:3b 6.4-7.5 tok/s output; llama3.1:8b ~3 tok/s;
qwen2.5:7b 2.9-3.9 tok/s (prompt read ~12.5 tok/s). 7-8B is about 2.5x slower than 3B
(3B pilot: 832 replies in 4 h 51 min, ~21 s/reply).

Plan given in chat:
1. Setup: `ollama pull qwen3:8b qwen3.5:4b` (others installed). Add `think: false` to the
   payload in `src/thesis/llm/ollama_client.py` for Qwen 3/3.5 (the client sends no think flag
   now; thinking would eat `num_predict`). Add a test. Use the capped Ollama above.
2. Pilot: 30 Design B replies per model (valid replies, thinking off, length, s/reply;
   qwen3:8b 5.2 GB is close to the 6 GB cap).
3. Generation, 1 draw, same prompts as the hosted writers: Design A 183, Design B 1,440,
   Design C 832. Estimate ~35 h per 7-8B model, ~18 h for qwen3.5:4b, ~5 days nonstop total.
   Entry points: `thesis.sim.run --local`, `thesis.analysis.q1 --local`,
   `thesis.analysis.q1_personas --model`. Check how the existing writers' grids were made first.
4. Local measures after generation (free): 2.1-2.3, 2.6, 2.7, 2.8, 3.1, 3.2, 3.3, 3.5.
5. Groq judges are the bottleneck: per model Layer 1 1,440 + tone 750 on gpt-oss-120b.
   Local judges are not an option (8B/7B failed the Layer 1 gate in Oct, kappa -0.013/0.017;
   the judge must stay gpt-oss-120b for comparability).

Open decisions for the user (ask before starting step 5; steps 1-3 can start once the user says go):
- Groq judging for the new models: lean 300/model (~24 days), medium 750, or local measures only.
- Order on gpt-oss-120b: finish the current full-benchmark runs first, or pause them.
- Designs: all of A, B, C, or only A and B.
The user said the tone run may be stopped if memory is needed, but the runners use ~200 MB,
so this is not needed for memory; they only compete for Groq quota.

Model list with Ollama links was given in chat (Llama 3.2/3.1/3, Qwen 2.5/3/3.5/2 fit; Qwen 3.6,
3.8, 4, Llama 3.3/4 are too big). Source pages: https://ollama.com/search?q=llama,
https://ollama.com/search?q=qwen.

## Do not commit

`outputs/manifests/cost_ledger.csv` and the other sessions' untracked files
(`docs/figures/embedding_*`, `mirroring_*`, other manifests). Commit only own files by name.

## Suggested skills

- `superpowers:writing-plans` before turning the four-writer plan into steps.
- `superpowers:test-driven-development` for the `think: false` change in `ollama_client.py`.
- `superpowers:verification-before-completion` before reporting any new numbers.
- `dataviz` if figures for the new writers are made.
