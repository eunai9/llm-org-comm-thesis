# Handoff, 2026-12-05 11:03

## State
- Repo: `~/projects/thesis` (WSL), branch `layer1-consensus-tone`. Last own commit: `2faa31e` (Llama gate manifests), pushed.
- Main results file: `Results overview.md` in the OneDrive Thesis folder. It is current to December 3.
- The untracked figures in `docs/figures/` and the modified `cost_ledger.csv` belong to other sessions or runs. Do not commit them.

## Done this session
- Thesis writing guide from four KDD 2026 papers:
  - `thesis_writing_instructions.md` (full version);
  - `project_instructions.md` (short version, used as the Claude Projects instructions).
  - Both contain the no-hallucination rule ([CITATION NEEDED]).
- `outline draft.txt` now uses the new section titles.
- `Results overview.md` covers all four models, without DeepSeek:
  - 2.7 stakes/tone, 3.2 giveaway words, 4.1–4.2 Llama judge.
  - Llama gates: tone weighted κ 0.657 (passes); direction κ 0.064 on 300 items (fails).
- Code: `stakes_tone.py` gained `--writer`/`--compare`. `role_inference.py` gained `--gate-only` and now skips JSON failures. Commits: 1126372, 904a340, 85a0496, 2faa31e.

## Running jobs (tmux; these do not notify)
| tmux | What | Log | Output |
|---|---|---|---|
| `qwen_role_gate` | qwen direction gate, 900 Groq calls | `logs/role_gate_qwen.log` | `outputs/manifests/role_inference_gate_qwen_qwen3_8_27b.json` |
| `qwen_personas` | qwen Design C (40 personas), about 650 replies left | `logs/q1_personas_qwen_pilot.log` | `outputs/manifests/q1_personas_qwen_pilot.json` |
| `ollama`, `wake_watchdog` | Support processes | `~/ollama_serve.log` | — |

- Both qwen jobs share the Groq daily limit. They often hit 429 errors and cool down for 1800 s. This is normal.
- The runner scripts are `~/role_gate_runner.sh` and `~/q1_personas_runner.sh`.
- After a shutdown, restart Ollama first (see the memory note).

## Next steps
1. When the qwen direction gate finishes:
   - report κ together with n, the number of items valid on all three passes (many items skip on JSON 400 errors);
   - add a qwen row to the 2.4 gate table, and update 4.3 and the Q3 summary row;
   - commit the manifest and push.
2. When qwen Design C finishes:
   - run the persona analysis for qwen;
   - add qwen to overview sections 1.5, 2.2 and 2.3, and remove it from the "What is still open" table;
   - commit and push.
3. Mismatch to check with the user: `project_instructions.md` §3.2 says Llama is 8B, but the thesis model is llama3.2:3b. Ask before fixing it.

## Suggested skills
- `superpowers:verification-before-completion`: run this before reporting any κ or result.
- `dataviz`: use this if a qwen persona figure is needed.
- `superpowers:systematic-debugging`: use this if a runner stalls or crashes.
- Agents: `experiment-runner` for the persona analysis rerun; `results-verifier` before numbers go into a chapter.
