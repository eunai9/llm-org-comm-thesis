# Handoff — 2026-12-14 21:35

Session ran from the OneDrive Thesis folder (Windows). The repo is in WSL at `~/projects/thesis`, branch `layer1-consensus-tone`. See `CLAUDE.md` in the OneDrive folder for access. HANDOVER.md and PROGRESS.md are deprecated; do not use them.

## What was done (see commits for detail)

- `2ea9438`, `a3d7602`, `2f65099` on `layer1-consensus-tone` (pushed). Read the commit messages.
- **Hand matching of employees to mailboxes** (`data/external/address_overrides.csv`, documented in `data/external/SOURCES.md`). Fixes 7 misspelled mailbox keys, splits 8 ambiguous keys (13 people), restores Greg Whalley and Stephanie Panus, removes 13 assistant/wrong-person addresses. Result: 149 ranked people, 179 addresses (was 127 / 164).
  - Used **only** by the real-email benchmark: `python -m thesis.analysis.q1_real` now applies it by default; `--plain` gives the old join (`*_plain` outputs).
  - Samples (S_shots, S_real_eval, S_label) and the frozen personas still use the old automatic join, on purpose (changing them would change all generated replies).
- **Benchmark re-run** (no model calls): strict 2,706 emails / 131 senders (was 2,202 / 107). Re-ran `q1_real`, `q1_models` (full grids), `q1_measures`.
- **2.4–2.6 re-run from cache only**: the old fixed-seed real samples could not be redrawn (benchmark file row order is not fixed). Already-judged emails were frozen in `outputs/manifests/judged_real_emails.json` (layer1: 1,074; tone: 720). `role_inference`, `role_cues`, `tone_judge` read this list. `sample_real_directions` now sorts before sampling.
- **`Results overview.md`** (OneDrive) updated: section 0 data part shortened (matching table with examples, people table, benchmark table, persona table with own-role counts); sections 2.0–2.6 and 4.3 updated with new numbers.
- 50-thread check: 48/50 correct, done by Claude, not a person. Marked file `data/interim/threads_review_sample_marked.txt` (git-ignored).

## Key results to know

- 2.1 real writing-down effect on orders: sender fixed effects +0.201 (p=.057, was .034); main mixed model +0.289 (p<.001). User has not decided which fit is primary.
- 2.3: "please" and style matching now differ by direction in real email; noted in caveats, not added back.
- 2.4 Layer 1 real 36.3%; 2.5 tone and 2.6 politeness still show no real-email direction effect.
- Between-judge tone kappa on real email: 0.62 (720 emails).
- Incoming–reply pairs in the corpus (answered in chat only): 33,082 total; 11,068 with both emails in the frame; 689 with both senders ranked and in frame.

## Open items

- Tone, politeness and two-judge figures in `results_overview_figures/` (OneDrive) are from the earlier sample; they were made ad hoc, no module regenerates them. Numbers in text/tables are current.
- **Groq now allows only 100 requests/day per model** (gpt-oss-120b, gpt-oss-20b, qwen). Any new judge or generation run is slow. The `.env` key must be exported before runs: `set -a; source .env; set +a` (the code does not load `.env`).
- `judge_consensus.py` still draws real emails the old way; not used in the overview.
- Persona floor counts addresses, not people (Managing Director personas = 2 people). Reported as a limit; not changed.
- Klimt & Yang (2004) citation and the original source of the job titles are marked [CITATION NEEDED] in the overview.
- `outputs/manifests/cost_ledger.csv` is modified by other runs; do not commit it with your own work.
- The ad hoc scripts used this session are in the old session scratchpad (temporary, may be gone): the pair count and the cache scan that built `judged_real_emails.json`.

## Suggested skills

- `anthropic-skills:thesis-english-polisher` — if the user pastes thesis text based on these results.
- `dataviz` — if regenerating the tone/politeness/two-judge figures.
- `superpowers:verification-before-completion` — before claiming any re-run or number is final.
- `mattpocock-skills:handoff` — at the end of the next session.
