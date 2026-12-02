# Handoff 2026-12-02 20:40

This session updated the reference-paper notes in the OneDrive thesis folder. No experiments were run. No code changed.

## What was done

For every subfolder of `Reference Papers/` in the OneDrive thesis folder, the .md notes were rewritten:

1. Each paper now has **Motivation, Background, Method, Outcome** (plus "Why it matters" where the old file had it).
2. Title format: `Title(year) - authors (link)`. Every link was checked by opening it.
3. `lit-scout` was run per folder. Its results are in a "More papers from the literature search" section at the end of each file, marked as abstract-only or snippet-only.
4. Claims in the old notes were checked against the papers. Each file starts with a "Corrections made on …" list.

Files (all under `OneDrive/문서/2. 대학원/LMU S&DS/Thesis/Reference Papers/`):

- `Identifying Hierarchy in Text/identifying_hierarchy.md` (12 PDFs read)
- `authoritativeness search/authoritativeness-detection-text-research.md` and `holistic-tone-authoritativeness-research.md` (13 PDFs)
- `LLM-as-a-judge for communication and emotion/llm-as-judge-communication-emotion-research.md` (12 papers, read online)
- `LLM simulator mirroring search/llm-email-simulator-mirroring-research.md` (12 papers, online)
- `Similarity Between Generated and Empirical Text/similarity-between-generated-and-real.md` (7 papers, online)
- `LLMs reliability/llms-reliability.md` (10 papers, online)
- `LLM agent in social interaction/llm-agent-in-social-interaction.md` (6 PDFs from the `Reference Papers` root; contains an embedded base64 image on its last line — keep it unchanged when editing)
- `Psychological(background theory)/background-psychological-theory.md`

Backups of every old version: `Thesis/backups/*_2026-12-01_before_details.md` and `*_2026-12-02_before_details.md`.

The user's design-mapping sections inside these files (e.g. "Part 4/Part 5 … supports the existing design", marker tables, rubric tables, prompt tables) were kept, with only small marked caveats.

## Do-not-cite list found this session

- arXiv 2505.13514 (Induction Head Toxicity) — withdrawn by author.
- arXiv 2606.19544 (Reliability without Validity) — withdrawn by arXiv admins.
- "Zhu et al. 2025 position-bias distillation" — does not exist under that name.
- A politeness-judge figure "91%, κ 0.88" attributed to arXiv 2611.09768 — not in that paper.

## Rules the user set or confirmed (see memory for the full list)

- Plain, short sentences in everything (CLAUDE.md).
- The user writes the thesis text; give drafts in chat only.
- Notes for new papers were added without downloading them into OneDrive ("without download, just add to md file"). Papers were read online into the scratchpad only.

## Open items

1. **Offered, no answer yet:** write notes in the same format for the ~18 PDFs that sit loose in the `Reference Papers` root with no .md (e.g. Generative Agents, Simulating Teams, Moral Mazes, Organizational Silence, Horton's Simulated Economic Agents, SOTOPIA, the CommCoach/Trucey/PersuGPT PDFs already covered in `LLM agent in social interaction`). Ask before starting.
2. Still unanswered from the 2026-11-30 handoff (`docs/general_handoff_2026-11-30_1702.md`): delete the old LaTeX skeleton `thesis/` on main? Do not delete without a yes. The other open items in that handoff (factual points in the user's outline, decisions for the supervisor) are unchanged.
3. Findings from the reading that the user may want to act on later (not requested yet):
   - Judges may favor LLM-written over human-written text (G-Eval, Wataoka, JUDGE-BENCH, SOTOPIA). Relevant to Q3 when judges score real Enron replies.
   - 3 judge runs may be too few for borderline items (Coin Flip Judge: ~11 runs needed). κ can mislead with skewed labels (Gwet AC1).
   - EnronSR (Shay et al., ICWSM 2024) is the closest existing benchmark: real Enron emails with human and AI replies.
   - MAUVE is optimistic at small n; Biber features need ~400 tokens (emails are shorter).

## How the reading was done (practical)

- pypdf is not installed system-wide. It was installed to the session scratchpad with `py -m pip install --target <scratchpad>/pylib pypdf pillow` and run with `PYTHONPATH=<scratchpad>/pylib py -X utf8 extract.py <pdf_dir> <txt_dir>`. The scratchpad is session-specific; redo this in a new session.
- The Cotterill PDF is scanned; it was read by extracting page images (pillow) and viewing them.
- The arXiv API search returned nothing; WebSearch and the ACL Anthology volume pages worked for finding IDs.

## Suggested skills

- None needed for editing notes. Answer in chat.
- `lit-scout` agent: if the user wants more papers for a folder or the root PDFs.
- `results-verifier` agent: only before numbers go into a chapter (expensive).
