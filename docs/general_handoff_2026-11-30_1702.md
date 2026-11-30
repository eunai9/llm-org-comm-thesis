# Handoff 2026-11-30 17:02

The user has started to write the thesis. This session made the outline. No experiments were run.

## What was done

- Added sections 2.7, 2.8 and the per-item Q2 rubric table (3.4) to `Results overview (2026-11).md` in the OneDrive thesis folder. A backup is in `backups/`.
- Built a 40-page paragraph outline. Then the user wrote their own outline. It is the **final outline**. It is saved in memory as `thesis-outline-final.md`. Keep its chapter and section structure. The content inside may change.
- Suggested section titles for that outline, in chat only.
- Committed a LaTeX skeleton, `thesis/` on main (commit 3708338). The user then said they write the thesis themselves, in chat only. The skeleton follows an older structure.

## Rules the user set this session (all in memory)

- The user writes the thesis text. Give outlines and drafts in chat, in plain markdown. No LaTeX, no code blocks, no thesis files.
- The main text must be 40 pages or less (`thesis-length-35-70-pages.md`).
- Do not restructure the outline. The user rejected a KDD-style version.

## Open items

1. **Ask the user:** delete the `thesis/` folder on main? It was asked twice, with no answer yet. Do not delete it without a yes.
2. **Factual points in the user's outline that conflict with results.** They were flagged once on 2026-11-29. The user decides. Remind them only when they write these sections:
   - 3.2: only Llama is under 8B and local.
   - 5.1: "2-3x" is the overall order rate, not the direction effect.
   - 7.1: only the direction task fails consistency for the smaller judges.
   - 7.2: there is no self-preference with qwen as the reference.
   - 2.3: the thesis uses power and politeness markers, not emotion.

   Details are in the memory file.
3. Older items from `docs/general_handoff_2026-11-23_1732.md`, not requested now:
   - Deck fixes.
   - A deck slide for sections 25 and 26.
   - A results-verifier run on sections 24-26.
   - Follow-ups: Llama with all three draws, the 20b tone judge per scenario, keyword-marker validation.
4. Decisions for the user or supervisor:
   - Whether human coding will be done.
   - Whether Design C is a main result or a robustness check.
   - Whether to keep "Decision-Making" in the title.

## Where things are

- Results numbers: `Results overview (2026-11).md` (OneDrive) and `PROGRESS_llms.md` (this repo).
- Reference papers: `Reference Papers/` in OneDrive. pypdf extraction needs `py -I -X utf8`.

## Suggested skills

- None needed for writing help. Answer in chat.
- `lit-scout` agent: if the user asks for KDD or related-work papers.
- `results-verifier` agent: before numbers go into a chapter. It is expensive, so use it only for those.
