# Additional experiments

A record of experiments added after the main runs. Each one has a plan, then a progress log.
Progress is updated every 12 hours while a run is going. Each experiment has its own progress log.

---

## 1. Four more local writers

### Plan

**Why.** The main results come from four writers (Llama 3.2 3B, gpt-oss-20b, gpt-oss-120b,
qwen3.8-27b). More writers show whether the results hold for other models.

**Models.** All run locally with Ollama, at no cost.

| Model | Size on disk |
|---|---:|
| llama3.1:8b | 4.9 GB |
| qwen2.5:7b | 4.7 GB |
| qwen3:8b | 5.2 GB |
| qwen3.5:4b | 3.3 GB |

**Steps.**

1. Setup. Pull the models. Turn off thinking for Qwen 3 and 3.5 (`think: false`). Thinking
   would use up the output token limit.
2. Pilot. 30 Design B replies per model. Check that replies are valid and how long one reply takes.
3. Generation. Same prompts as the other writers, one draw: Design A (183 replies),
   Design B (1,440), Design C (832). One model at a time.
4. Local measures, no API: sections 2.1-2.3, 2.6, 2.7, 2.8, 3.1, 3.2, 3.3, 3.5.
5. Groq judges (Layer 1 and tone, gpt-oss-120b). Starts only after the current full-benchmark
   judge runs finish (late January). How many replies to judge is not decided yet.

**Time.** About 35 h per 7-8B model and 18 h for qwen3.5:4b. About 5 days in total, nonstop.

**Safety.** Ollama runs with a 6 GB memory cap and one model loaded at a time. On Dec 16, two
loaded models ran WSL out of memory and killed all runs.

```
tmux new-session -d -s ollama_capped 'OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 LLAMA_ARG_CACHE_RAM=0 systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 ~/.local/bin/ollama serve > /tmp/ollama.log 2>&1'
```

**How to run.** `bash scripts/run_local_writers.sh pilot|full MODEL ...`, inside tmux. Logs go
to `logs/local_pilot.log` and `logs/local_writers.log`. Replies are cached, so a stopped run
restarts where it stopped.

### Progress

**2026-12-16 19:50.** Setup done. `think: false` added for Qwen 3 models, with tests. qwen3:8b
and qwen3.5:4b pulled. Pilot started for all four models.

**2026-12-16 19:57.** llama3.1:8b pilot: 5 of 30 replies in about 6.5 min, so about 78 s per
reply.

**2026-12-16 21:31.** Pilot done for all four models. All 120 replies are valid: no empty body,
no missing decision. Qwen 3 output stays short, so `think: false` works.

The full run is 2,455 replies per model (A 183, B 1,440, C 832). Total about 134 h, so it
should end around Dec 22. Full generation started at 21:31 in tmux `local_writers`.

**2026-12-17 00:05.** The full run stopped at 21:39 (about 6 replies in). Ollama went over its
6 GB cap and was killed. Cause: Ollama's prompt cache keeps old prompts in memory, up to 8 GB.
Fix: start Ollama with `LLAMA_ARG_CACHE_RAM=0` (cache off; command above updated). The run
script now retries a failed step up to 20 times, so a timeout after sleep does not stop it.
Restarted at 00:05. The Groq judge runs were not affected. New expected end: about Dec 22-23.

**Sleep.** When the laptop sleeps or hibernates, all runs freeze and continue after wake.

**2026-12-17 08:23.** Running well. No memory kill since the fix. Ollama uses 5.3 GB of 6 GB.

Design A took about 80 s per reply (longer prompts with a real email). Design B takes about
37 s per reply. llama3.1:8b should finish Design B around 18:30 and Design C around 04:00 on
Dec 18.

**2026-12-17 20:23.** Running well. No memory kill. Ollama uses 5.3 GB of 6 GB.

First result, llama3.1:8b Design B (1,440 replies). Writing down gives more orders than writing
to a peer: share of order sentences +0.044 (p=.013); sentence-level +0.21 (p<.001,
persona-clustered). Writing down also hedges less: -0.027 (p=.007). Writing up shows no effect.
Real email shows a similar down effect (+0.049). This is a first look; the full measures come
in step 4. Files: `outputs/manifests/q1_full_grid_llama3.1_8b.json`,
`docs/figures/q1_full_grid_vs_real_llama3.1_8b.png`.

Design C runs at about 48 s per reply. llama3.1:8b should finish around 05:30 on Dec 18, then
qwen2.5:7b starts.

**2026-12-18 08:23.** llama3.1:8b is done (05:01). qwen2.5:7b is running. No memory kill.
Ollama uses 4.9 GB of 6 GB.

All llama3.1:8b replies have a body. Mean length: Design A 36.3 words, B 30.0, C 35.9.
qwen2.5:7b Design A: 183 valid, mean 21.7 words. qwen2.5:7b should finish around 07:00 on
Dec 19. All four models should be done around Dec 22.

**2026-12-18 20:23.** All runs are alive. qwen2.5:7b is near the end of Design B. No problem.

qwen2.5:7b Design B should finish around 21:45. Design C then takes about 11 hours, so
qwen2.5:7b should be done around 09:00 on Dec 19.

**2026-12-19 08:24.** WSL shut down overnight. The laptop likely slept after 00:46. All runs
were down until 08:23, when I restarted them. Nothing was lost: Design C picked up from its
cache at 400 replies. qwen2.5:7b Design B finished at 20:48 on Dec 18.

qwen2.5:7b Design B, first look: no rank effect on order sentences. Down vs. peer +0.06
(p=.34), up vs. peer +0.05 (p=.42), sentence level, persona-clustered. Hedging down -0.010
(p=.07). Files: `outputs/manifests/q1_full_grid_qwen2.5_7b.json`,
`docs/figures/q1_full_grid_vs_real_qwen2.5_7b.png`.

qwen2.5:7b Design C should finish around 15:00 today. The overnight stop moves the end of all
four models by about 8 hours, to about Dec 22-23.

**2026-12-19 20:23.** All runs are alive. No problem. qwen2.5:7b is done (Design C finished
11:51). qwen3:8b finished Design A at 14:57 and is in Design B.

qwen3:8b Design A: 183 replies, none empty, mean 25.6 words. Design B runs at about 50 replies
per 28 minutes, so it should finish around 04:30 on Dec 20. All four models should be done
around Dec 21-22.

**2026-12-20 08:23.** All runs are alive. qwen3:8b finished Design B at 04:26 and is in
Design C. One Ollama timeout at 22:22 on Dec 19; the step retried once and went on from the
cache. No reply was lost.

qwen3:8b Design B, first look: no rank effect on order sentences. Down vs. peer -0.05
(p=.42), up vs. peer -0.11 (p=.10), sentence level, persona-clustered. Hedging shows no effect
either. The reply-level model warns that persona variance is zero; the sentence-level result
is not affected. Files: `outputs/manifests/q1_full_grid_qwen3_8b.json`,
`docs/figures/q1_full_grid_vs_real_qwen3_8b.png`.

qwen3:8b Design C runs at about 100 replies per hour and should finish around 13:00 today.
qwen3.5:4b then starts. All four models should be done around Dec 21-22.

**2026-12-20 20:23.** All runs are alive. No problem. qwen3:8b is done (Design C finished
13:05). qwen3.5:4b finished Design A at 15:37 and is in Design B.

qwen3.5:4b Design A: 183 replies, none empty, mean 39.2 words. Design B runs at about 50
replies per 25 minutes and should finish around 03:30 on Dec 21. Design C then takes about
9 hours, so all four models should be done around 12:30 on Dec 21.

**2026-12-21 08:23.** All runs are alive. No problem. qwen3.5:4b finished Design B at 03:20
and is in Design C, the last step.

qwen3.5:4b Design B, first look: writing down to someone uses more order sentences than
writing to a peer, +0.22 (p<.001, sentence level, log-odds, persona-clustered). Up vs. peer
shows no effect (-0.08, p=.18). Hedging shows no clear effect. So two of the four new writers
show a down effect (llama3.1:8b and qwen3.5:4b) and two do not (qwen2.5:7b and qwen3:8b).
Files: `outputs/manifests/q1_full_grid_qwen3.5_4b.json`,
`docs/figures/q1_full_grid_vs_real_qwen3.5_4b.png`.

Design C runs at about 100 replies per 55 minutes and should finish around 11:00 today.
Then all four models are done, and Ollama can be stopped.

**2026-12-21 20:23.** Generation is done for all four models. qwen3.5:4b finished Design C at
10:42; all 832 replies are valid. Ollama (`ollama_capped`) was stopped at 20:23 to free memory.

Next: step 4, the local measures for the four new writers (results overview sections 2.1-2.3,
2.6-2.8, 3.1-3.3, 3.5).

**2026-12-22 08:23.** No change. Generation for all four models is done (last on 12.21 10:42).
Step 4, the local measures, has not started yet. Generation is finished, so this section gets
no more 12-hour updates.

| Model | Design A (183) | Design B (1,440) | Design C (832) |
|---|---|---|---|
| llama3.1:8b | 183/183 (finished: 12.17 03:19) | 1,440/1,440 (finished: 12.17 18:25) | 832/832 (finished: 12.18 05:01) |
| qwen2.5:7b | 183/183 (finished: 12.18 07:50) | 1,440/1,440 (finished: 12.18 20:48) | 832/832 (finished: 12.19 11:51) |
| qwen3:8b | 183/183 (finished: 12.19 14:57) | 1,440/1,440 (finished: 12.20 04:26) | 832/832 (finished: 12.20 13:05) |
| qwen3.5:4b | 183/183 (finished: 12.20 15:37) | 1,440/1,440 (finished: 12.21 03:20) | 832/832 (finished: 12.21 10:42) |

---

## 2. Judges on all 2,706 strict real emails (gpt-oss-20b and gpt-oss-120b)

### Plan

**Why.** Sections 2.4 and 2.5 of the results overview used only the real emails the judges had
scored earlier. Part of those came from the loose benchmark. This run scores every email of the
strict benchmark (2,706), so the real-email baseline uses the final email set.

**Runs.** All on Groq, free tier.

| Run | Judge | tmux session |
|---|---|---|
| Tone (section 2.5) | gpt-oss-120b@low | `full_judges_120b` (tone first, then Layer 1) |
| Layer 1 (section 2.4) | gpt-oss-120b@low | `full_judges_120b` |
| Tone, second judge | gpt-oss-20b@low | `full_judges_20b` |

**Limit.** Groq allows about 100 calls per day per model. Emails are scored in a fixed random
order, so a partial set is a random subset.

**Expected end.** gpt-oss-20b tone: early January. gpt-oss-120b tone and Layer 1: late January.

**When done.** Commit `docs/full_benchmark_judges.md` and
`outputs/manifests/judges_full_real.json`. Then update sections 2.4, 2.5 and the section 0
sample-size rows of the results overview.

**How to check.** `python -m thesis.analysis.judges_full_real status`. Logs:
`logs/full_judges_120b.log`, `logs/full_judges_20b.log`.

### Progress

**2026-12-16 19:57.** Both runs are going.

Results so far (tone, full strict set): no clear rank effect with either judge. Down vs. peer
+0.16 (p=.38) with gpt-oss-120b and +0.12 (p=.60) with gpt-oss-20b.

**2026-12-17 08:23.** Both runs are going. They hit Groq's limit often and retry every hour.

Tone, still no clear rank effect. Down vs. peer: +0.16 (p=.35) with gpt-oss-120b, +0.06
(p=.77) with gpt-oss-20b. Up vs. peer: -0.12 (p=.50) and -0.17 (p=.39). Layer 1 is unchanged:
balanced accuracy 37.8% (chance 33.3%).

**2026-12-17 20:23.** Both runs are going. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.18 (p=.27) with gpt-oss-120b, +0.08
(p=.71) with gpt-oss-20b. Up vs. peer: -0.11 (p=.54) and -0.11 (p=.57). Layer 1 unchanged
(37.8%).

**2026-12-18 08:23.** Both runs are going. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.21 (p=.19) with gpt-oss-120b, +0.13
(p=.53) with gpt-oss-20b. Up vs. peer: -0.07 (p=.70) and -0.02 (p=.91). Layer 1 unchanged
(37.8%).

**2026-12-18 20:23.** Both runs are going. They stop at Groq's daily cap and retry every hour.
No problem.

Tone, still no clear rank effect. Down vs. peer: +0.15 (p=.34) with gpt-oss-120b, +0.13
(p=.53) with gpt-oss-20b. Up vs. peer: -0.11 (p=.54) and -0.05 (p=.78). Layer 1 unchanged
(37.8%).

**2026-12-19 08:24.** Both runs were down overnight (WSL shut down) and were restarted at 08:23.
Little was lost: they were waiting on Groq's daily cap anyway.

Only 16-17 more emails each since the last update, so the effects are as before: no clear
rank effect in tone. Layer 1 unchanged (37.8%).

**2026-12-19 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.11 (p=.52) with gpt-oss-120b, +0.13
(p=.51) with gpt-oss-20b. Up vs. peer: -0.12 (p=.50) and -0.08 (p=.65). Layer 1 unchanged
(37.8%).

**2026-12-20 08:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.13 (p=.43) with gpt-oss-120b, +0.15
(p=.43) with gpt-oss-20b. Up vs. peer: -0.09 (p=.61) and -0.07 (p=.70). Layer 1 unchanged
(37.8%).

**2026-12-20 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.15 (p=.36) with gpt-oss-120b, +0.19
(p=.27) with gpt-oss-20b. Up vs. peer: -0.06 (p=.77) and -0.03 (p=.86). Layer 1 unchanged
(37.8%).

**2026-12-21 08:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.15 (p=.37) with gpt-oss-120b, +0.15
(p=.44) with gpt-oss-20b. Up vs. peer: -0.07 (p=.74) and -0.08 (p=.69). Layer 1 unchanged
(37.8%).

**2026-12-21 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.10 (p=.57) with gpt-oss-120b, +0.14
(p=.46) with gpt-oss-20b. Up vs. peer: -0.08 (p=.67) and -0.06 (p=.78). Layer 1 unchanged
(37.8%).

**2026-12-22 08:23.** WSL shut down overnight (after 00:13), so both runs stopped. They were
restarted at 08:23 and go on from the cache. Little was lost: they were waiting on the Groq
daily cap anyway.

Tone, still no clear rank effect. Down vs. peer: +0.11 (p=.53) with gpt-oss-120b, +0.13
(p=.52) with gpt-oss-20b. Up vs. peer: -0.09 (p=.66) and -0.04 (p=.83). Layer 1 unchanged
(37.8%).

**2026-12-23 07:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem. Each judge scored about 120 emails in the last day.

Tone, still no clear rank effect. Down vs. peer: +0.06 (p=.71) with gpt-oss-120b, +0.11
(p=.55) with gpt-oss-20b. Up vs. peer: -0.12 (p=.53) and -0.07 (p=.72). Layer 1 unchanged
(37.8%). At about 120 a day, tone should finish around Jan 2-3 and Layer 1 around Jan 19.

**2026-12-23 19:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.09 (p=.61) with both judges. Up vs. peer:
-0.10 (p=.58) and -0.10 (p=.62). Layer 1 unchanged (37.8%).

**2026-12-24 07:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.09 (p=.58) with gpt-oss-120b, +0.06
(p=.74) with gpt-oss-20b. Up vs. peer: -0.10 (p=.59) and -0.11 (p=.56). Layer 1 unchanged
(37.8%). The pace is about 90 a day, so tone should finish around Jan 7 and Layer 1 around
Jan 28.

**2026-12-24 19:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.08 (p=.64) with gpt-oss-120b, +0.08
(p=.69) with gpt-oss-20b. Up vs. peer: -0.12 (p=.48) and -0.09 (p=.61). Layer 1 unchanged
(37.8%).

**2026-12-25 07:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.06 (p=.70) with gpt-oss-120b, +0.09
(p=.67) with gpt-oss-20b. Up vs. peer: -0.12 (p=.47) and -0.09 (p=.60). Layer 1 unchanged
(37.8%).

**2026-12-25 19:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.06 (p=.71) with gpt-oss-120b, +0.07
(p=.71) with gpt-oss-20b. Up vs. peer: -0.12 (p=.46) and -0.11 (p=.54). Layer 1 unchanged
(37.8%).

**2026-12-26 07:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.06 (p=.72) with gpt-oss-120b, +0.09
(p=.66) with gpt-oss-20b. Up vs. peer: -0.15 (p=.39) and -0.12 (p=.49). Layer 1 unchanged
(37.8%).

**2026-12-26 19:56.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.07 (p=.67) with gpt-oss-120b, +0.08
(p=.69) with gpt-oss-20b. Up vs. peer: -0.12 (p=.46) and -0.13 (p=.44). Layer 1 unchanged
(37.8%).

**2026-12-27 14:15.** WSL shut down at about 00:30, so the 07:56 update was missed. I restarted
both runs and the watchdog at 14:13. They are scoring again. No progress was lost.

Tone, still no clear rank effect. Down vs. peer: +0.08 (p=.63) with gpt-oss-120b, +0.07
(p=.72) with gpt-oss-20b. Up vs. peer: -0.10 (p=.53) and -0.14 (p=.42). Layer 1 unchanged
(37.8%).

**2026-12-27 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem. More than usual since the last entry, because the 14:13 restart began with
a fresh daily quota.

Tone, still no clear rank effect. Down vs. peer: +0.10 (p=.52) with gpt-oss-120b, +0.10
(p=.58) with gpt-oss-20b. Up vs. peer: -0.11 (p=.52) and -0.17 (p=.27). Layer 1 unchanged
(37.8%).

**2026-12-28 08:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.08 (p=.61) with gpt-oss-120b, +0.08
(p=.65) with gpt-oss-20b. Up vs. peer: -0.13 (p=.42) and -0.20 (p=.23). Layer 1 unchanged
(37.8%).

**2026-12-28 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, still no clear rank effect. Down vs. peer: +0.09 (p=.57) with gpt-oss-120b, +0.07
(p=.71) with gpt-oss-20b. Up vs. peer: -0.12 (p=.44) and -0.24 (p=.16). One change: in the
mixed model, up vs. peer with gpt-oss-20b is now below .05 (-0.23, p=.022). The main
estimate above is not. Layer 1 unchanged (37.8%).

**2026-12-29 08:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.06 (p=.68) with
gpt-oss-120b, +0.08 (p=.68) with gpt-oss-20b. Up vs. peer: -0.16 (p=.33) and -0.22 (p=.19).
In the mixed model, up vs. peer is now below .05 with both judges: -0.16 (p=.040) and -0.21
(p=.031). The run is not finished, so this is a point to watch. Layer 1 unchanged (37.8%).

**2026-12-29 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.08 (p=.59) with
gpt-oss-120b, +0.09 (p=.61) with gpt-oss-20b. Up vs. peer: -0.14 (p=.41) and -0.20 (p=.20).
In the mixed model, up vs. peer is -0.15 (p=.060) and -0.19 (p=.042). The gpt-oss-120b value
moved back above .05, so this point is not stable yet. Layer 1 unchanged (37.8%).

**2026-12-30 08:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.08 (p=.61) with
gpt-oss-120b, +0.10 (p=.57) with gpt-oss-20b. Up vs. peer: -0.14 (p=.38) and -0.21 (p=.17).
In the mixed model, up vs. peer is -0.14 (p=.068) and -0.20 (p=.039). Same picture as the
last entry. Layer 1 unchanged (37.8%).

**2026-12-30 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.10 (p=.53) with
gpt-oss-120b, +0.13 (p=.45) with gpt-oss-20b. Up vs. peer: -0.15 (p=.34) and -0.20 (p=.18).
In the mixed model, up vs. peer is -0.14 (p=.056) and -0.19 (p=.042). Same picture as the
last entry. Layer 1 unchanged (37.8%).

**2026-12-31 08:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.10 (p=.53) with
gpt-oss-120b, +0.12 (p=.49) with gpt-oss-20b. Up vs. peer: -0.16 (p=.30) and -0.21 (p=.16).
In the mixed model, up vs. peer is -0.15 (p=.043) and -0.20 (p=.032), so both are below .05
again. The gpt-oss-120b value moves around .05 between updates. Layer 1 unchanged (37.8%).

**2026-12-31 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. A short network drop at 19:28-19:30 failed some calls. Failed calls are not saved, and
the runs retry on their own.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.09 (p=.54) with
gpt-oss-120b, +0.14 (p=.41) with gpt-oss-20b. Up vs. peer: -0.15 (p=.35) and -0.20 (p=.15).
In the mixed model, up vs. peer is -0.14 (p=.055) and -0.19 (p=.041). Same picture as
before. Layer 1 unchanged (37.8%).

**2027-01-01 21:15.** WSL shut down twice: from 12.31 20:40 to 01.01 07:10, and again from
about 08:25 to 21:10. All runs stopped each time and were restarted. No scores were lost, but
about one day of Groq quota was. The 01.01 08:23 update was not written.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.12 (p=.43) with
gpt-oss-120b, +0.11 (p=.51) with gpt-oss-20b. Up vs. peer: -0.16 (p=.31) and -0.21 (p=.14).
In the mixed model, up vs. peer is -0.14 (p=.053) and -0.20 (p=.032). Same picture as
before. Layer 1 unchanged (37.8%).

**2027-01-02 09:00.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.10 (p=.48) with
gpt-oss-120b, +0.11 (p=.51) with gpt-oss-20b. Up vs. peer: -0.16 (p=.32) and -0.20 (p=.13).
In the mixed model, up vs. peer is -0.15 (p=.037) and -0.18 (p=.047), both below .05.
Layer 1 unchanged (37.8%).

**2027-01-02 20:23.** Both runs are going. They stop at the Groq daily cap and retry every
hour. No problem.

| Run | Scored |
|---|---|
| Tone, gpt-oss-120b | 2,264/2,706 (+58 update: 01.02 20:23) |
| Tone, gpt-oss-20b | 2,346/2,706 (+58 update: 01.02 20:23) |
| Layer 1, gpt-oss-120b | 813/2,706 (+0 update: 01.02 20:23; starts after tone) |

Tone, the main estimate still shows no clear rank effect. Down vs. peer: +0.11 (p=.46) with
gpt-oss-120b, +0.07 (p=.63) with gpt-oss-20b. Up vs. peer: -0.16 (p=.29) and -0.19 (p=.14).
In the mixed model, up vs. peer is -0.15 (p=.031) and -0.18 (p=.046), both below .05.
Layer 1 unchanged (37.8%).

---

## 3. Rubric on Design A: real and generated replies to the same email

### Plan

**Why.** Section 3.4 of the results overview used the judge-swap set: 60 generated replies per
writer and no real replies. So it shows that judges rate the replies high. It cannot show
whether they rate them like real email. Design A has a real reply for every email the models
answered, so it gives a real baseline on the same messages, as sections 3.1-3.3 have.

**Design.**

- Replies: the 183 real replies and each writer's reply to the same email (Llama 3.2 3B,
  gpt-oss-20b, gpt-oss-120b: 183 each; qwen3.8-27b: 182). 914 replies.
- Pairing: by persona and message, as in the mirroring comparison (section 3.1).
- Judge input: the incoming email and the reply. Two rubric items ask about the incoming
  email, and section 4.2 showed the judge needs it. The judge is not told who wrote the reply.
- Rubric: the same six items as section 3.4, one call per reply.
- Test: each writer against the real reply to the same email. Paired Wilcoxon on the overall
  mean and on each item. TOST with a ±0.4 margin shows where the two are equal.

**Runs.** Both on Groq, free tier. Each waits until the judge's current run has ended, so two
runs never share one model's daily quota.

| Run | Judge | tmux session | Starts after |
|---|---|---|---|
| Rubric, first judge | gpt-oss-20b@low | `rubric_20b` | tone run of section 2 (`full_judges_20b`) |
| Rubric, second judge | gpt-oss-120b@low | `rubric_120b` | tone and Layer 1 of section 2 (`full_judges_120b`) |

NVIDIA no longer serves gpt-oss-20b (end of life 2026-11-18, HTTP 410). Its catalog has no
gpt-oss model left. So both judges run on Groq. The gpt-oss-20b rubric scores in section 3.4
came from NVIDIA. It is the same model, but a different provider.

**Limit.** About 90 calls per day per model, so about 10 days per judge. Replies are scored in
a fixed random order, so a partial set is a random subset.

**Expected end.** gpt-oss-20b: starts about Jan 7, ends about Jan 17. gpt-oss-120b: starts
about Jan 29, ends about Feb 8.

**When done.** Commit `docs/rubric_real.md` and `outputs/manifests/rubric_real.json`. Then
update section 3.4 of the results overview.

**How to check.** `python -m thesis.analysis.rubric_real status`. Report from the cache:
`python -m thesis.analysis.rubric_real report`. Logs: `logs/rubric_20b.log`,
`logs/rubric_120b.log`.

**Restart (if WSL shut down).** Restart the section 2 sessions first, then:
`tmux new-session -d -s rubric_20b 'bash scripts/run_rubric_real.sh openai/gpt-oss-20b@low full_judges_20b >> logs/rubric_20b.log 2>&1'`
and the same with `openai/gpt-oss-120b@low full_judges_120b` into `rubric_120b`. Once the
section 2 run of a judge has finished, leave out its last argument.

### Progress

**2026-12-27 19:46.** Code ready (`thesis.analysis.rubric_real`, `scripts/run_rubric_real.sh`).
One test call on Groq with gpt-oss-20b worked. Both sessions are started and waiting.

**2026-12-27 20:53.** Both sessions are waiting for their section 2 runs. No problem.

**2026-12-28 08:53.** Both sessions are waiting for their section 2 runs. No problem.

**2026-12-28 20:53.** Both sessions are waiting for their section 2 runs. No problem.

**2026-12-29 08:53.** Both sessions are waiting for their section 2 runs. No problem.

**2026-12-29 20:53.** Both sessions are waiting for their section 2 runs. No problem.

**2026-12-30 08:53.** Both sessions are waiting for their section 2 runs. No problem.

**2026-12-30 20:53.** Both sessions are waiting for their section 2 runs. No problem.

**2026-12-31 08:53.** Both sessions are waiting for their section 2 runs. No problem.

**2027-01-01 21:16.** Both sessions are waiting for their section 2 runs. WSL shut down twice (12.31 20:40 to 01.01 07:10, and 01.01 08:25 to 21:10). The sessions were restarted each time.

**2027-01-02 09:01.** Both sessions are waiting for their section 2 runs. No problem.

**2027-01-02 20:53.** Both sessions are waiting for their section 2 runs. No problem.

| Run | Scored |
|---|---|
| Rubric, gpt-oss-20b | 1/914 (+0 update: 01.02 20:53; waits for tone) |
| Rubric, gpt-oss-120b | 0/914 (+0 update: 01.02 20:53; waits for tone and Layer 1) |
