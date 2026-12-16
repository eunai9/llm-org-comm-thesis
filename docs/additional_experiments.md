# Additional experiments

A record of experiments added after the main runs. Each one has a plan, then a progress log.
Progress is updated every 12 hours while a run is going.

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
tmux new-session -d -s ollama_capped 'OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 ~/.local/bin/ollama serve > /tmp/ollama.log 2>&1'
```

**How to run.** `bash scripts/run_local_writers.sh pilot|full MODEL ...`, inside tmux. Logs go
to `logs/local_pilot.log` and `logs/local_writers.log`. Replies are cached, so a stopped run
restarts where it stopped.

### Progress

**2026-12-16 19:50.** Setup done. `think: false` added for Qwen 3 models, with tests. qwen3:8b
and qwen3.5:4b pulled. Pilot started for all four models.
