# Benchmarking LLM Scheduling Under Uncertainty

This UCL master's project asks how well LLM agents schedule concurrent tasks when durations are uncertain.

The current deterministic baseline replays cached [RAP](https://github.com/jiayizx/async-planning) plans from GPT-5-mini and Qwen. Both complete the grilled chicken sandwich episode in 21 simulated seconds.

## Run a replay

With Python 3.12+ and [uv](https://docs.astral.sh/uv/) installed, run these commands from the repository root. No API key is needed.

```sh
git submodule update --init benchmarks/rap
uv run --locked python -m src.replay openai_gpt-5-mini
```
