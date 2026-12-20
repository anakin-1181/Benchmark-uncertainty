"""Offline parity check for deterministic RAP add-delivery episodes."""

import argparse
import json
from dataclasses import asdict

from src.adapters.rap import RAP, SANDWICH, RapAdapter, load_episode, online


def load_cache(model: str, episode_id: str) -> dict:
    root = RAP / "results/robo_async_online/planner"
    if model not in {p.name for p in root.iterdir() if p.is_dir()}:
        raise ValueError(f"Unknown planner cache: {model}")
    with (root / model / "explicit/full_results.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["id"] == episode_id and record["online_mode"] == "strict":
                return record
    raise LookupError(f"No strict replay for {episode_id} in {model}")


def replay(episode: dict, record: dict, *, arrivals: bool = True) -> dict:
    """Reconstruct the native plan and independently dispatch its cached suffixes."""
    stages = record["stage_records"]
    events = episode["events"]
    if record["id"] != episode["id"] or len(stages) != len(events) + 1:
        raise ValueError("Cache does not match episode")
    if not arrivals:
        events, stages = [], stages[:1]

    task = episode["initial_task"]
    env = RapAdapter(task)
    committed = []
    trace = []
    for index, stage in enumerate(stages):
        now = events[index - 1]["trigger_time"] if index else 0
        if stage["time"] != now or stage["stage"] != index:
            raise ValueError("Cache stage does not match release schedule")
        steps = online.parse_optic_plan(stage["response"])
        if not steps or len(steps) != stage["parsed_steps"]:
            raise ValueError("Unexpected cached plan length")
        suffix = online._shift_relative_steps(steps, now)
        suffix.sort(key=lambda s: (s.t_start, s.action, tuple(s.args)))
        plan = committed + suffix
        event = events[index] if index < len(events) else None
        horizon = event["trigger_time"] if event else max(s.t_end for s in plan)

        # RAP rebuilds from time zero. The adapter keeps its existing world.
        native = online._run_events_until(plan, task, horizon)
        if not native.success:
            raise ValueError(native.error)
        committed = native.started_steps
        for step in suffix:
            if step.t_start >= horizon:
                break
            env.advance_to(step.t_start)
            env.start(step.action, *step.args)
        env.advance_to(horizon)

        # RAP PlanStep equality omits arguments. Compare complete records.
        if (vars(native.state) != vars(env.state)
                or list(map(asdict, committed)) != list(map(asdict, env.started))
                or list(map(asdict, native.ongoing_steps)) != list(map(asdict, env.running))):
            raise AssertionError(f"Native/adapter divergence at {horizon}s")
        trace.append({
            "time": horizon, "before_release": event["id"] if event else None,
            "running": [str(s) for s in env.running],
            "completed": [str(s) for s in env.completed],
            "world": vars(env.state.copy()) | {"robots": sorted(env.state.robots)},
        })
        if event:
            task = online._apply_event(task, event)
            env.release(event)
            if task != env.task:
                raise AssertionError("Release mismatch")

    result = online.evaluate_episode_plan(committed, task)
    if not result.success or env.running or result.makespan != env.now:
        raise AssertionError(result.error or "Incomplete replay")
    if arrivals and (not record["success"] or result.makespan != record["makespan"]
                     or result.delivery_completion_times != record["delivery_completion_times"]
                     or online._render_plan_text(committed) != record["final_plan"].strip()):
        raise AssertionError("Native outcome differs from the cached planner result")
    return {
        "episode": episode["id"], "arrivals": arrivals, "makespan": result.makespan,
        "deliveries": result.delivery_completion_times,
        "actions": [asdict(s) for s in env.started], "trace": trace,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="RAP explicit planner cache directory name")
    parser.add_argument("--l0", action="store_true", help="Use only the initial plan, without arrivals")
    args = parser.parse_args()
    report = replay(load_episode(SANDWICH), load_cache(args.model, SANDWICH), arrivals=not args.l0)
    print(json.dumps({"model": args.model, **report}, indent=2, sort_keys=True))
