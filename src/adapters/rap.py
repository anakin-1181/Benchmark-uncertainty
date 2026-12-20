"""RAP Online Robo Challenge inputs and deterministic execution."""

from copy import deepcopy
from math import isfinite
import json
import sys
from pathlib import Path

RAP = Path(__file__).resolve().parents[2] / "benchmarks" / "rap"
SANDWICH = "online_easy_01_grilled_chicken_sandwich"

# RAP's own modules use absolute imports from the src namespace.
if not (RAP / "src/envs/robo_async/engine.py").is_file():
    raise ImportError("Run git submodule update --init benchmarks/rap")
sys.path.insert(0, str(RAP))

from src.envs.robo_async.engine import PlanStep, WorldState, apply_end, apply_start, check_start
from src.experiments.robo_async import run_online_planner as online


def load_episode(episode_id: str) -> dict:
    """Load a fresh online episode, including its original release schedule."""
    if Path(episode_id).name != episode_id:
        raise ValueError("Expected an episode ID")
    path = RAP / "data/robo_async_online/episodes" / f"{episode_id}.json"
    episode = json.loads(path.read_text(encoding="utf-8"))
    if episode["id"] != episode_id:
        raise ValueError(f"Episode ID mismatch in {path}")
    return episode


class RapAdapter:
    """Incremental nominal-time execution. Advance before dispatching at a tie."""

    def __init__(self, task: dict):
        self.task = deepcopy(task)
        self.state: WorldState = online._initial_world(self.task)
        self.now = 0.0
        self.running: list[PlanStep] = []
        self.completed: list[PlanStep] = []
        self.started: list[PlanStep] = []

    def start(self, action: str, *args: str) -> PlanStep:
        items = self.task["items"]
        check_start(
            action, list(args), self.state,
            {k for k, v in items.items() if v.get("fry_requires_cut")},
            {k for k, v in items.items() if v.get("grill_requires_marinated")},
        )
        duration = self.task["action_durations"][action]
        step = PlanStep(self.now, duration, action, list(args))
        if not isfinite(duration) or step.t_end <= self.now:
            raise ValueError("Expected a positive nominal duration at RAP precision")
        apply_start(action, step.args, self.state)
        self.running.append(step)
        self.started.append(step)
        return step

    def advance_to(self, time: float) -> None:
        if not isfinite(time) or time < self.now:
            raise ValueError("Expected a finite, nondecreasing time")
        # Stable ties preserve dispatch order, including simultaneous stack ends.
        for step in sorted(self.running, key=lambda s: s.t_end):
            if step.t_end > time:
                break
            apply_end(step.action, step.args, self.state)
            self.completed.append(step)
        self.running = [s for s in self.running if s.t_end > time]
        self.now = time

    def release(self, event: dict) -> None:
        """Apply the online add-delivery event without resetting ongoing work."""
        if event["type"] != "add_delivery" or event["trigger_time"] != self.now:
            raise ValueError("Expected an add_delivery event at the current time")
        added = event["delta"].get("add_items", {})
        if added.keys() & self.state.item_state.keys():
            raise ValueError("Cannot reintroduce an existing item")
        self.task = online._apply_event(self.task, event)
        self.state.item_state.update({k: v["state"] for k, v in added.items()})
        self.state.required_states = online._aggregate_goal(self.task["deliveries"])["required_states"]
