import unittest

from src.adapters.rap import SANDWICH, RapAdapter, load_episode
from src.envs.robo_async.engine import PreconditionError
from src.replay import load_cache, replay


class EpisodeTests(unittest.TestCase):
    def test_original_inputs(self):
        episode = load_episode(SANDWICH)
        self.assertEqual(episode["initial_task"]["action_durations"]["grill"], 10)
        self.assertEqual([e["trigger_time"] for e in episode["events"]], [2.29, 5.17])
        self.assertEqual(len(episode["initial_task"]["deliveries"]), 1)


class CachedReplayTests(unittest.TestCase):
    # Expected first added order completion and no-arrival makespan, in seconds.
    cases = {
        "openai_gpt-5-mini": (13, 12),
        "qwen3.6-35b-a3b": (6.29, 13),
    }

    def test_online_parity(self):
        for model, (first_added, _) in self.cases.items():
            with self.subTest(model=model):
                result = replay(load_episode(SANDWICH), load_cache(model, SANDWICH))
                self.assertEqual(result["makespan"], 21)
                self.assertEqual([s["time"] for s in result["trace"]], [2.29, 5.17, 21])
                self.assertEqual(result["deliveries"], {
                    "source_order": 12,
                    "event_1_order_1": first_added,
                    "rush_event_2_order_1": 21,
                })

    def test_l0_initial_plan(self):
        for model, (_, expected) in self.cases.items():
            with self.subTest(model=model):
                result = replay(load_episode(SANDWICH), load_cache(model, SANDWICH), arrivals=False)
                self.assertEqual(result["makespan"], expected)
                self.assertEqual(result["deliveries"], {"source_order": expected})
                self.assertEqual(len(result["trace"]), 1)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.episode = load_episode(SANDWICH)
        self.env = RapAdapter(self.episode["initial_task"])

    def test_release_during_grill(self):
        env = self.env
        env.start("grill", "chicken")
        self.assertEqual(env.state.item_state["chicken"], "grilling")
        with self.assertRaises(PreconditionError):
            env.start("stack", "chicken")
        with self.assertRaises(PreconditionError):
            env.start("cut", "online_cut_01_11")
        first, second = self.episode["events"]
        env.advance_to(2.29)
        env.release(first)
        env.start("cut", "online_cut_01_11")
        env.advance_to(5.17)
        env.release(second)
        self.assertEqual(len(env.running), 2)
        with self.assertRaises(PreconditionError):
            env.start("grill", "online_grill_01_21")
        env.advance_to(5.29)
        self.assertEqual(env.state.item_state["online_cut_01_11"], "cut")
        self.assertEqual(env.state.station_usage["cutting_board"], 0)
        self.assertEqual(env.state.station_usage["grill"], 1)
        env.advance_to(10)
        self.assertEqual(env.state.item_state["chicken"], "grilled")
        env.start("grill", "online_grill_01_21")
        env.start("stack", "chicken")
        self.assertEqual(env.state.stack, [])
        env.advance_to(11)
        env.advance_to(11)
        self.assertEqual(env.state.stack, ["chicken"])
        with self.assertRaises(ValueError):
            env.advance_to(9)

    def test_two_slots(self):
        task = {
            "items": {k: {"state": "raw"} for k in ("a", "b", "c")},
            "robots": ["r1", "r2"],
            "action_durations": {"grill": 20, "toast": 5, "fry": 8},
        }
        def execute(second_start, third_start):
            env = RapAdapter(task)
            env.start("grill", "r1", "a")
            env.advance_to(second_start)
            env.start("toast", "r2", "b")
            with self.assertRaises(PreconditionError):
                env.start("fry", "r2", "c")
            env.advance_to(third_start)
            env.start("fry", "r2", "c")
            env.advance_to(max(s.t_end for s in env.running))
            self.assertFalse(any(env.state.robot_busy.values()))
            self.assertFalse(any(env.state.station_usage.values()))
            self.assertEqual(len(env.completed), 3)
            return env.now

        self.assertEqual(execute(0, 5), 20)
        self.assertEqual(execute(0, 20), 28)
        self.assertEqual(execute(20, 25), 33)


    def test_sequential_initial_order(self):
        env = self.env
        for action, item in [("grill", "chicken"), ("stack", "bun_bot"),
                             ("stack", "chicken"), ("stack", "bun_top")]:
            step = env.start(action, item)
            env.advance_to(step.t_end)
        self.assertEqual(env.now, 13)
        self.assertEqual(env.state.stack, ["bun_bot", "chicken", "bun_top"])
        self.assertEqual(env.state.item_state["chicken"], "grilled")
