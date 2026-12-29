"""
The first world the bot can act in (M2, 2026-11-02).

What is protected here:

    an action changes the pose, and movement cannot pass through a thing
    reaching only touches what is actually within reach
    the eye gets a frame and nothing else (IO-5: no stored picture)
    the same world and the same actions give the same state

Run:
    python -m pytest test_world.py -v
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.world import Thing, World      # noqa: E402


def test_the_world_starts_with_a_pose_and_three_things():
    world = World()
    assert world.state()["agent"]["x"] > 0
    assert len(world.things) == 3
    assert world.time == 0.0


def test_turning_changes_only_the_heading():
    world = World()
    before = world.state()["agent"]
    world.turn(1)
    after = world.state()["agent"]
    assert after["heading"] != before["heading"]
    assert after["x"] == before["x"]
    assert after["y"] == before["y"]


def test_moving_follows_the_heading():
    world = World()
    x0, y0 = world.agent["x"], world.agent["y"]
    world.turn(0)
    result = world.move(10.0)

    assert result["blocked"] is None
    assert world.agent["x"] > x0
    assert math.isclose(world.agent["y"], y0, abs_tol=0.5)


def test_movement_stops_at_the_wall():
    world = World()
    world.agent["x"] = world.width - 2.0
    world.agent["heading"] = 0.0
    world.move(50.0)
    assert world.agent["x"] <= world.width - 1.0


def test_movement_cannot_pass_through_a_thing():
    world = World()
    world.things = [Thing(7, 110.0, 120.0, 12.0)]
    world.agent.update({"x": 80.0, "y": 120.0, "heading": 0.0})

    result = world.move(40.0)

    assert result["blocked"] == 7
    assert world.agent["x"] == 80.0


def test_reaching_only_touches_what_is_in_reach():
    world = World()
    world.things = [Thing(3, 100.0, 120.0, 10.0)]
    world.agent.update({"x": 80.0, "y": 120.0, "heading": 0.0})

    assert world.reach()["touched"] == 3

    world.agent["x"] = 10.0
    assert world.reach()["touched"] is None


def test_only_things_in_front_are_visible_nearest_first():
    world = World()
    world.things = [Thing(0, 200.0, 120.0, 8.0),
                    Thing(1, 120.0, 120.0, 8.0),
                    Thing(2, 20.0, 120.0, 8.0)]   # behind the agent
    world.agent.update({"x": 80.0, "y": 120.0, "heading": 0.0})

    seen = world.visible()

    assert [item["id"] for item in seen] == [1, 0]
    assert seen[0]["distance"] < seen[1]["distance"]


def test_the_render_is_a_frame_and_nothing_else():
    world = World()
    frame = world.render()

    assert frame.shape == (world.height, world.width, 3)
    assert frame.dtype == np.uint8
    # Background plus at least one coloured disc.
    assert len(np.unique(frame.reshape(-1, 3), axis=0)) >= 3


def test_the_view_is_first_person_and_turns_with_the_agent():
    """An eye does not see the map; it sees what is in front of it."""
    world = World()
    world.things = [Thing(0, 140.0, 120.0, 12.0, (90, 200, 255))]
    world.agent.update({"x": 80.0, "y": 120.0, "heading": 0.0})

    ahead = world.render()
    world.turn(4)                       # about 80 degrees away
    aside = world.render()

    centre = ahead[world.height // 2, world.width // 2].astype(int)
    thing = np.array((90, 200, 255))
    wall = np.array(World.WALL)
    assert np.abs(centre - thing).sum() < np.abs(centre - wall).sum()
    assert not np.array_equal(ahead, aside)


def paint(frame, x, y, colour=(90, 200, 255)):
    """A coloured patch, so the policy sees a thing rather than a wall edge."""
    frame[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = colour
    return frame


def test_the_policy_turns_toward_the_attended_column():
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    right_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    right_frame[:] = World.BACKGROUND
    paint(right_frame, 250, 120)
    left_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    left_frame[:] = World.BACKGROUND
    paint(left_frame, 70, 120)

    right = chooser.choose(right_frame, {"center": (250, 120),
                                         "strength": 0.4})
    right_side = chooser.side
    left = chooser.choose(left_frame, {"center": (70, 120), "strength": 0.4})
    left_side = chooser.side

    assert (right, right_side) == ("turn", 1)
    assert (left, left_side) == ("turn", -1)


def test_a_small_miss_is_a_saccade_not_a_turn():
    """The fovea can move within the view before the head turns."""
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.BACKGROUND
    paint(frame, 200, 120)

    action = chooser.choose(frame, {"center": (200, 120), "strength": 0.4})

    assert action == "saccade"
    assert chooser.saccade == (40.0, 0.0)


def test_a_turn_is_followed_by_movement():
    """One turn, then move; turning in place was the old oscillation."""
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.BACKGROUND
    paint(frame, 250, 120)
    attention = {"center": (250, 120), "strength": 0.4}

    assert chooser.choose(frame, attention) == "turn"
    chooser.used("turn")

    assert chooser.choose(frame, attention) == "move"


def test_a_saccade_does_not_go_straight_back():
    """Inhibition of return: the eye does not bounce between two places."""
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.BACKGROUND
    paint(frame, 200, 120)
    attention = {"center": (200, 120), "strength": 0.4}

    assert chooser.choose(frame, attention) == "saccade"
    chooser.used("saccade")

    assert chooser.choose(frame, attention) != "saccade"


def test_a_saccade_moves_the_fovea_and_the_view():
    from core.world import WorldEye
    eye = WorldEye()
    before = eye.see().copy()

    eye.saccade(40, 0)
    eye.frame = eye.world.render(fovea_center=eye._gaze_point())

    assert eye.gaze[0] == 40.0
    assert not np.array_equal(before, eye.see())


def test_the_policy_looks_around_when_the_view_is_empty():
    """Nothing coloured in view: turn to find something, do not walk blind."""
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.BACKGROUND

    assert chooser.choose(frame, {"center": (160, 120),
                                  "strength": 0.4}) == "turn"


def test_the_policy_reaches_when_the_middle_is_filled():
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.BACKGROUND
    frame[:, 128:192] = (90, 200, 255)

    assert chooser.choose(frame, {"center": (160, 120),
                                  "strength": 0.4}) == "reach"


def test_reaching_is_satied_after_use():
    """Rankin 2009: the same affordance met again stops winning."""
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.BACKGROUND
    frame[:, 128:192] = (90, 200, 255)
    attention = {"center": (160, 120), "strength": 0.4}
    assert chooser.choose(frame, attention) == "reach"

    chooser.used("reach")

    assert chooser.choose(frame, attention) != "reach"


def test_the_policy_does_not_steer_at_a_flat_wall():
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.WALL

    action = chooser.choose(frame, {"center": (0, 0), "strength": 0.0})
    assert action in ("move", "turn")


def test_the_centre_of_gaze_is_sharp_and_the_edge_is_not():
    """Acuity falls away from the fovea (Strasburger et al. 2011)."""
    world = World()
    sharp = world.render(fovea=False)
    seen = world.render(fovea=True)
    height, width = seen.shape[:2]

    centre = (slice(height // 2 - 4, height // 2 + 5),
              slice(width // 2 - 4, width // 2 + 5))
    assert np.array_equal(sharp[centre], seen[centre])
    assert not np.array_equal(sharp, seen)


def test_fixational_microsaccades_are_tiny_and_reset_after_saccade():
    from core.policy import FixationalEyeMovements
    base = (100.0, 100.0)
    eye = FixationalEyeMovements(amplitude=1.0, period=5, drift=0.2)
    assert eye.center(*base) == base

    positions = []
    for _ in range(4):
        eye.advance()
        positions.append(eye.center(*base))
    # Ocular drift moves the eye a little every step, never past 1 px.
    assert len(set(positions)) > 1
    for position in positions:
        assert abs(position[0] - base[0]) <= 1.0
        assert abs(position[1] - base[1]) <= 1.0

    eye.advance()               # the microsaccade step
    moved = eye.center(*base)
    assert moved != base
    assert abs(moved[0] - base[0]) <= 1.0
    assert abs(moved[1] - base[1]) <= 1.0

    # Same seed, same action sequence -> same frames.
    twin = FixationalEyeMovements(amplitude=1.0, period=5, drift=0.2)
    for _ in range(5):
        twin.advance()
    assert twin.center(*base) == moved

    eye.reset()
    assert eye.center(*base) == base
    # After reset the sequence replays deterministically too.
    for _ in range(4):
        eye.advance()
    assert eye.center(*base) == positions[-1]


def test_a_move_leaves_tiny_fixational_offsets_and_a_saccade_resets_them():
    from core.habitat import HabitatEye
    eye = HabitatEye()
    base = eye._gaze_point()
    eye.chooser.choose = lambda *args, **kwargs: "move"
    eye.chooser.used = lambda action: None
    for _ in range(5):
        eye.act({})
    assert eye._gaze_point() != base

    eye.chooser.choose = lambda *args, **kwargs: "saccade"
    eye.chooser.saccade = (0.0, 0.0)
    eye.act({})
    assert eye._gaze_point() == base


def test_the_world_eye_sees_and_acts():
    """The object main.py uses where a camera sits must close the loop."""
    from core.world import WorldEye
    eye = WorldEye()
    frame = eye.see()

    action = eye.act({"attention": {"center": (160, 120), "strength": 0.4}})

    assert action in ("turn", "move", "reach")
    assert eye.steps == 1
    assert eye.forward.errors[action]
    assert eye.see().shape == frame.shape


def test_strict_reach_success_counts_attempts_and_hits():
    from core.world import WorldEye
    eye = WorldEye()
    eye.chooser.choose = lambda *args, **kwargs: "reach"
    eye.chooser.used = lambda action: None
    eye.world.reach = lambda: {"action": "reach", "touched": None,
                              "distance": None}
    eye.act({})
    assert eye.reach_attempts == 1
    assert eye.reach_successes == 0

    eye.world.reach = lambda: {"action": "reach", "touched": 2,
                              "distance": 1.0}
    eye.act({})
    assert eye.reach_attempts == 2
    assert eye.reach_successes == 1


def test_an_action_outcome_reaches_the_body():
    from core.body import Body
    from core.world import WorldEye
    eye = WorldEye()
    eye.body = Body(now=0.0)

    eye.act({"attention": {"center": (160, 120), "strength": 0.4}})

    assert len(eye.body._action_errors) == 1


def test_world_runs_are_listed(tmp_path):
    from core.world import list_runs
    (tmp_path / "run-a").mkdir()
    (tmp_path / "not-a-run").mkdir()

    runs = list_runs(str(tmp_path))

    assert [run["name"] for run in runs] == ["run-a"]
    assert runs[0]["age_s"] >= 0.0


def test_resuming_names_only_an_existing_run(tmp_path):
    from core.world import resolve_run
    (tmp_path / "run-a").mkdir()

    assert resolve_run(str(tmp_path), "run-a") == str(tmp_path / "run-a")
    assert resolve_run(str(tmp_path), "run-missing") is None
    assert resolve_run(str(tmp_path), "../run-a") is None
    assert resolve_run(str(tmp_path), "not-a-run") is None


def test_a_grey_edge_is_not_a_thing():
    """Strong salience on a grey wall edge must not offer a reach."""
    from core.policy import ActionChooser
    chooser = ActionChooser(width=320)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = World.WALL

    action = chooser.choose(frame, {"center": (160, 120), "strength": 0.5})

    assert action in ("move", "turn")


def test_the_same_world_and_actions_give_the_same_state():
    a, b = World(), World()
    for world in (a, b):
        world.turn(1)
        world.move(7.0)
        world.reach()
    assert a.state() == b.state()


def test_move_and_turn_strict_success_are_counted():
    from core.world import WorldEye
    eye = WorldEye()
    eye.chooser.choose = lambda *args, **kwargs: "move"
    eye.chooser.used = lambda action: None
    eye.world.move = lambda: {"action": "move", "x": 0.0, "y": 0.0,
                              "blocked": None}
    eye.act({})
    assert eye.move_attempts == 1
    assert eye.move_successes == 1

    eye.world.move = lambda: {"action": "move", "x": 0.0, "y": 0.0,
                              "blocked": "wall"}
    eye.act({})
    assert eye.move_attempts == 2
    assert eye.move_successes == 1

    eye.chooser.choose = lambda *args, **kwargs: "turn"
    eye.act({})
    assert eye.turn_attempts == 1
    assert eye.turn_successes == 1


def test_prune_runs_keeps_newest_and_ignores_other_dirs(tmp_path):
    from core.world import prune_runs

    root = tmp_path / "world_run"
    root.mkdir()
    keep_dir = root / "not-a-run"
    keep_dir.mkdir()
    names = ["run-20261220-00000%d" % i for i in range(5)]
    for name in names:
        (root / name).mkdir()
    removed = prune_runs(str(root), keep=2)
    assert removed == names[:3]
    assert sorted(p.name for p in root.iterdir()) == [
        "not-a-run", names[3], names[4]]
    assert keep_dir.exists()


def test_prune_runs_dry_run_lists_without_deleting(tmp_path):
    from core.world import prune_runs

    root = tmp_path / "world_run"
    root.mkdir()
    names = ["run-20261220-00000%d" % i for i in range(4)]
    for name in names:
        (root / name).mkdir()
    removed = prune_runs(str(root), keep=1, dry_run=True)
    assert removed == names[:3]
    assert len(list(root.iterdir())) == 4
