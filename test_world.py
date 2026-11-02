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


def test_the_same_world_and_actions_give_the_same_state():
    a, b = World(), World()
    for world in (a, b):
        world.turn(1)
        world.move(7.0)
        world.reach()
    assert a.state() == b.state()
