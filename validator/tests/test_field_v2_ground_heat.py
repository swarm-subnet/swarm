# The MIT License (MIT)
# Copyright © 2026 Swarm

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""Test Field v2's ground heat structure: off in the released task, drawn only on an engine that can, the same numbers
for the same seed from the structure's own stream, and every kind inside the ranges the engine accepts."""
from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import pytest

from swarm.challenge_families.test_field_v2 import ground_heat, site

# The ranges pybullet's changeVisualShape accepts for thermalGround, in its order.
ENGINE_LOW = (0.0, 0.0, 0.0, 0.005, 0.0, 0.05, -1.0e6, 0.0)
ENGINE_HIGH = (50.0, 1.0, 2.0, 1.0, 1.0, 50.0, 1.0e6, 4294967295.0)


@pytest.fixture
def calls(monkeypatch):
    """Record every changeVisualShape call instead of reaching an engine."""
    seen = []
    monkeypatch.setattr(ground_heat.p, "changeVisualShape", lambda uid, link, **kw: seen.append((uid, kw)))
    monkeypatch.setattr(site.p, "changeVisualShape", lambda uid, link, **kw: seen.append((uid, kw)))
    return seen


@pytest.fixture
def engine(monkeypatch):
    """An engine with the thermal camera and the ground structure keyword."""
    monkeypatch.setattr(ground_heat.sentinel_park, "THERMAL", True)
    monkeypatch.setattr(ground_heat.p, "THERMAL_FIELD_GROUND", 16, raising=False)


def test_the_released_task_draws_no_structure(calls, engine):
    """The switch is off in the released task: nothing is sent, even on an engine that could draw it."""
    assert ground_heat.STRUCTURE is False
    assert not ground_heat.available()
    assert ground_heat.lay(7, [3, 5], ground_heat.GRASS, 11) == [] and calls == []


def test_the_structure_needs_the_switch_the_thermal_camera_and_the_keyword(calls, engine, monkeypatch):
    """With the switch on, the structure is drawn only where the thermal camera exists and the engine takes it."""
    monkeypatch.setattr(ground_heat, "STRUCTURE", True)
    assert ground_heat.available()
    monkeypatch.delattr(ground_heat.p, "THERMAL_FIELD_GROUND")
    assert not ground_heat.available()
    monkeypatch.setattr(ground_heat.p, "THERMAL_FIELD_GROUND", 16, raising=False)
    monkeypatch.setattr(ground_heat.sentinel_park, "THERMAL", False)
    assert not ground_heat.available() and ground_heat.lay(7, [3], ground_heat.GRASS, 11) == [] and calls == []


def test_the_numbers_come_from_the_seed_alone(engine):
    """The same seed gives the same numbers; another seed turns the rows and changes the pattern, the kind unchanged."""
    first, again = ground_heat.numbers(ground_heat.GRASS, 11), ground_heat.numbers(ground_heat.GRASS, 11)
    other = ground_heat.numbers(ground_heat.GRASS, 12)
    assert first == again and first != other
    assert first[:6] == other[:6] == [ground_heat.GRASS.amplitude_c, ground_heat.GRASS.shade_share,
                                      ground_heat.GRASS.persistence, ground_heat.GRASS.finest_m,
                                      ground_heat.GRASS.rows, ground_heat.GRASS.row_spacing_m]
    assert all(0.0 <= ground_heat.numbers(ground_heat.GRASS, s)[6] < 180.0 for s in range(50))
    assert all(float(ground_heat.numbers(ground_heat.BARE, s)[7]).is_integer() for s in range(50))


@pytest.mark.parametrize("kind", [ground_heat.GRASS, ground_heat.BARE], ids=["grass", "bare"])
def test_every_kind_lies_inside_the_engine_ranges(kind):
    """Every kind's numbers, on any seed, lie inside the ranges the engine accepts, and each has a structure to draw."""
    assert len(fields(kind)) == 6 and kind.amplitude_c > 0.0
    for seed in (0, 1, 2 ** 31, 2 ** 40 + 3):
        sent = ground_heat.numbers(kind, seed)
        assert len(sent) == 8
        assert all(low <= value <= high for value, low, high in zip(sent, ENGINE_LOW, ENGINE_HIGH))


def test_the_structure_goes_to_every_body_in_id_order(calls, engine, monkeypatch):
    """Switched on, every body gets the same numbers, in id order, and the numbers are returned."""
    monkeypatch.setattr(ground_heat, "STRUCTURE", True)
    sent = ground_heat.lay(7, [5, 3], ground_heat.BARE, 11)
    assert sent == ground_heat.numbers(ground_heat.BARE, 11)
    assert calls == [(3, {"thermalGround": sent, "physicsClientId": 7}), (5, {"thermalGround": sent, "physicsClientId": 7})]


def test_calm_ground_adds_the_meadow_structure_after_the_wide_read(calls, engine, monkeypatch):
    """With the switch on, the ground tiles take the meadow structure after their wide read and the park keeps the
    numbers sent; trees and stones take none."""
    monkeypatch.setattr(ground_heat, "STRUCTURE", True)
    monkeypatch.setattr(site.p, "THERMAL_FIELD_PASSIVE", 8, raising=False)
    world = SimpleNamespace(terrain=frozenset({5, 3}), forests={"trees": 9, "rocks": 10})
    env, ep = SimpleNamespace(CLIENT=7), SimpleNamespace(park={}, seed=11)
    site.calm_ground(env, ep, world, 0.2)
    sent = ground_heat.numbers(ground_heat.GRASS, 11)
    assert [(uid, sorted(kw)) for uid, kw in calls] == [
        (3, ["physicsClientId", "thermalPassive"]), (5, ["physicsClientId", "thermalPassive"]),
        (3, ["physicsClientId", "thermalGround"]), (5, ["physicsClientId", "thermalGround"]),
        (9, ["physicsClientId", "thermalPassive"]), (10, ["physicsClientId", "thermalPassive"])]
    assert ep.park["ground_structure"] == sent and calls[2][1]["thermalGround"] == sent


def test_calm_ground_leaves_the_released_ground_alone(calls, engine, monkeypatch):
    """With the switch off, calm ground sends exactly what the released task sends and keeps no structure."""
    monkeypatch.setattr(site.p, "THERMAL_FIELD_PASSIVE", 8, raising=False)
    world = SimpleNamespace(terrain=frozenset({3}), forests={})
    ep = SimpleNamespace(park={}, seed=11)
    site.calm_ground(SimpleNamespace(CLIENT=7), ep, world, 0.2)
    assert calls == [(3, {"thermalPassive": [10.0, 0.2, 16.0, 22.0], "physicsClientId": 7})]
    assert "ground_structure" not in ep.park
