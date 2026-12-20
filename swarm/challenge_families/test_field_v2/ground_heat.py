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

"""Heat structure the thermal camera sees in the ground itself, finer than the ground photograph holds.

The area's ground photographs are a few centimetres a texel at best and the site reads them nearly a metre wide for
their warmth (site.calm_ground), so neither a tile's edge nor a photograph's shadow shows as heat. Close up a real
field is full of structure the photograph never held: mown or raked rows, tufts, bare patches, stones. This module
asks the engine to draw that structure where a ray meets the ground (thermalGround on changeVisualShape), by kind of
ground, from a few physical numbers: how many degrees it spans in a full sun, how much of that is left with no direct
sun (in shade, under cloud and at night),
how its strength falls from the coarsest size (a quarter of a metre) to the finest, and, for grass, the share in rows and their
spacing. The engine anchors it to the world, fades what a pixel cannot resolve and keeps only the shade share where no
direct sun reaches.

STRUCTURE is the switch. It is off in the released task, so the released thermal frames are unchanged; a task
version that turns it on draws the structure on every engine that can (one with THERMAL_FIELD_GROUND).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import pybullet as p

from ..solar_patrol import park as sentinel_park

STRUCTURE = False                      # off in the released task: a new task version turns it on
GROUND_STREAM = 0x6E4D                 # the structure's own stream, so its draws never move another part's


@dataclass(frozen=True)
class Kind:
    """One kind of ground's heat structure: degrees of its root mean square in a full sun, the share left with no direct
    sun, the amplitude kept from one octave to the next half as wide, the finest size drawn in metres, the share of
    the variance in rows and the rows' spacing in metres."""

    amplitude_c: float
    shade_share: float
    persistence: float
    finest_m: float
    rows: float
    row_spacing_m: float


# A mown winter meadow. Without direct sun the sward, the leaf litter on it and the soil between its tufts still read
# apart, as they cool to the open sky and dry at different rates. Its figures were set against recorded thermal
# footage of a shaded winter meadow seen through the released camera chain, which stretches each frame's own range:
# such pictures fix the structure's spread across sizes far better than its degrees, so the degrees are uncertain, and
# the finest detail the footage shows was not reached. A full sun is taken to double the shade figure, as sunlit tops
# and shaded gaps heat unevenly; no measurement here supports that part. The tufts are as strong as the larger
# patches, and some of the variance lies in rows 0.45 m apart, the commonest stripe in a survey photograph of a real
# field.
GRASS = Kind(amplitude_c=0.5, shade_share=0.5, persistence=1.0, finest_m=0.03, rows=0.15, row_spacing_m=0.45)
# Bare soil and gravel: stones and fines differ more than a sward does, by day and as the stones keep their heat into
# the night, so twice the meadow's figure; all patches and clasts down to 2 cm, with no rows. No recording of bare
# ground is on disk, so this kind is shown, not matched.
BARE = Kind(amplitude_c=1.0, shade_share=0.5, persistence=1.0, finest_m=0.02, rows=0.0, row_spacing_m=1.0)


def available() -> bool:
    """Whether the switch is on and the engine can draw the structure for the thermal camera."""
    return STRUCTURE and sentinel_park.THERMAL and hasattr(p, "THERMAL_FIELD_GROUND")


def numbers(kind: Kind, seed: int) -> List[float]:
    """The engine's eight numbers for one kind of ground on one seed: the rows' direction and the pattern's seed come
    from the seed's own stream."""
    rng = np.random.default_rng([GROUND_STREAM, int(seed)])
    direction = float(rng.uniform(0.0, 180.0))
    pattern = int(rng.integers(0, 2 ** 24))       # the engine holds a seed exactly up to 2^24 - 1
    return [kind.amplitude_c, kind.shade_share, kind.persistence, kind.finest_m, kind.rows, kind.row_spacing_m,
            round(direction, 3), float(pattern)]


def lay(client: int, bodies: Iterable[int], kind: Kind, seed: int) -> List[float]:
    """Give every body the structure of one kind of ground for the seed, in id order, and return the numbers sent; none
    when the switch is off or the engine cannot draw it."""
    if not available():
        return []
    sent = numbers(kind, seed)
    for uid in sorted(int(body) for body in bodies):
        p.changeVisualShape(uid, -1, thermalGround=sent, physicsClientId=client)
    return sent
