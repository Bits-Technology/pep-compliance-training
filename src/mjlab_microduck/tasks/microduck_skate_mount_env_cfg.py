"""Microduck SkateMount task — step up onto the skateboard.

AN EXPERIMENT (2026-12-17), and the step that comes before any riding: so far a hand has put
the duck on the board (`reset_board_under_robot` in training, `board mount` on the twin).

The duck starts standing on the floor, facing the long side of the board, its toes a centimetre
from the deck. The board lies across its path, so the way it rolls is the duck's left-right:
stepping forward onto it pushes ACROSS the wheels, which the tyres resist — the board stays put
under a step the way a kerb does, and the duck ends up in the SkateStand stance, sideways on
the deck. The deck is 31 mm up, a quarter of the duck's standing height.

It is SkateStand with a different start, and SkateStand's rewards are already the goal: each
foot on the deck pays, standing height is measured from the deck, and the upright term is gated
on that height, so a duck still on the floor collects almost none of it. What is added is the
slope from the floor (feet_to_board, the distance from the feet to their place on the deck);
what is removed is the rule that touching the floor ends the episode, and the shoves to the
board. Once up, the rest of the episode is SkateStand on a board at rest.

The policy is still blind: it cannot see where the board is. It is placed within
PLACEMENT_NOISE of the same spot every time, which is what "walk up to it and stop" will have
to deliver on a real floor.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot import skateboard as board
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_skate_stand_env_cfg as skate
from dataclasses import replace

# The soles reach 35 mm ahead of the trunk root at HOME (robot/skateboard.py, SOLES_CENTRE's note).
TOES_AHEAD = 0.035
# Floor between the toes and the edge of the deck at the start.
TOE_GAP = 0.010
# Where the board's centre starts from the trunk root, in the duck's frame: straight ahead.
BOARD_AHEAD = (TOES_AHEAD + TOE_GAP + board.DECK_WIDTH / 2.0, 0.0)
PLACEMENT_NOISE_XY = 0.006
PLACEMENT_NOISE_YAW = math.radians(5.0)

EPISODE_LENGTH_S = 8.0


def make_microduck_skate_mount_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the Microduck SkateMount environment configuration."""
    assert math.isclose(board.STANCE_YAW_DEG, 90.0), "the mount is written for the sideways stance"
    cfg = skate.make_microduck_skate_stand_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── The start: on the floor, the board across the way ─────────────────────
    ground_state = cfg.events["set_ground_state"].params
    ground_state["standing_z_min"] -= board.DECK_TOP_Z
    ground_state["standing_z_max"] -= board.DECK_TOP_Z
    reset = cfg.events["reset_board"].params
    reset["centre_offset"] = BOARD_AHEAD
    reset["noise_xy"] = PLACEMENT_NOISE_XY
    reset["noise_yaw"] = PLACEMENT_NOISE_YAW
    reset["coast_speed_range"] = (0.0, 0.0)
    del cfg.events["push_board"]
    cfg.curriculum.pop("board_push_magnitude", None)

    # ── The floor is where it starts, not a failure ───────────────────────────
    del cfg.terminations["off_board"]
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "robot_floor_contact")

    # ── The slope from the floor to the deck ──────────────────────────────────
    centred = cfg.rewards["feet_centred"].params
    cfg.rewards["feet_to_board"] = RewardTermCfg(
        func=microduck_mdp.feet_to_board_l1,
        weight=10.0,   # self-negating: −0.85 a step from the start, 0 on the spot
        params={
            "target_xy": centred["target_xy"],
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
            "board_name": "board",
        },
    )
    # A step needs a foot in the air and the weight off the middle of the feet; SkateStand's
    # insistence on neither is loosened while the standing height says the rest.
    cfg.rewards["feet_grounded"].weight = 3.0     # the deck is the only ground the sensor knows
    cfg.rewards["com_over_feet"].weight = 1.0
    cfg.rewards["pose_stand_legs"].weight = 0.5

    return cfg


MicroduckSkateMountRlCfg = replace(
    skate.MicroduckSkateStandRlCfg,
    experiment_name="skate_mount",
    run_name="skate_mount",
    max_iterations=2500,
)
