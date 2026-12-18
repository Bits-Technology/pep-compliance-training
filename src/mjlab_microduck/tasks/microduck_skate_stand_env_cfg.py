"""Microduck SkateStand task — stay standing on a skateboard that moves.

Step one of teaching Pep to skate. The duck starts standing on a free-rolling board
(robot/skateboard.py — a placeholder until the real one is printed), already coasting at some
speed, and the board is shoved under it now and then. All it has to do is stay up, on the deck,
with its weight over its feet. Riding, pushing off and steering are later tasks.

How it stands: SIDEWAYS, as a skater does. The board rolls along the duck's left-right axis
(STANCE_YAW_DEG in robot/skateboard.py, 90). So a board that shoots out from under it takes its feet to the left
or the right, and the duck catches itself with its hips, not its ankles.

This is the PoliteBow task with the bow flag held at zero, moved onto the deck. With the flag
at zero the bow's rewards ask for exactly a quiet stand: trunk upright and level, at standing
height, whole-body centre of mass over the feet, soles flat, both feet down. Building on it
keeps the 65-D observation layout and the randomisation that policy already transfers with —
and leaves the door open to a bow on the board (BOW_ON_BOARD_PROB), which nobody has tried.

What changes for the board:
  - A second entity, "board", is slid under the feet after every reset and set rolling with
    the duck on it. The robot stays the first entity.
  - "Ground" for the feet is the deck: the feet sensor watches foot-on-deck contact, and every
    absolute height (standing height, the bow gate, the spawn height) is raised by the deck's.
  - Touching the floor with anything is the end of the episode: Pep fell off.
  - feet_centred keeps the feet near the middle of the deck, so a slow shuffle towards an
    edge is corrected before it becomes a fall.
  - The board is shoved in its own frame (mostly along the roll axis), on a curriculum, on top
    of the bow's shoves to the trunk. Deck grip, board mass and wheel-bearing drag are
    randomised; the deck's SIZE is not (one size per training run — change robot/skateboard.py).
  - The policy is BLIND to the board, as the kick is to the ball: the robot has no way to
    sense it. The critic sees where the board is, how it moves, and its wheel speeds.
  - Sole-on-deck is mesh-on-box, which the simulator resolves to several contact points only
    while multi-point contacts (`multiccd`) are on. They are by default; a foot on a single
    point cannot press with its toes or heels, so do not disable them for this task.
"""

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.robot import skateboard as board
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_polite_bow_env_cfg as bow

# ── The stance: the board's own facts (robot/skateboard.py), under this task's names ──
SKATE_STANCE_YAW_DEG = board.STANCE_YAW_DEG
SKATE_STANCE_YAW = board.STANCE_YAW
SOLES_CENTRE = board.SOLES_CENTRE
FOOT_SITES_CENTRE = board.FOOT_SITES_CENTRE

# ── Where the duck is put on the deck, and how the ride starts ────────────────
PLACEMENT_NOISE_XY = 0.008              # metres, each axis
PLACEMENT_NOISE_YAW = math.radians(8.0)
# m/s along the roll axis, shared by duck and board. ±0.3 until skate-v1; with that run's wheel
# drag the board was all but still a second into every episode, and it showed.
COAST_SPEED_RANGE = (-0.6, 0.6)

# ── Shoves to the board (board frame: x along the roll axis, y across) ────────
BOARD_PUSH_INTERVAL_S = (2.0, 4.0)
BOARD_PUSH_RANGE = {"x": (-0.4, 0.4), "y": (-0.1, 0.1)}

# ── Randomisation of the board ────────────────────────────────────────────────
DECK_FRICTION_RANGE = (0.5, 1.2)        # bare print to grip tape
BOARD_MASS_RANGE = (0.7, 1.5)           # × the placeholder's 80 g
# N·m per wheel. At 1e-4 a coasting board loses about 0.04 m/s every second, so a ride lasts
# the episode. skate-v1 had up to 4e-4, which stops a 0.3 m/s coast in 0.3 m.
WHEEL_FRICTIONLOSS_RANGE = (0.0, 0.0001)

# How tightly the feet are held to the middle of the deck (metres).
FEET_CENTRED_STD = 0.03
# Probability that a command resample asks for the bow. Zero: this task is standing only.
BOW_ON_BOARD_PROB = 0.0

EPISODE_LENGTH_S = 10.0

STAND_Z_ON_BOARD = bow.STAND_Z + board.DECK_TOP_Z


def _in_board_frame(xy_robot: tuple) -> tuple:
    """A robot-frame offset (forward, left) expressed along and across the board."""
    c, s = math.cos(SKATE_STANCE_YAW), math.sin(SKATE_STANCE_YAW)
    return (c * xy_robot[0] + s * xy_robot[1], -s * xy_robot[0] + c * xy_robot[1])


def make_microduck_skate_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the Microduck SkateStand environment configuration."""
    cfg = bow.make_microduck_polite_bow_env_cfg(play=play)

    # ── Scene: the board, and what counts as ground ───────────────────────────
    cfg.scene.entities = {
        "robot": cfg.scene.entities["robot"],   # must stay first (root state at qpos[:, 0:7])
        "board": board.skateboard_entity_cfg(),
    }
    deck = ContactMatch(mode="geom", pattern="deck", entity="board")
    # Anything of the duck's on the floor: it is no longer on the board.
    robot_floor_cfg = ContactSensorCfg(
        name="robot_floor_contact",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    sensors = []
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor = replace(sensor, secondary=deck)
        sensors.append(sensor)
    cfg.scene.sensors = (*sensors, robot_floor_cfg)

    # Feet on the deck, wheels on the floor, and room for several points per sole.
    cfg.sim.nconmax = 80
    assert "multiccd" not in cfg.sim.mujoco.disableflags, "soles on a box need multi-point contacts"

    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Heights: everything the bow measures from the floor is measured from the deck ──
    cfg.rewards["height_stand"].params["target_height"] = STAND_Z_ON_BOARD
    cfg.rewards["height_l1"].params["target_height"] = STAND_Z_ON_BOARD
    for name in ("bow_pitch_track", "bow_stillness"):
        cfg.rewards[name].params["height_low"] = bow.BOW_GATE_LOW + board.DECK_TOP_Z
        cfg.rewards[name].params["height_high"] = bow.BOW_GATE_HIGH + board.DECK_TOP_Z
    cfg.rewards["head_clearance"].params["min_height"] = bow.HEAD_CLEARANCE_M + board.DECK_TOP_Z
    ground_state = cfg.events["set_ground_state"].params
    ground_state["standing_z_min"] += board.DECK_TOP_Z
    ground_state["standing_z_max"] += board.DECK_TOP_Z

    # ── Rewards: stay in the middle of the deck ───────────────────────────────
    sites_from_board_centre = (
        FOOT_SITES_CENTRE[0] - SOLES_CENTRE[0],
        FOOT_SITES_CENTRE[1] - SOLES_CENTRE[1],
    )
    cfg.rewards["feet_centred"] = RewardTermCfg(
        func=microduck_mdp.feet_centred_on_board,
        weight=1.0,
        params={
            "std": FEET_CENTRED_STD,
            "target_xy": _in_board_frame(sites_from_board_centre),
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
            "board_name": "board",
        },
    )

    # ── Command: the flag stays at "stand" ────────────────────────────────────
    cfg.commands["twist"].sit_prob = BOW_ON_BOARD_PROB

    # ── Observations: the critic, and only the critic, sees the board ─────────
    critic = cfg.observations["critic"].terms
    critic["board_pos"] = ObservationTermCfg(
        func=microduck_mdp.ball_pos_in_base, params={"asset_name": "board"},
    )
    critic["board_vel"] = ObservationTermCfg(
        func=microduck_mdp.ball_vel_in_base, params={"asset_name": "board"},
    )
    critic["board_wheel_vel"] = ObservationTermCfg(
        func=microduck_mdp.board_wheel_vel, params={"asset_name": "board"}, scale=0.05,
    )

    # ── Terminations ──────────────────────────────────────────────────────────
    cfg.terminations["off_board"] = TerminationTermCfg(
        func=microduck_mdp.sensor_contact_terminate,
        params={"sensor_name": robot_floor_cfg.name},
        time_out=False,
    )

    # ── Events ────────────────────────────────────────────────────────────────
    # After the robot's own reset events (dict order): the board goes where the robot ended up.
    cfg.events["reset_board"] = EventTermCfg(
        func=microduck_mdp.reset_board_under_robot,
        mode="reset",
        params={
            "deck_top_z": board.DECK_TOP_Z,
            "wheel_radius": board.WHEEL_RADIUS,
            "stance_yaw": SKATE_STANCE_YAW,
            "centre_offset": SOLES_CENTRE,
            "noise_xy": PLACEMENT_NOISE_XY,
            "noise_yaw": PLACEMENT_NOISE_YAW,
            "coast_speed_range": COAST_SPEED_RANGE,
            "asset_name": "board",
        },
    )
    cfg.events["push_board"] = EventTermCfg(
        func=microduck_mdp.push_board,
        mode="interval",
        interval_range_s=(0.7, 1.5) if play else BOARD_PUSH_INTERVAL_S,
        params={
            "velocity_range": deepcopy(BOARD_PUSH_RANGE),
            "wheel_radius": board.WHEEL_RADIUS,
            "asset_cfg": SceneEntityCfg("board"),
        },
    )
    cfg.events["deck_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("board", geom_names=("deck",)),
            "operation": "abs",
            "ranges": DECK_FRICTION_RANGE,
        },
    )
    _lo, _hi = BOARD_MASS_RANGE
    cfg.events["randomize_board_mass"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("board", body_names=("board",)),
            "alpha_range": (math.log(_lo) / 2.0, math.log(_hi) / 2.0),
        },
    )
    cfg.events["randomize_wheel_friction"] = EventTermCfg(
        func=dr.dof_frictionloss,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("board", joint_names=(r"wheel_.*",)),
            "operation": "abs",
            "ranges": WHEEL_FRICTIONLOSS_RANGE,
        },
    )

    # ── Curriculum: the board is left alone until the duck can stand on it ────
    still = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
    half = {k: (lo / 2.0, hi / 2.0) for k, (lo, hi) in BOARD_PUSH_RANGE.items()}
    cfg.curriculum["board_push_magnitude"] = CurriculumTermCfg(
        func=microduck_mdp.push_curriculum,
        params={
            "event_name": "push_board",
            "push_stages": [
                {"step": 0,         "velocity_range": still},
                {"step": 300 * 24,  "velocity_range": half},
                {"step": 700 * 24,  "velocity_range": deepcopy(BOARD_PUSH_RANGE)},
            ],
        },
    )

    if play:
        # A fresh play env sits at step 0 of every curriculum, which is "no shoves yet".
        # Watching a trained policy wants them at full strength.
        cfg.curriculum.pop("board_push_magnitude", None)
        cfg.curriculum.pop("push_magnitude", None)

    return cfg


# ── RL runner config: the bow's, under its own name ───────────────────────────
MicroduckSkateStandRlCfg = replace(
    bow.MicroduckPoliteBowRlCfg,
    experiment_name="skate_stand",
    run_name="skate_stand",
)
