"""Microduck SkatePush task — get the skateboard moving, and keep it moving, by pushing.

AN EXPERIMENT (2026-12-17). Nobody has seen this learn yet. Step three of skating, tried early
because a night of unattended training was on offer.

The board has no motor and its wheels only roll straight, so the one way to gain speed is to
put a foot on the floor and push. The twist command asks for a speed along the board
(0.1–0.5 m/s, or zero for "just stand"); the reward is the board doing that speed WITH the duck
on it.

Two stances, registered as two tasks, because which one a duck can push from is the open
question:

  scooter   The duck faces down the board with its LEFT foot on the deck and its right foot on
            the floor beside it, 31 mm lower. The push is a walking stroke of the right leg.
            The command is the twist's x. Episodes start with the left leg folded by the
            deck's height (SCOOTER_LEFT_LEG_FOLD), so that both feet start on something. The
            policy has to hold that fold itself: an action of zero is the HOME pose, which
            straightens the leg and tips the duck onto its right foot.
  sideways  The SkateStand stance: both feet on the deck, the board rolling along the duck's
            left-right axis. A push means stepping a foot off the deck across the board and
            driving sideways from the hip. The command is the twist's y.

Built on SkateStand (same board, same blind policy, same 65-D layout, the critic sees the
board), with the standing rewards taken out — a pushing duck crouches on one leg, has its weight
off the middle of its feet, and has a foot on the floor, all of which SkateStand forbids:

  - The bow command and every bow term go; the twist is an ordinary velocity command again.
  - A foot on the floor is allowed. The episode ends when duck and board part company
    (left_the_board), when the duck tips over, or when its head finds the floor.
  - board_speed_track pays only while a foot is on the deck, so kicking the board away at the
    right speed earns nothing. board_speed_l1 is its always-on slope.
  - The ride starts from rest, and the wheels drag a little, so speed has to be made and kept.
  - Nobody shoves the board; the trunk still gets the bow's gentle shoves.
"""

import math
from dataclasses import dataclass
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

from mjlab_microduck import layout as _layout
from mjlab_microduck.robot import skateboard as board
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_skate_stand_env_cfg as skate

class BoardSpeedCommand(UniformVelocityCommand):
    """The twist command with one slider in the viewer instead of three.

    mjlab's own panel builds a slider per twist axis from that axis's maximum, and refuses a
    maximum of zero — which is what two of the three axes have here. The viewer gets one
    "speed" slider for the axis that carries the board's speed: tick Enable and drag it."""

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None) -> None:
        lo, hi = SPEED_RANGE
        with server.gui.add_folder("Board speed"):
            self._joystick_enabled = server.gui.add_checkbox("Enable", initial_value=False)
            self._speed_slider = server.gui.add_slider(
                "speed (m/s)", min=0.0, max=hi, step=0.05, initial_value=0.0
            )
        self._joystick_sliders = []
        self._joystick_get_env_idx = get_env_idx

    def compute(self, dt: float) -> None:
        super().compute(dt)
        if self._joystick_enabled is not None and self._joystick_enabled.value:
            idx = self._joystick_get_env_idx()
            self.vel_command_b[idx, :] = 0.0
            self.vel_command_b[idx, self.cfg.speed_axis] = self._speed_slider.value


@dataclass(kw_only=True)
class BoardSpeedCommandCfg(UniformVelocityCommandCfg):
    speed_axis: int = 0     # 0: the duck's forward axis, 1: its left

    def build(self, env) -> BoardSpeedCommand:
        return BoardSpeedCommand(self, env)


# Stance → (board yaw from the duck's heading, where the board's centre goes from the trunk
# root in the duck's frame, which twist axis carries the speed, which feet belong on the deck).
# The left sole's middle is 42.4 mm to the duck's left at HOME (the foot site's y).
STANCES = {
    "scooter":  {"yaw": 0.0,           "centre": board.SCOOTER_CENTRE, "axis": 0, "deck_feet": "left"},
    "sideways": {"yaw": math.pi / 2.0, "centre": board.SOLES_CENTRE,              "axis": 1, "deck_feet": "left|right"},
}

# What lifts the left sole by the deck's 31 mm from HOME, keeping it level and under the hip:
# added to hip pitch, knee and ankle. Solved numerically on the 15-joint model, 2026-12-17, for
# the standard board; a deck at another height needs it solved again.
SCOOTER_LEFT_LEG_FOLD = {"left_hip_pitch": 0.5745, "left_knee": 1.0693, "left_ankle": 0.4948}
# The same fold as absolute joint angles (HOME is −0.4579, −0.0049, +0.4530 on these three).
SCOOTER_LEFT_LEG_FOLDED = board.SCOOTER_LEFT_LEG_FOLDED

SPEED_RANGE = (0.1, 0.5)                 # m/s asked for along the board
STANDING_ENVS = 0.1                      # share of ducks asked for zero: just stand there
COMMAND_RESAMPLE_S = (4.0, 8.0)
WHEEL_FRICTIONLOSS_RANGE = (0.00005, 0.0002)   # some drag always: a push has to be repeated
LEFT_THE_BOARD_M = 0.10
EPISODE_LENGTH_S = 10.0

_LEG_JOINTS = list(_layout.LEGS)
_NECK_JOINTS = list(_layout.NECK)

# What SkateStand rewards that a pushing duck cannot do.
_STANDING_ONLY = (
    "bow_pitch_track", "bow_pitch_l1", "bow_head_pose", "bow_head_pose_l1", "bow_stillness",
    "com_over_feet", "feet_flat", "feet_grounded", "feet_centred",
    "height_stand", "height_l1", "pose_stand_legs", "trunk_roll",
)


def make_microduck_skate_push_env_cfg(play: bool = False, stance: str = "scooter") -> ManagerBasedRlEnvCfg:
    """Create the Microduck SkatePush environment configuration for one stance."""
    how = STANCES[stance]
    cfg = skate.make_microduck_skate_stand_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Sensors: which feet are on the deck; the floor is no longer forbidden ──
    deck = ContactMatch(mode="geom", pattern="deck", entity="board")
    deck_feet_cfg = ContactSensorCfg(
        name="deck_feet_contact",
        primary=ContactMatch(
            mode="geom", pattern=rf"^({how['deck_feet']})_foot_collision$", entity="robot",
        ),
        secondary=deck,
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = (
        *(s for s in cfg.scene.sensors if s.name != "robot_floor_contact"),
        deck_feet_cfg,
    )
    del cfg.terminations["off_board"]

    # ── Command: a speed along the board, in the twist slot ───────────────────
    lo, hi = SPEED_RANGE
    along = (lo, hi)
    cfg.commands["twist"] = BoardSpeedCommandCfg(
        speed_axis=how["axis"],
        entity_name="robot",
        resampling_time_range=COMMAND_RESAMPLE_S,
        rel_standing_envs=STANDING_ENVS,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=along if how["axis"] == 0 else (0.0, 0.0),
            lin_vel_y=along if how["axis"] == 1 else (0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
        ),
    )

    # ── Rewards ───────────────────────────────────────────────────────────────
    for name in _STANDING_ONLY:
        del cfg.rewards[name]
    speed = {"command_name": "twist", "command_axis": how["axis"], "board_name": "board"}
    cfg.rewards["board_speed_track"] = RewardTermCfg(
        func=microduck_mdp.board_speed_track,
        weight=5.0,
        params={**speed, "std": 0.12, "foot_sensor": deck_feet_cfg.name},
    )
    cfg.rewards["board_speed_l1"] = RewardTermCfg(
        func=microduck_mdp.board_speed_l1,
        weight=3.0,    # self-negating
        params=dict(speed),
    )
    # 1.0 with every deck foot on the deck (one for scooter, two for sideways, where a foot
    # that has stepped off to push costs half of it for as long as it is off).
    cfg.rewards["on_deck"] = RewardTermCfg(
        func=microduck_mdp.single_foot_grounded_reward if stance == "scooter"
        else microduck_mdp.feet_grounded_reward,
        weight=2.0,
        params={"sensor_name": deck_feet_cfg.name},
    )
    cfg.rewards["stays_with_board"] = RewardTermCfg(
        func=microduck_mdp.duck_stays_with_board,
        weight=1.0,
        params={"centre_offset": how["centre"], "std": 0.04, "board_name": "board"},
    )
    cfg.rewards["upright"] = RewardTermCfg(
        func=microduck_mdp.trunk_upright,
        weight=1.5,
        params={"std": math.radians(15.0)},
    )
    # Loose pulls towards HOME: the neck has no business moving, the legs may, to push.
    cfg.rewards["pose_neck"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=0.5,
        params={"std": 0.3, "joint_indices": _NECK_JOINTS, "target_overrides": None},
    )
    # For the scooter the legs' target is HOME with the deck leg folded — the start pose — and
    # it is held tighter: holding that fold is the first thing there is to learn.
    fold = None
    if stance == "scooter":
        fold = _layout.by_name(SCOOTER_LEFT_LEG_FOLDED)
    cfg.rewards["pose_legs"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=1.0 if stance == "scooter" else 0.3,
        params={"std": 0.6 if stance == "scooter" else 1.0, "joint_indices": _LEG_JOINTS, "target_overrides": fold},
    )

    # ── Terminations ──────────────────────────────────────────────────────────
    cfg.terminations["left_the_board"] = TerminationTermCfg(
        func=microduck_mdp.left_the_board,
        params={"centre_offset": how["centre"], "max_distance": LEFT_THE_BOARD_M, "board_name": "board"},
        time_out=False,
    )

    # ── Events: this stance, from rest, with nobody shoving the board ─────────
    reset = cfg.events["reset_board"].params
    reset["stance_yaw"] = how["yaw"]
    reset["centre_offset"] = how["centre"]
    reset["coast_speed_range"] = (0.0, 0.0)
    del cfg.events["push_board"]
    if stance == "scooter":
        # Right foot on the floor, left foot on the deck: the trunk starts at floor standing
        # height and the left leg starts folded.
        ground_state = cfg.events["set_ground_state"].params
        ground_state["standing_z_min"] -= board.DECK_TOP_Z
        ground_state["standing_z_max"] -= board.DECK_TOP_Z
        cfg.events["fold_deck_leg"] = EventTermCfg(
            func=microduck_mdp.offset_joints_at_reset,
            mode="reset",
            params={"offsets": dict(SCOOTER_LEFT_LEG_FOLD), "noise": 0.03},
        )
    cfg.curriculum.pop("board_push_magnitude", None)
    cfg.events["randomize_wheel_friction"].params["ranges"] = WHEEL_FRICTIONLOSS_RANGE

    # The critic also sees how far the board is from the speed asked for.
    cfg.observations["critic"].terms["board_speed_error"] = ObservationTermCfg(
        func=microduck_mdp.board_speed_error, params=dict(speed),
    )

    return cfg


def _rl_cfg(stance: str):
    return replace(
        skate.MicroduckSkateStandRlCfg,
        experiment_name=f"skate_push_{stance}",
        run_name=f"skate_push_{stance}",
        max_iterations=3000,
    )


MicroduckSkatePushScooterRlCfg = _rl_cfg("scooter")
MicroduckSkatePushSidewaysRlCfg = _rl_cfg("sideways")
