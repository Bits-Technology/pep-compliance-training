"""SkateStand's config: the board under the duck, what counts as ground, and what the policy
is not allowed to see."""

import math

import mujoco
import torch

from mjlab_microduck.robot import skateboard as board
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_polite_bow_env_cfg as bow
from mjlab_microduck.tasks import microduck_skate_stand_env_cfg as skate


def test_the_board_rests_on_its_wheels_with_the_deck_where_the_constants_say():
    spec = board.get_skateboard_spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    m = spec.compile()
    d = mujoco.MjData(m)
    for _ in range(400):
        mujoco.mj_step(m, d)
    assert math.isclose(d.qpos[2], board.DECK_TOP_Z, abs_tol=5e-4)
    assert math.isclose(m.body_subtreemass[m.body("board").id], board.BOARD_MASS, rel_tol=1e-6)
    assert m.nu == 0, "the board is a prop: nothing on it is driven"


def test_a_positive_wheel_speed_rolls_the_board_forward():
    spec = board.get_skateboard_spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qvel[0] = 0.3
    d.qvel[6:] = 0.3 / board.WHEEL_RADIUS
    for _ in range(200):
        mujoco.mj_step(m, d)
    # Rolling, not skidding: it keeps its speed and the wheels keep theirs.
    assert d.qvel[0] > 0.28
    assert all(w > 0.9 * 0.3 / board.WHEEL_RADIUS for w in d.qvel[6:])


def test_the_deck_is_big_enough_for_the_feet_it_was_sized_for():
    # Soles at HOME: 54 mm long, 126 mm apart outside to outside (see SOLES_CENTRE's note).
    along, across = (0.126, 0.054) if abs(math.sin(skate.SKATE_STANCE_YAW)) > 0.7 else (0.054, 0.126)
    assert board.DECK_LENGTH >= along + 0.04
    assert board.DECK_WIDTH >= across + 0.02


def test_the_robot_is_first_and_the_board_is_second():
    cfg = skate.make_microduck_skate_stand_env_cfg()
    assert list(cfg.scene.entities) == ["robot", "board"]


def test_ground_for_the_feet_is_the_deck_and_the_floor_ends_the_episode():
    cfg = skate.make_microduck_skate_stand_env_cfg()
    sensors = {s.name: s for s in cfg.scene.sensors}
    feet = sensors["feet_ground_contact"]
    assert (feet.secondary.entity, feet.secondary.pattern) == ("board", "deck")
    floor = sensors["robot_floor_contact"]
    assert floor.primary.mode == "subtree" and floor.secondary.pattern == "terrain"
    off = cfg.terminations["off_board"]
    assert off.params["sensor_name"] == "robot_floor_contact" and off.time_out is False
    # The bow's own config must not have been edited in place.
    bow_feet = {s.name: s for s in bow.make_microduck_polite_bow_env_cfg().scene.sensors}
    assert bow_feet["feet_ground_contact"].secondary.pattern == "terrain"


def test_heights_are_measured_from_the_deck():
    cfg = skate.make_microduck_skate_stand_env_cfg()
    up = board.DECK_TOP_Z
    assert math.isclose(cfg.rewards["height_stand"].params["target_height"], bow.STAND_Z + up)
    assert math.isclose(cfg.rewards["height_l1"].params["target_height"], bow.STAND_Z + up)
    assert math.isclose(cfg.rewards["bow_pitch_track"].params["height_high"], bow.BOW_GATE_HIGH + up)
    spawn = cfg.events["set_ground_state"].params
    assert math.isclose(spawn["standing_z_min"], 0.11 + up)
    assert spawn["standing_z_max"] > spawn["standing_z_min"]


def test_the_policy_is_blind_to_the_board_and_the_critic_is_not():
    cfg = skate.make_microduck_skate_stand_env_cfg()
    actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
    for name in ("board_pos", "board_vel", "board_wheel_vel"):
        assert name in critic and name not in actor
    # Same actor terms as the bow: the same 65-D layout goes to the robot.
    assert list(actor) == list(bow.make_microduck_polite_bow_env_cfg().observations["actor"].terms)


def test_the_flag_stays_at_stand_and_the_board_is_reset_after_the_robot():
    cfg = skate.make_microduck_skate_stand_env_cfg()
    assert cfg.commands["twist"].sit_prob == 0.0
    order = list(cfg.events)
    assert order.index("reset_board") > order.index("set_ground_state")
    assert order.index("reset_board") > order.index("reset_robot_joints")


def test_board_shoves_ramp_in_and_play_gets_them_at_full_strength():
    cfg = skate.make_microduck_skate_stand_env_cfg()
    stages = cfg.curriculum["board_push_magnitude"].params["push_stages"]
    assert stages[0]["velocity_range"]["x"] == (0.0, 0.0)
    assert stages[-1]["velocity_range"] == skate.BOARD_PUSH_RANGE
    play = skate.make_microduck_skate_stand_env_cfg(play=True)
    assert "board_push_magnitude" not in play.curriculum
    assert play.events["push_board"].params["velocity_range"] == skate.BOARD_PUSH_RANGE


def test_multi_point_contacts_stay_on_for_soles_on_a_box():
    cfg = skate.make_microduck_skate_stand_env_cfg()
    assert "multiccd" not in cfg.sim.mujoco.disableflags


def test_yaw_of_reads_heading():
    half = math.radians(40.0) / 2
    q = torch.tensor([[math.cos(half), 0.0, 0.0, math.sin(half)]])
    assert math.isclose(mdp._yaw_of(q).item(), math.radians(40.0), abs_tol=1e-6)


def test_the_feet_target_is_expressed_along_and_across_the_board():
    # Sideways stance: 7 mm behind the middle of the soles is 7 mm to one side of the board.
    along, across = skate._in_board_frame((-0.007, 0.0))
    if math.isclose(skate.SKATE_STANCE_YAW_DEG, 90.0):
        assert abs(along) < 1e-9 and math.isclose(across, 0.007)
