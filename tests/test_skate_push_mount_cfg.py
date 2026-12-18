"""The two skating experiments built on SkateStand: stepping up onto the board, and pushing
off. What each allows that standing forbids, and that the policy's inputs stay the same."""

import math

from mjlab_microduck.robot import skateboard as board
from mjlab_microduck.tasks import microduck_skate_mount_env_cfg as mount
from mjlab_microduck.tasks import microduck_skate_push_env_cfg as push
from mjlab_microduck.tasks import microduck_skate_stand_env_cfg as skate


def _actor_terms(cfg):
    return list(cfg.observations["actor"].terms)


def test_all_three_feed_the_policy_the_same_observations():
    stand = _actor_terms(skate.make_microduck_skate_stand_env_cfg())
    assert _actor_terms(mount.make_microduck_skate_mount_env_cfg()) == stand
    for stance in push.STANCES:
        assert _actor_terms(push.make_microduck_skate_push_env_cfg(stance=stance)) == stand


def test_the_mount_starts_on_the_floor_with_the_board_a_toe_gap_ahead():
    cfg = mount.make_microduck_skate_mount_env_cfg()
    spawn = cfg.events["set_ground_state"].params
    assert math.isclose(spawn["standing_z_min"], 0.11)
    reset = cfg.events["reset_board"].params
    ahead, sideways = reset["centre_offset"]
    assert sideways == 0.0
    # Deck edge = centre − half its width; the toes reach TOES_AHEAD.
    assert math.isclose(ahead - board.DECK_WIDTH / 2.0 - mount.TOES_AHEAD, mount.TOE_GAP)
    assert reset["coast_speed_range"] == (0.0, 0.0)
    assert "push_board" not in cfg.events and "board_push_magnitude" not in cfg.curriculum


def test_the_mount_may_touch_the_floor_and_is_paid_for_the_deck():
    cfg = mount.make_microduck_skate_mount_env_cfg()
    assert "off_board" not in cfg.terminations
    assert "robot_floor_contact" not in [s.name for s in cfg.scene.sensors]
    assert cfg.rewards["feet_to_board"].weight > 0.0          # self-negating term
    assert cfg.rewards["height_stand"].params["target_height"] > 0.14   # measured from the deck
    # SkateStand itself is untouched.
    assert "off_board" in skate.make_microduck_skate_stand_env_cfg().terminations


def test_each_push_stance_commands_its_own_axis_and_only_forwards():
    for stance, axis in (("scooter", 0), ("sideways", 1)):
        cfg = push.make_microduck_skate_push_env_cfg(stance=stance)
        ranges = cfg.commands["twist"].ranges
        along = (ranges.lin_vel_x, ranges.lin_vel_y)[axis]
        across = (ranges.lin_vel_x, ranges.lin_vel_y)[1 - axis]
        assert along == push.SPEED_RANGE and across == (0.0, 0.0) and ranges.ang_vel_z == (0.0, 0.0)
        assert cfg.rewards["board_speed_track"].params["command_axis"] == axis
        assert cfg.rewards["board_speed_l1"].weight > 0.0     # self-negating term


def test_pushing_drops_the_standing_rules_and_ends_when_duck_and_board_part():
    for stance in push.STANCES:
        cfg = push.make_microduck_skate_push_env_cfg(stance=stance)
        for name in ("com_over_feet", "feet_grounded", "height_l1", "bow_pitch_track"):
            assert name not in cfg.rewards
        assert "off_board" not in cfg.terminations
        assert cfg.terminations["left_the_board"].time_out is False
        assert cfg.events["reset_board"].params["coast_speed_range"] == (0.0, 0.0)
        assert cfg.events["randomize_wheel_friction"].params["ranges"][0] > 0.0


def test_the_scooter_starts_with_one_foot_on_the_deck_and_the_other_on_the_floor():
    cfg = push.make_microduck_skate_push_env_cfg(stance="scooter")
    reset = cfg.events["reset_board"].params
    assert reset["stance_yaw"] == 0.0 and math.isclose(reset["centre_offset"][1], 0.0424)
    assert math.isclose(cfg.events["set_ground_state"].params["standing_z_min"], 0.11)
    assert cfg.events["fold_deck_leg"].params["offsets"] == push.SCOOTER_LEFT_LEG_FOLD
    order = list(cfg.events)
    assert order.index("fold_deck_leg") > order.index("reset_robot_joints")
    sensors = {s.name: s for s in cfg.scene.sensors}
    assert "left" in sensors["deck_feet_contact"].primary.pattern
    assert "right" not in sensors["deck_feet_contact"].primary.pattern
    # The sideways stance keeps SkateStand's start.
    sideways = push.make_microduck_skate_push_env_cfg(stance="sideways")
    assert "fold_deck_leg" not in sideways.events
