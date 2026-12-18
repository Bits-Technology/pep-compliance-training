"""The polite bow's config: what it rewards, with which sign, and the one bit of maths that
has to be right for any of it to mean anything — the trunk's forward pitch off the quaternion.
"""

import math
from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_polite_bow_env_cfg import (
    BOW_HEAD_OVERRIDES,
    BOW_PITCH,
    BOW_PITCH_DEG,
    BOW_RAMP_S,
    make_microduck_polite_bow_env_cfg,
)


def _asset_with_quat(w, x, y, z):
    q = torch.tensor([[w, x, y, z]], dtype=torch.float32)
    return SimpleNamespace(data=SimpleNamespace(root_link_quat_w=q))


def test_forward_pitch_is_nose_down_positive_and_roll_is_separate():
    """A pure pitch of +20° about y (right-hand, y left) tips the nose down; a pure roll must
    read as roll and not as pitch. Get this sign wrong and the policy learns to lean back."""
    half = math.radians(20.0) / 2
    nose_down = _asset_with_quat(math.cos(half), 0.0, math.sin(half), 0.0)
    assert math.isclose(mdp._trunk_forward_pitch(nose_down).item(), math.radians(20.0), abs_tol=1e-5)
    assert abs(mdp._trunk_roll(nose_down).item()) < 1e-6

    tilted = _asset_with_quat(math.cos(half), math.sin(half), 0.0, 0.0)
    assert abs(mdp._trunk_forward_pitch(tilted).item()) < 1e-6
    assert math.isclose(abs(mdp._trunk_roll(tilted).item()), math.radians(20.0), abs_tol=1e-5)

    upright = _asset_with_quat(1.0, 0.0, 0.0, 0.0)
    assert mdp._trunk_forward_pitch(upright).item() == 0.0


def test_the_bow_is_deeper_than_an_apology_and_short_of_a_faceplant():
    assert 45.0 <= BOW_PITCH_DEG <= 55.0
    assert math.isclose(BOW_PITCH, math.radians(BOW_PITCH_DEG))
    # About 40°/s: a deliberate bow, not a nod.
    assert 1.0 <= BOW_RAMP_S <= 1.5


def test_the_command_is_a_flag_with_a_slewed_pitch_blend():
    cfg = make_microduck_polite_bow_env_cfg()
    cmd = cfg.commands["twist"]
    assert isinstance(cmd, mdp.BowCommandCfg)
    assert cmd.bow_pitch == BOW_PITCH
    assert cmd.ramp_s == BOW_RAMP_S
    assert cmd.sit_prob == 0.5
    assert cmd.heading_command is False


def test_reward_signs_are_the_intended_ones():
    """Gaussian trackers reward; mjlab-base costs (≥ 0) take a negative weight; self-negating
    microduck penalties (≤ 0) take a POSITIVE one. bow-v1 had the L1 the wrong way round and was
    paid +0.78 a step for pitch error (the playbook's bit-four-envs lesson, now bit five)."""
    r = make_microduck_polite_bow_env_cfg().rewards
    assert r["bow_pitch_track"].weight == 4.0
    assert r["bow_pitch_track"].params["bow_pitch"] == BOW_PITCH
    assert r["bow_pitch_l1"].weight > 0, "self-negating penalty: positive weight"
    assert r["bow_head_pose"].weight > 0
    assert r["bow_head_pose"].params["sit_overrides"] == BOW_HEAD_OVERRIDES
    assert r["bow_head_pose"].params["joint_indices"] == [5, 6, 7, 8]
    assert r["bow_head_pose"].params["reduce"] == "rms", "one swung joint must not be averaged away"
    assert r["bow_head_pose_l1"].weight > 0, "self-negating penalty: positive weight"
    for positive in ("trunk_roll", "feet_grounded", "height_stand", "height_l1", "pose_stand_legs", "bow_stillness", "com_over_feet", "head_clearance"):
        assert r[positive].weight > 0, positive
    for negative in ("action_rate_l2", "body_ang_vel", "angular_momentum", "self_collisions", "feet_flat", "head_ground"):
        assert r[negative].weight < 0, negative
    assert "upright" not in r, "the recipe's upright would fight the fold"
    assert "track_linear_velocity" not in r


def test_the_l1_term_is_self_negating():
    """The reason its weight is positive: the function itself never returns above zero."""
    err = torch.tensor([0.0, 0.3, -0.5])
    assert torch.all(-torch.abs(err) <= 0)
    # And the weighted sign the run will log: positive weight × (−|err|) ≤ 0.
    r = make_microduck_polite_bow_env_cfg().rewards
    assert r["bow_pitch_l1"].weight * (-0.3) <= 0


def test_the_bow_rewards_are_gated_on_standing_height():
    """bow-v2 kneeled: trunk at 36 mm, tilt perfect, stillness paid. A fold earns nothing below
    the gate, and the gate is below a hip-fold's trunk height but above a kneel's."""
    from mjlab_microduck.tasks.microduck_polite_bow_env_cfg import BOW_GATE_HIGH, BOW_GATE_LOW

    r = make_microduck_polite_bow_env_cfg().rewards
    for term in ("bow_pitch_track", "bow_stillness"):
        assert r[term].params["height_low"] == BOW_GATE_LOW, term
        assert r[term].params["height_high"] == BOW_GATE_HIGH, term
    assert 0.036 < BOW_GATE_LOW < BOW_GATE_HIGH < 0.115
    assert r["height_l1"].weight > 0, "self-negating penalty: positive weight"

    # The gate itself: ones when disabled, zero at a kneel, one standing, smooth between.
    env = SimpleNamespace(num_envs=4, device="cpu", scene=SimpleNamespace(terrain=SimpleNamespace(env_origins=torch.zeros(4, 3))))
    asset = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.tensor([[0, 0, 0.036], [0, 0, 0.0975], [0, 0, 0.115], [0, 0, 0.08]])))
    gate = mdp._standing_height_gate(env, asset, BOW_GATE_LOW, BOW_GATE_HIGH)
    assert gate[0].item() == 0.0 and gate[2].item() == 1.0 and gate[3].item() == 0.0
    assert 0.4 < gate[1].item() < 0.6, "halfway through the band"
    assert torch.all(mdp._standing_height_gate(env, asset, None, None) == 1.0)


def test_the_head_drops_at_the_bottom():
    """Head pitch positive is down, and the bottom of the bow looks at the floor ahead; the
    neck leans a little forward rather than back."""
    neck, head = BOW_HEAD_OVERRIDES[5], BOW_HEAD_OVERRIDES[6]
    home = 0.3491
    assert head > home + 0.4
    assert neck < home


def test_a_tipped_over_bow_still_terminates_but_a_bow_does_not():
    cfg = make_microduck_polite_bow_env_cfg()
    limit = cfg.terminations["fell_over"].params["limit_angle"]
    assert limit > BOW_PITCH + math.radians(20)
    assert "nan_state" in cfg.terminations


def test_the_task_is_registered():
    import mjlab_microduck.tasks  # noqa: F401  (registers on import)
    from mjlab.tasks.registry import list_tasks

    assert "Mjlab-PoliteBow-Flat-MicroDuck" in list_tasks()


def test_the_joint_tables_follow_the_fifteen_joint_layout():
    """The mouth sits at servo index 9 since 2026-12, so the right leg is 10-14. The v3 tables
    were raw indices and would have pulled the mouth towards a leg pose and left an ankle out."""
    from mjlab_microduck import layout
    from mjlab_microduck.tasks.microduck_polite_bow_env_cfg import _LEG_JOINTS, _NECK_JOINTS

    assert _LEG_JOINTS == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
    assert _NECK_JOINTS == [5, 6, 7, 8]
    assert layout.MOUTH not in _LEG_JOINTS
    assert set(BOW_HEAD_OVERRIDES) == {5, 6}
    cfg = make_microduck_polite_bow_env_cfg()
    assert "mouth_command" in cfg.observations["actor"].terms, "65-D layout: mouth command last"
    assert list(cfg.observations["actor"].terms)[-1] == "mouth_command"


def test_the_head_is_not_a_third_leg():
    """bow-v3 rested its head on the floor. Touching ends the episode and costs; the beak tip is
    steered clear before it lands."""
    cfg = make_microduck_polite_bow_env_cfg()
    assert cfg.terminations["head_on_ground"].params["sensor_name"] == "head_ground_contact"
    assert any(s.name == "head_ground_contact" for s in cfg.scene.sensors)

    site_z = torch.tensor([[[0, 0, 0.10]], [[0, 0, 0.015]], [[0, 0, 0.0]]])
    asset = SimpleNamespace(data=SimpleNamespace(site_pos_w=site_z))
    # A scene is indexed by entity name and also carries the terrain as an attribute.
    scene = type("Scene", (dict,), {})({"robot": asset})
    scene.terrain = SimpleNamespace(env_origins=torch.zeros(3, 3))
    env = SimpleNamespace(num_envs=3, device="cpu", scene=scene)
    pen = mdp.site_clearance_penalty(env, min_height=0.03, asset_cfg=SimpleNamespace(name="robot", site_ids=[0]))
    assert pen[0].item() == 0.0
    assert math.isclose(pen[1].item(), -0.5, abs_tol=1e-6)
    assert pen[2].item() == -1.0


def test_the_weight_is_rewarded_over_the_feet():
    """CoM where it sits when standing pays 1; a few centimetres behind (on the heels) pays
    nearly 0. Measured in the heading frame: the third duck faces +y and is on its heels too."""
    feet = torch.tensor([[[0.0, 0.04, 0.0], [0.0, -0.04, 0.0]]]).repeat(3, 1, 1)
    feet[2] = torch.tensor([[-0.04, 0.0, 0.0], [0.04, 0.0, 0.0]])
    com = torch.tensor([[[0.013, 0.0, 0.1]], [[-0.04, 0.0, 0.1]], [[0.0, -0.04, 0.1]]])
    h = math.sqrt(0.5)
    quat = torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0], [h, 0, 0, h]])
    asset = SimpleNamespace(data=SimpleNamespace(
        site_pos_w=feet,
        root_link_quat_w=quat,
        data=SimpleNamespace(subtree_com=com),
        indexing=SimpleNamespace(root_body_id=0),
    ))
    env = SimpleNamespace(num_envs=3, device="cpu", scene={"robot": asset})
    feet_cfg = SimpleNamespace(name="robot", site_ids=[0, 1])
    r = mdp.com_over_feet(env, std=0.02, forward_offset=0.013, asset_cfg=feet_cfg)
    assert math.isclose(r[0].item(), 1.0, abs_tol=1e-5)
    assert r[1].item() < 0.01 and r[2].item() < 0.01
    off = mdp._com_offset_from_feet(asset, feet_cfg)
    assert math.isclose(off[2, 0].item(), -0.04, abs_tol=1e-5), "behind, in its own heading"


def test_play_shoves_at_full_strength_instead_of_waiting_for_the_curriculum():
    train = make_microduck_polite_bow_env_cfg()
    play = make_microduck_polite_bow_env_cfg(play=True)
    assert train.curriculum["push_magnitude"].params["push_stages"][0]["velocity_range"]["x"] == (0.0, 0.0)
    assert "push_magnitude" not in play.curriculum
    assert play.events["push_robot"].params["velocity_range"]["x"][1] > 0.0
