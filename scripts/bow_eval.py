"""Headless check of a bow checkpoint: hold the flag at 0, then 1, then 0, and print what the
body does. No viewer.

    uv run python scripts/bow_eval.py <model_N.pt> [none|play|train]

The second argument is the shoves: none (default), play (every 0.5-1 s) or train (every 3-6 s).

Columns: trunk pitch and roll (deg), trunk height (m), neck and head pitch (rad), beak-tip
height above the floor (mm), how far forward (+) or back (-) the whole-body centre of mass is from
where it sits when standing (mm), the worse foot's tilt from flat (deg), and whether the head
touches.
"""
import math
import sys
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply_inverse

import mjlab_microduck.tasks  # noqa: F401  (registers the task)
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_polite_bow_env_cfg import COM_FORWARD_OFFSET

TASK = "Mjlab-PoliteBow-Flat-MicroDuck"
ckpt = sys.argv[1]
pushes = sys.argv[2] if len(sys.argv) > 2 else "none"
device = "cuda:0" if torch.cuda.is_available() else "cpu"

env_cfg = load_env_cfg(TASK, play=True)
agent_cfg = load_rl_cfg(TASK)
env_cfg.scene.num_envs = 1
env_cfg.curriculum.pop("push_magnitude", None)  # full strength from the start, if any
if pushes == "none":
    env_cfg.events.pop("push_robot", None)
elif pushes == "train":
    env_cfg.events["push_robot"].interval_range_s = (3.0, 6.0)
# Keep going after a head touch, so the table shows it instead of a reset.
env_cfg.terminations.pop("head_on_ground", None)

env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=device)
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
policy = runner.get_inference_policy(device=device)

u = env.unwrapped
robot = u.scene["robot"]
term = u.command_manager.get_term("twist")
feet = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
feet.resolve(u.scene)
beak = SceneEntityCfg("robot", site_names=["mouth_tip"])
beak.resolve(u.scene)
neck_i, head_i = layout.NECK[0], layout.NECK[1]
dt = u.step_dt

o = env.get_observations()
obs = o[0] if isinstance(o, tuple) else o
schedule = [(0.0, 0.0), (2.0, 1.0), (7.0, 0.0), (10.0, 1.0), (15.0, 0.0)]
t, n, falls = 0.0, 0, 0
bowed = {"pitch": [], "beak": [], "com": [], "tilt": [], "touch": 0, "steps": 0}
print(f"pushes: {pushes}; target {math.degrees(env_cfg.commands['twist'].bow_pitch):.1f} deg")
print(f"{'t':>5} {'flag':>4} {'pitch':>6} {'roll':>5} {'z':>6} {'neck':>6} {'head':>6} {'beak':>5} {'com':>5} {'tilt':>5}  notes")
per_print = int(round(0.5 / dt))
while t < 18.0:
    flag = [f for s, f in schedule if s <= t][-1]
    term.vel_command_b[:, 0] = flag
    with torch.no_grad():
        act = policy(obs)
    o = env.step(act)
    obs = o[0]
    t += dt
    n += 1
    done = bool(o[2][0].item()) if len(o) > 2 else False
    falls += done
    pitch = math.degrees(mdp._trunk_forward_pitch(robot)[0].item())
    roll = math.degrees(mdp._trunk_roll(robot)[0].item())
    z = (robot.data.root_link_pos_w[0, 2] - u.scene.terrain.env_origins[0, 2]).item()
    jp = mdp._servo_joint_pos(u, robot)[0]
    beak_mm = 1000 * (robot.data.site_pos_w[0, beak.site_ids[0], 2] - u.scene.terrain.env_origins[0, 2]).item()
    com_mm = 1000 * (mdp._com_offset_from_feet(robot, feet)[0, 0].item() - COM_FORWARD_OFFSET)
    g = torch.nn.functional.normalize(robot.data.gravity_vec_w, dim=-1)
    tilt = 0.0
    for sid in feet.site_ids:
        p = quat_apply_inverse(robot.data.site_quat_w[:, sid, :], g)[0]
        tilt = max(tilt, math.degrees(math.asin(min(1.0, p[:2].norm().item()))))
    touch = bool(mdp.sensor_in_contact(u, "head_ground_contact")[0].item() > 0.5)
    settled = any(s + 2.0 <= t < e for (s, f), (e, _) in zip(schedule, schedule[1:] + [(18.0, 0)]) if f == 1.0)
    if settled:
        bowed["pitch"].append(pitch); bowed["beak"].append(beak_mm)
        bowed["com"].append(com_mm); bowed["tilt"].append(tilt)
        bowed["touch"] += touch; bowed["steps"] += 1
    if n % per_print == 0 or done:
        notes = ("HEAD ON FLOOR " if touch else "") + ("RESET" if done else "")
        print(f"{t:5.1f} {flag:4.0f} {pitch:6.1f} {roll:5.1f} {z:6.3f} {jp[neck_i].item():6.2f} {jp[head_i].item():6.2f} "
              f"{beak_mm:5.0f} {com_mm:5.0f} {tilt:5.1f}  {notes}")

mean = lambda v: sum(v) / max(len(v), 1)
print(f"\nheld bow (from 2 s after each flag): pitch {mean(bowed['pitch']):.1f} deg, "
      f"beak {min(bowed['beak'], default=0):.0f} mm at its lowest, CoM {mean(bowed['com']):+.0f} mm from its standing spot, "
      f"worst foot tilt {max(bowed['tilt'], default=0):.1f} deg, head on the floor in "
      f"{bowed['touch']}/{bowed['steps']} steps; resets {falls}")
