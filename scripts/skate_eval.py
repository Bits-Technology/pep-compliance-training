"""Headless check of a SkateStand checkpoint: put the duck on the board, roll it, shove it, and
print what happens. No viewer.

    uv run python scripts/skate_eval.py <model_N.pt> [none|play|train] [coast m/s]

The second argument is the shoves, to the board and to the trunk: none (default), play (every
0.7-1.5 s, harder than training) or train (as trained). The third fixes the starting speed of
the ride; left out, each episode draws one as in training.

Columns: trunk pitch and roll (deg), trunk height above the deck (mm), where the middle of the
feet is from the middle of the deck (mm, along the board and across it), how far the whole-body
centre of mass is from its standing spot over the feet (mm, forward +), the board's speed
along its roll axis (m/s), and feet on the deck (2 = both).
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
from mjlab_microduck.robot import skateboard
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_skate_stand_env_cfg as skate
from mjlab_microduck.tasks.microduck_polite_bow_env_cfg import COM_FORWARD_OFFSET

TASK = "Mjlab-SkateStand-Flat-MicroDuck"
ckpt = sys.argv[1]
pushes = sys.argv[2] if len(sys.argv) > 2 else "none"
coast = float(sys.argv[3]) if len(sys.argv) > 3 else None
device = "cuda:0" if torch.cuda.is_available() else "cpu"
SECONDS = 30.0

env_cfg = load_env_cfg(TASK, play=True)
agent_cfg = load_rl_cfg(TASK)
env_cfg.scene.num_envs = 1
if pushes == "none":
    env_cfg.events.pop("push_robot", None)
    env_cfg.events.pop("push_board", None)
elif pushes == "train":
    env_cfg.events["push_robot"].interval_range_s = (3.0, 6.0)
    env_cfg.events["push_board"].interval_range_s = skate.BOARD_PUSH_INTERVAL_S
if coast is not None:
    env_cfg.events["reset_board"].params["coast_speed_range"] = (coast, coast)

env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=device)
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
policy = runner.get_inference_policy(device=device)

u = env.unwrapped
robot, board = u.scene["robot"], u.scene["board"]
feet = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
feet.resolve(u.scene)
target = u.reward_manager.get_term_cfg("feet_centred").params["target_xy"]
dt = u.step_dt

o = env.get_observations()
obs = o[0] if isinstance(o, tuple) else o
t, n = 0.0, 0
falls, timeouts = 0, 0
seen = {"pitch": [], "roll": [], "along": [], "across": [], "com": [], "speed": [], "feet": []}
print(f"shoves: {pushes}; coast {'as trained' if coast is None else f'{coast} m/s'}; deck top {1000 * skateboard.DECK_TOP_Z:.0f} mm")
print(f"{'t':>5} {'pitch':>6} {'roll':>5} {'z':>5} {'along':>6} {'across':>6} {'com':>5} {'speed':>6} {'feet':>4}  notes")
per_print = int(round(0.5 / dt))
while t < SECONDS:
    with torch.no_grad():
        act = policy(obs)
    o = env.step(act)
    obs = o[0]
    t += dt
    n += 1
    done = bool(o[2][0].item())
    timed_out = done and bool(u.termination_manager.time_outs[0].item())
    falls += done and not timed_out
    timeouts += timed_out
    pitch = math.degrees(mdp._trunk_forward_pitch(robot)[0].item())
    roll = math.degrees(mdp._trunk_roll(robot)[0].item())
    z_mm = 1000 * (robot.data.root_link_pos_w[0, 2] - board.data.root_link_pos_w[0, 2]).item()
    xy = mdp._feet_on_board_xy(u, feet, "board")[0]
    along_mm, across_mm = 1000 * (xy[0].item() - target[0]), 1000 * (xy[1].item() - target[1])
    com_mm = 1000 * (mdp._com_offset_from_feet(robot, feet)[0, 0].item() - COM_FORWARD_OFFSET)
    v_board = quat_apply_inverse(board.data.root_link_quat_w, board.data.root_link_lin_vel_w)[0, 0].item()
    on = int(round(2 * mdp.feet_grounded_reward(u, "feet_ground_contact")[0].item()))
    if not done:
        for k, v in zip(seen, (pitch, roll, along_mm, across_mm, com_mm, v_board, on)):
            seen[k].append(v)
    if n % per_print == 0 or done:
        notes = "FELL OFF" if done and not timed_out else ("time up, new episode" if timed_out else "")
        print(f"{t:5.1f} {pitch:6.1f} {roll:5.1f} {z_mm:5.0f} {along_mm:6.0f} {across_mm:6.0f} {com_mm:5.0f} {v_board:6.2f} {on:4d}  {notes}")

worst = lambda v: max((abs(x) for x in v), default=0.0)
both = sum(1 for f in seen["feet"] if f == 2) / max(len(seen["feet"]), 1)
print(f"\n{SECONDS:.0f} s: fell off {falls} times ({timeouts} episodes ran their full {skate.EPISODE_LENGTH_S:.0f} s). "
      f"Worst pitch {worst(seen['pitch']):.1f} deg, worst roll {worst(seen['roll']):.1f} deg; feet wandered at most "
      f"{worst(seen['along']):.0f} mm along and {worst(seen['across']):.0f} mm across the deck; CoM at most "
      f"{worst(seen['com']):.0f} mm from its spot; board speed up to {worst(seen['speed']):.2f} m/s; both feet on the deck "
      f"{100 * both:.0f}% of the time")
