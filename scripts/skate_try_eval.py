"""Headless check of a SkateMount or SkatePush checkpoint: sixteen ducks, twenty seconds, and
a few lines on what they did. No viewer.

    uv run python scripts/skate_try_eval.py <task id> <model_N.pt>

For SkateStand use scripts/skate_eval.py, which says more. Shoves are as in training (none to
the board in these tasks; the trunk's gentle ones stay). Set the same PEP_DECK_* variables the
run was trained with.

What it prints: how episodes ended; how much of the time one foot and both feet were on the
deck; for the mount, how long the ducks took to get both feet up; and for the push, the board's
speed against the speed asked for, with a foot on the deck.
"""
import sys
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab_microduck.tasks import mdp

task, ckpt = sys.argv[1], sys.argv[2]
device = "cuda:0" if torch.cuda.is_available() else "cpu"
DUCKS, SECONDS = 16, 20.0

env_cfg = load_env_cfg(task, play=True)
agent_cfg = load_rl_cfg(task)
env_cfg.scene.num_envs = DUCKS
if "push_robot" in env_cfg.events:
    env_cfg.events["push_robot"].interval_range_s = (3.0, 6.0)
env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=device)
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
policy = runner.get_inference_policy(device=device)

u = env.unwrapped
pushing = "board_speed_track" in u.reward_manager.active_terms
axis = u.reward_manager.get_term_cfg("board_speed_track").params["command_axis"] if pushing else 0
dt = u.step_dt
o = env.get_observations()
obs = o[0] if isinstance(o, tuple) else o

ends = {n: 0 for n in u.termination_manager.active_terms}
one = both = steps = 0
age = torch.zeros(DUCKS, device=device)             # seconds into the current episode
up_at = torch.full((DUCKS,), -1.0, device=device)   # when both feet first got on the deck
mount_times, never_up = [], 0
asked, got, riding_steps = [], [], 0
t = 0.0
while t < SECONDS:
    with torch.no_grad():
        act = policy(obs)
    o = env.step(act)
    obs = o[0]
    t += dt
    age += dt
    done = o[2].bool()
    for n in ends:
        ends[n] += int(u.termination_manager.get_term(n).sum())
    feet = (2 * mdp.feet_grounded_reward(u, "feet_ground_contact")).round()
    live = ~done
    one += int(((feet >= 1) & live).sum()); both += int(((feet >= 2) & live).sum()); steps += int(live.sum())
    newly = (feet >= 2) & (up_at < 0) & live
    up_at[newly] = age[newly]
    if pushing:
        cmd = u.command_manager.get_command("twist")[:, axis]
        speed = mdp._board_speed(u)
        on = (feet >= 1) & live & (cmd > 0.05)
        asked += cmd[on].tolist(); got += speed[on].tolist(); riding_steps += int(on.sum())
    for i in done.nonzero().flatten().tolist():
        if up_at[i] >= 0: mount_times.append(up_at[i].item())
        else: never_up += 1
        age[i] = 0.0; up_at[i] = -1.0

mean = lambda v: sum(v) / max(len(v), 1)
total = sum(ends.values())
print(f"{task}: {DUCKS} ducks, {SECONDS:.0f} s each")
print("episodes ended: " + ", ".join(f"{n} {c}" for n, c in ends.items() if c) + f" (of {total})")
print(f"a foot on the deck {100 * one / max(steps, 1):.0f}% of the time, both feet {100 * both / max(steps, 1):.0f}%")
if mount_times or never_up:
    print(f"both feet got onto the deck in {len(mount_times)} of {len(mount_times) + never_up} finished episodes, "
          f"after {mean(mount_times):.1f} s on average")
if pushing:
    close = sum(1 for a, g in zip(asked, got) if abs(a - g) < 0.1)
    print(f"with a foot on the deck and a speed asked for: asked {mean(asked):.2f} m/s on average, the board did "
          f"{mean(got):+.2f} m/s; within 0.1 m/s of the ask {100 * close / max(len(asked), 1):.0f}% of that time")
