"""A microduck body in MuJoCo, served to the real `robotd` over TCP.

    uv run duck-body                      # one duck, a viewer
    uv run duck-body --ducks 4            # four, sharing one world and one window
    uv run duck-body --port 7801
    uv run duck-body --headless           # no window, for tests and for many ducks
    uv run duck-body --board              # with a skateboard parked beside the first duck

Then, on the daemon side:

    robotd --sim 127.0.0.1:7801

One duck per TCP port, from `--port` upwards, and one `mj_step` for all of them — so ducks share
a floor and can bump into each other, which is the difference between a room with four robots in
it and four robots on the same screen.

Everything above `duck_control::io::RobotIo` is the code that runs on a real robot — the 50 Hz loop,
the ONNX policies, safety, fall detection, odometry, kinematics, every IPC call. This process is the
only part that knows there is no robot.

**Why this repo.** It already owns the scenes, the BAM actuator models fitted to the real XL330s and
mjlab; serving a body to a daemon is the mirror of the sim2real it does today. The daemon-side half
lives in `microduck` because it implements an in-repo trait against an in-repo protocol.

## The protocol

Newline-delimited JSON over TCP, one request and one answer per line, `protocol` checked in the
handshake — the two halves live in two repositories, so "your simulator is old" and "your daemon is
old" must not be the same symptom. `duck_control::sim` is the other end and carries the reasoning
for TCP-not-a-unix-socket and JSON-not-a-packed-struct.

## Two mappings this side owns, on purpose

**Fifteen joints out here, fourteen in the model.** The daemon indexes joints as `JOINT_NAMES`,
which includes `mouth` at index 9; no alpha policy drives it and the walking model does not have it.
The daemon must not learn that, so this inserts and drops it. Where the knowledge about a model's
own shape lives is the whole reason the protocol carries the robot's units rather than MuJoCo's.

**Gravity, not just orientation.** The policy observes projected gravity in the trunk frame. MuJoCo
gives an orientation quaternion, so this does the rotation — the same arithmetic the IMU's SFLP
filter does on the robot, on the other side of the same wire.
"""
from __future__ import annotations

import argparse
import json
import socket
import socketserver
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck.robot import skateboard
from mjlab_microduck.sim.camera import FPS as CAMERA_FPS
from mjlab_microduck.sim.camera import Camera, FrameHandler, FrameServer
from mjlab_microduck.sim.tof import COLS, ROWS, Tof

PROTOCOL = 1

# What the policies were trained at, and what `scripts/infer_policy.py` sets. The scenes ship 0.002;
# with that script's decimation of 4 this is exactly the 50 Hz the daemon's control loop runs at.
# Not a performance knob: the BAM actuator fit, the contact solref and the joint armature are all
# tuned at this step, so 0.002 gives a duck whose legs reach the right angles and still cannot hold
# itself up.
TIMESTEP = 0.005

# Where `scripts/infer_policy.py` puts a duck before it starts: trunk this high, upright, every joint
# at the home pose. Not a keyframe — the keyframes are poses and this is a *placement*.
HOME_TRUNK_Z = 0.125

# `duck_ipc_proto::JOINT_NAMES`, which is protocol: every positional array on the wire is indexed by
# it. Duplicated here rather than shared, because the two repositories cannot share a constant — and
# checked against the model at startup, which is the next best thing.
JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
MOUTH_INDEX = JOINT_NAMES.index("mouth")

# `duck_control::DEFAULT_POSITION`, and `DEFAULT_POSE` in `infer_policy.py` with the mouth put back.
# The right leg is mirrored, not symmetric — worth reading rather than assuming.
HOME_POSE = (
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
)

SCENES = Path(__file__).resolve().parents[1] / "robot" / "microduck"
# `scene.xml`, not `scene_walk.xml`: the walking scene includes the model the RL work trains
# against, whose actuator default classes carry `contype="0" conaffinity="0"`, so the robot collides
# with nothing and sinks through a floor the scene really does contain.
DEFAULT_SCENE = SCENES / "scene.xml"
# The robot with no floor and no scenery — what extra ducks are attached from.
ROBOT_ONLY = SCENES / "robot_allcollisions.xml"

# Far enough apart not to touch at rest, close enough to be in one screenful.
SPACING = 0.5

# What the robot reports and nothing here simulates. Constants rather than omissions, so
# `robotctl health` shows a plausible robot instead of an alarming one.
NOMINAL_VOLTS = 7.4
NOMINAL_TEMP_C = 32.0


def duck_prefix(index: int) -> str:
    """`""` for the first duck — it is the scene's own — and `d1_`, `d2_` … for attached ones."""
    return "" if index == 0 else f"d{index}_"


# The skateboard's names in the world, and where it waits when nobody is on it (metres from the
# first duck's starting spot: ahead and to its right, clear of the other ducks' row).
BOARD_PREFIX = "skate_"
BOARD_PARKING = (0.35, -0.35)


def build_world(scene: Path, count: int, board: bool = False) -> mujoco.MjModel:
    """One model holding `count` ducks, so they share a floor and can bump into each other.

    The scene already contains one duck; the rest are attached to it under a name prefix, which is
    what `MjSpec` is for. Sharing a world rather than running N simulators is the whole point: two
    ducks in separate physics can be beside each other on a screen and never touch, and "beside each
    other" is what every social behaviour is about.
    """
    if count == 1 and not board:
        return mujoco.MjModel.from_xml_path(str(scene))

    spec = mujoco.MjSpec.from_file(str(scene))
    if board:
        frame = spec.worldbody.add_frame(pos=[BOARD_PARKING[0], BOARD_PARKING[1], 0.0])
        spec.attach(skateboard.get_skateboard_spec(), prefix=BOARD_PREFIX, frame=frame)
    for index in range(1, count):
        # A fresh child every time: `attach` renames the spec it is given, so reusing one gives the
        # third duck names like `d2_d1_left_hip_yaw` and a compile error about incompatible ids.
        robot = mujoco.MjSpec.from_file(str(ROBOT_ONLY))
        frame = spec.worldbody.add_frame(pos=[0.0, index * SPACING, 0.0])
        spec.attach(robot, prefix=duck_prefix(index), frame=frame)
    return spec.compile()


def pose_table(scene: Path, keyframe: str) -> tuple[dict[str, float] | None, float]:
    """A named pose from the scene's keyframes, as joint name → angle.

    Read from a single-duck model and applied by name, because attaching a robot does not bring the
    scene's keyframes with it — and a pose is a fact about the robot, not about how many of them are
    in the room.
    """
    if keyframe.upper() == "HOME":
        return None, HOME_TRUNK_Z
    model = mujoco.MjModel.from_xml_path(str(scene))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) for i in range(model.nkey)]
    if keyframe not in names:
        raise SystemExit(
            f"no keyframe {keyframe!r} in {scene.name}. It has: {', '.join(n for n in names if n)}"
        )
    qpos = model.key_qpos[names.index(keyframe)]
    table = {}
    for joint in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if name in JOINT_NAMES:
            table[name] = float(qpos[model.jnt_qposadr[joint]])
    # The keyframe's own trunk height, not the home one: a seated duck placed at standing height is
    # a duck hovering above the floor, which drops the moment anybody enables it.
    return table, float(qpos[2])


def gravity_in_trunk(quat: np.ndarray) -> np.ndarray:
    """World gravity in the trunk frame. Upright is `[0, 0, -1]`.

    What the policy actually observes, and it is here rather than in the daemon because the daemon's
    IMU delivers exactly this, already rotated, from the sensor's own filter.
    """
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return -rotation.reshape(3, 3).T[:, 2]


class World:
    """The physics, shared by every duck in it.

    One `mj_step` advances all of them, which is what makes a shove real rather than decorative. The
    lock is held only to copy numbers in or out, never across a step: a daemon asking for sensors
    must not wait on the solver, for the same reason a real bus read does not wait on a servo.
    """

    def __init__(self, scene: Path, count: int = 1, board: bool = False):
        self.model = build_world(scene, count, board)
        self.model.opt.timestep = TIMESTEP
        self.data = mujoco.MjData(self.model)
        self.lock = threading.Lock()
        self.bodies: list[Body] = []
        self.board: Board | None = Board(self) if board else None

    def step(self, times: int = 1) -> None:
        """Advance the world, taking the lock once for the whole batch.

        **Batched because the lock is the bottleneck, not the solver.** Four daemons at 50 Hz make
        400 requests a second, each of which wants this lock, and Python hands the GIL around
        between every one of them — so a physics loop taking and releasing it 200 times a second
        loses. Four steps at 5 ms is 20 ms of world, which is exactly one control tick, so nothing
        sees a sensor older than the tick it belongs to.
        """
        with self.lock:
            for _ in range(times):
                mujoco.mj_step(self.model, self.data)
                # A duck nobody has enabled yet is put back where it was. Physics is shared, so
                # it cannot simply not be stepped — and a hand steadying one robot while another
                # walks about is an ordinary thing for a room to contain.
                for body in self.bodies:
                    if not body.released:
                        body.restore()


class Body:
    """One duck's view of the world: its joints, its actuators, its trunk."""

    def __init__(self, world: World, index: int, limp: bool = False, kp: float = 200.0):
        self.world = world
        self.index = index
        self.prefix = duck_prefix(index)
        model = world.model

        def ident(kind, name):
            found = mujoco.mj_name2id(model, kind, self.prefix + name)
            if found < 0:
                raise SystemExit(f"the model has no {name!r} for duck {index}")
            return found

        # By name, never by index: an MJCF edit reorders silently.
        self.actuators = []
        self.to_wire = []
        for wire_index, name in enumerate(JOINT_NAMES):
            found = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.prefix + name)
            if found >= 0:
                self.actuators.append(found)
                self.to_wire.append(wire_index)
        if not self.actuators:
            raise SystemExit(f"no actuated joints for duck {index} (prefix {self.prefix!r})")

        self.qpos_adr = np.array(
            [model.jnt_qposadr[model.actuator_trnid[a, 0]] for a in self.actuators]
        )
        self.qvel_adr = np.array(
            [model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in self.actuators]
        )
        # The depth sensor, on the model's own `tof` site — so a head that turns takes it along,
        # which is what makes `robot.look` a way to scan a room.
        self.tof = Tof(model, ident(mujoco.mjtObj.mjOBJ_SITE, "tof"), seed=index)
        # Built only when this duck is one of `--cameras`: a renderer costs 12 ms a frame, which is
        # forty times what stepping four ducks' physics costs.
        self.camera: Camera | None = None
        self.trunk = int(model.jnt_qposadr[ident(mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")])
        self.trunk_dof = int(model.jnt_dofadr[ident(mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")])

        self.actuator_slice = np.array(self.actuators)
        self._gain = model.actuator_gainprm[self.actuator_slice, 0].copy()

        # **Held until the daemon takes it.** A biped at a static pose is not stable: holding the
        # home pose with position control alone puts this duck on the ground in under a second, at
        # any timestep, from any placement — `infer_policy.py` never does it, because it has the
        # policy balancing from step zero. `robotd` deliberately does not enable torque when it
        # starts, so the seconds before it would be spent falling over.
        self.released = limp
        self.torque_on = not limp
        self.kp = kp
        self.held = None

    # ── placement ─────────────────────────────────────────────────────────

    def place(self, pose: dict[str, float] | None, trunk_z: float, offset_y: float) -> None:
        data = self.world.data
        data.qpos[self.trunk + 0] = 0.0
        data.qpos[self.trunk + 1] = offset_y
        data.qpos[self.trunk + 2] = trunk_z
        data.qpos[self.trunk + 3 : self.trunk + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[self.trunk_dof : self.trunk_dof + 6] = 0.0
        for slot, wire_index in enumerate(self.to_wire):
            name = JOINT_NAMES[wire_index]
            value = HOME_POSE[wire_index] if pose is None else pose.get(name, HOME_POSE[wire_index])
            data.qpos[self.qpos_adr[slot]] = value
            data.qvel[self.qvel_adr[slot]] = 0.0
        data.ctrl[self.actuator_slice] = data.qpos[self.qpos_adr]
        self._apply_torque()
        self.remember()

    def remember(self) -> None:
        data = self.world.data
        self.held = (
            data.qpos[self.trunk : self.trunk + 7].copy(),
            data.qpos[self.qpos_adr].copy(),
        )

    def restore(self) -> None:
        """Put this duck back where it was, for the one that has not been enabled yet."""
        if self.held is None:
            return
        trunk, joints = self.held
        data = self.world.data
        data.qpos[self.trunk : self.trunk + 7] = trunk
        data.qpos[self.qpos_adr] = joints
        data.qvel[self.trunk_dof : self.trunk_dof + 6] = 0.0
        data.qvel[self.qvel_adr] = 0.0

    # ── what the daemon sees ──────────────────────────────────────────────

    def sensors(self) -> dict:
        data = self.world.data
        with self.world.lock:
            sim_time = float(data.time)
            positions = data.qpos[self.qpos_adr].copy()
            velocities = data.qvel[self.qvel_adr].copy()
            force = data.actuator_force[self.actuator_slice].copy()
            quat = data.qpos[self.trunk + 3 : self.trunk + 7].copy()
            gyro = data.qvel[self.trunk_dof + 3 : self.trunk_dof + 6].copy()
            trunk = [float(v) for v in data.qpos[self.trunk : self.trunk + 3]]
            trunk_z = trunk[2]

        wire_pos = [0.0] * len(JOINT_NAMES)
        wire_vel = [0.0] * len(JOINT_NAMES)
        wire_cur = [0.0] * len(JOINT_NAMES)
        for slot, wire_index in enumerate(self.to_wire):
            wire_pos[wire_index] = float(positions[slot])
            wire_vel[wire_index] = float(velocities[slot])
            # Not calibrated against a real servo: a stand-in with the right shape, so a consumer
            # watching load sees load. Amps from a simulated torque would be a fiction with a unit.
            wire_cur[wire_index] = abs(float(force[slot])) * 100.0

        return {
            "positions": wire_pos,
            "velocities": wire_vel,
            "currents_ma": wire_cur,
            # **Not part of the protocol, and deliberately extra.** No robot can measure how high its
            # own trunk is, and serde ignores these on the daemon side. They are here because a tool
            # asking "did it stand up?" has no other way to know — a duck sitting on its bottom with
            # a vertical trunk has gravity [0, 0, -1] too — and because a simulator whose seconds are
            # not seconds ruins a policy silently.
            "trunk_z": trunk_z,
            # Where this duck is in the room. No robot knows that either — it is here so a simulated
            # radio can decide who is close enough to hear whom, which is the one thing a real BLE
            # advertisement gets for free and a faked one has to be told.
            "trunk": trunk,
            "sim_time": sim_time,
            "imu": {
                "gyro": [float(v) for v in gyro],
                "gravity": [float(v) for v in gravity_in_trunk(quat)],
                "quat": [float(v) for v in quat],
            },
        }

    def slow_sensors(self) -> dict:
        return {"volts": NOMINAL_VOLTS, "temps_c": [NOMINAL_TEMP_C] * len(JOINT_NAMES)}

    def depth(self) -> dict:
        """One 8x8 depth frame, in the units `tofd` publishes.

        Sixty-four ray casts, so this is the most expensive thing here — asked for at the sensor's
        own 15 Hz rather than the control loop's 50, exactly as the hardware is.
        """
        with self.world.lock:
            distance_mm, status = self.tof.frame(self.world.data)
        return {"rows": ROWS, "cols": COLS, "distance_mm": distance_mm, "status": status}

    # ── what the daemon commands ──────────────────────────────────────────

    def set_targets(self, wire_targets: list[float]) -> None:
        if len(wire_targets) != len(JOINT_NAMES):
            raise ValueError(f"expected {len(JOINT_NAMES)} targets, got {len(wire_targets)}")
        with self.world.lock:
            for slot, wire_index in enumerate(self.to_wire):
                self.world.data.ctrl[self.actuators[slot]] = wire_targets[wire_index]

    def set_gain(self, kp: int) -> None:
        with self.world.lock:
            self.kp = float(kp)
            self._apply_torque()

    def set_torque(self, on: bool) -> None:
        with self.world.lock:
            self.torque_on = bool(on)
            if on:
                self.released = True
                # Torque arriving must not fling the robot at a stale target.
                self.world.data.ctrl[self.actuator_slice] = self.world.data.qpos[self.qpos_adr]
            self._apply_torque()

    def _apply_torque(self) -> None:
        """Torque off means limp, not frozen.

        Refusing to command a fallen robot only freezes it in the pose it fell in — which is why
        `RobotIo::set_gain` exists at all. Zero gain is the simulated equivalent of cutting power.
        The daemon's kp is a Dynamixel register value whose 200 is what BAM fitted the model's own
        gain to, so it is a ratio against 200 rather than a number in the same units.
        """
        scale = (self.kp / 200.0) if self.torque_on else 0.0
        model = self.world.model
        model.actuator_gainprm[self.actuator_slice, 0] = self._gain * scale
        model.actuator_biasprm[self.actuator_slice, 1] = -self._gain * scale


class Board:
    """The skateboard, and the hand that puts a duck on it.

    No duck here can climb onto a board, and no robot will either for a while: somebody lifts it
    on. `mount` is that somebody — it raises a standing duck by the height of the deck and slides
    the board in under its feet, sideways, exactly as the SkateStand task places it at reset
    (`reset_board_under_robot`), so a policy trained there meets the situation it was trained in.
    `push` is the same hand giving the board a shove along its roll axis, and `park` takes the
    board away again and sets the duck back on the floor.
    """

    # Air between the soles and the deck when the duck is set down on it.
    GAP = 0.001

    def __init__(self, world: World):
        self.world = world
        model = world.model
        free = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, BOARD_PREFIX + "board_free")
        if free < 0:
            raise SystemExit("the world has no skateboard in it")
        self.qpos = int(model.jnt_qposadr[free])
        self.dof = int(model.jnt_dofadr[free])
        wheels = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, BOARD_PREFIX + name)
            for name in skateboard.WHEEL_JOINT_NAMES
        ]
        self.wheel_dofs = np.array([model.jnt_dofadr[j] for j in wheels])
        self.parking = world.data.qpos[self.qpos : self.qpos + 7].copy()
        self.rider: Body | None = None
        # How far `mount` raised the rider, for `park` to set it down again.
        self.lift = 0.0

    def _yaw(self) -> float:
        w, x, y, z = self.world.data.qpos[self.qpos + 3 : self.qpos + 7]
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    def _roll_at(self, speed: float, yaw: float) -> None:
        """Board (and rider) moving at `speed` along the roll axis, wheels turning to match."""
        data = self.world.data
        velocity = [speed * np.cos(yaw), speed * np.sin(yaw)]
        data.qvel[self.dof : self.dof + 6] = 0.0
        data.qvel[self.dof : self.dof + 2] = velocity
        data.qvel[self.wheel_dofs] = speed / skateboard.WHEEL_RADIUS
        if self.rider is not None:
            trunk = self.rider.trunk_dof
            data.qvel[trunk : trunk + 2] = velocity

    def mount(self, body: Body, speed: float = 0.0) -> dict:
        data = self.world.data
        with self.world.lock:
            if self.rider is not None:
                raise ValueError("there is already a duck on the board; park it first")
            x, y, z = data.qpos[body.trunk : body.trunk + 3]
            w, qx, qy, qz = data.qpos[body.trunk + 3 : body.trunk + 7]
            up = 1.0 - 2.0 * (qx * qx + qy * qy)  # the trunk's z axis against the world's
            if z < 0.09 or up < 0.9:
                raise ValueError(
                    f"the duck is not standing (trunk {z * 1000:.0f} mm up, upright {up:.2f}); "
                    "a board goes under a standing duck"
                )
            yaw = float(np.arctan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
            cx, cy = skateboard.SOLES_CENTRE
            board_yaw = yaw + skateboard.STANCE_YAW
            data.qpos[body.trunk + 2] = z + skateboard.DECK_TOP_Z + self.GAP
            data.qpos[self.qpos : self.qpos + 7] = [
                x + np.cos(yaw) * cx - np.sin(yaw) * cy,
                y + np.sin(yaw) * cx + np.cos(yaw) * cy,
                skateboard.DECK_TOP_Z,
                np.cos(board_yaw / 2.0), 0.0, 0.0, np.sin(board_yaw / 2.0),
            ]
            self.rider = body
            self.lift = skateboard.DECK_TOP_Z
            self._roll_at(speed, board_yaw)
        return {"mounted": True, "speed": speed}

    def scooter(self, body: Body) -> dict:
        """Put a standing duck in the scooter stance, as the SkatePush task starts: its left leg
        folded by the deck's height and the board at rest under that foot, pointing the way the
        duck faces. The right foot stays on the floor, to push with. The hand bends the leg; a
        policy that does not hold the fold straightens it again and tips the duck off."""
        data, model = self.world.data, self.world.model
        with self.world.lock:
            if self.rider is not None:
                raise ValueError("there is already a duck on the board; park it first")
            x, y, z = data.qpos[body.trunk : body.trunk + 3]
            w, qx, qy, qz = data.qpos[body.trunk + 3 : body.trunk + 7]
            up = 1.0 - 2.0 * (qx * qx + qy * qy)
            if z < 0.09 or up < 0.9:
                raise ValueError(
                    f"the duck is not standing (trunk {z * 1000:.0f} mm up, upright {up:.2f}); "
                    "a board goes under a standing duck"
                )
            for name, angle in skateboard.SCOOTER_LEFT_LEG_FOLDED.items():
                joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, body.prefix + name)
                data.qpos[model.jnt_qposadr[joint]] = angle
                data.qvel[model.jnt_dofadr[joint]] = 0.0
            yaw = float(np.arctan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
            cx, cy = skateboard.SCOOTER_CENTRE
            data.qpos[self.qpos : self.qpos + 7] = [
                x + np.cos(yaw) * cx - np.sin(yaw) * cy,
                y + np.sin(yaw) * cx + np.cos(yaw) * cy,
                skateboard.DECK_TOP_Z,
                np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0),
            ]
            data.qvel[self.dof : self.dof + 6] = 0.0
            data.qvel[self.wheel_dofs] = 0.0
            self.rider = body
            self.lift = 0.0
        return {"mounted": True, "speed": 0.0}

    def push(self, speed: float) -> dict:
        """Add `speed` (m/s, signed) along the roll axis, to the board alone: a shove."""
        data = self.world.data
        with self.world.lock:
            yaw = self._yaw()
            data.qvel[self.dof + 0] += speed * np.cos(yaw)
            data.qvel[self.dof + 1] += speed * np.sin(yaw)
            data.qvel[self.wheel_dofs] += speed / skateboard.WHEEL_RADIUS
        return {"pushed": speed}

    def park(self) -> dict:
        data = self.world.data
        with self.world.lock:
            rider, self.rider = self.rider, None
            data.qpos[self.qpos : self.qpos + 7] = self.parking
            data.qvel[self.dof : self.dof + 6] = 0.0
            data.qvel[self.wheel_dofs] = 0.0
            if rider is not None:
                # Set down, not dropped: 31 mm is a long way for a 12 cm robot.
                data.qpos[rider.trunk + 2] -= self.lift
                data.qvel[rider.trunk_dof : rider.trunk_dof + 2] = 0.0
        return {"mounted": False}

    def state(self) -> dict:
        data = self.world.data
        with self.world.lock:
            position = [float(v) for v in data.qpos[self.qpos : self.qpos + 3]]
            yaw = self._yaw()
            vx, vy = data.qvel[self.dof : self.dof + 2]
        return {
            "mounted": self.rider is not None,
            "position": position,
            "yaw": yaw,
            # Signed, along the roll axis.
            "speed": float(vx * np.cos(yaw) + vy * np.sin(yaw)),
        }


class Handler(socketserver.StreamRequestHandler):
    """One duck's daemon. One connection at a time, which is the real relationship too."""

    def handle(self) -> None:
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        body: Body = self.server.body
        print(f"== duck {body.index}: daemon connected from {self.client_address}", flush=True)
        for raw in self.rfile:
            try:
                answer = self.dispatch(body, json.loads(raw))
            except Exception as error:  # a bad frame must not take the simulator down with it
                answer = {"error": str(error)}
            self.wfile.write((json.dumps(answer) + "\n").encode())
            self.wfile.flush()
        print(f"== duck {body.index}: daemon disconnected", flush=True)

    def dispatch(self, body: Body, request: dict) -> dict:
        op = request.get("op")
        if op == "hello":
            asked = request.get("protocol")
            if asked != PROTOCOL:
                raise ValueError(
                    f"the daemon speaks protocol {asked} and this simulator speaks {PROTOCOL}"
                )
            return {"protocol": PROTOCOL}
        if op == "read":
            return body.sensors()
        if op == "write":
            body.set_targets(request["targets"])
            return {}
        if op == "gain":
            body.set_gain(int(request["kp"]))
            return {}
        if op == "torque":
            body.set_torque(bool(request["on"]))
            return {}
        if op == "slow":
            return body.slow_sensors()
        if op == "tof":
            return body.depth()
        # **Not part of the daemon's protocol**: `robotd` never sends this. It is the hand in the
        # room — `scripts/duck-sim board …` in the microduck repo — on the same port because
        # that is the one address a duck in here has.
        if op == "board":
            board = body.world.board
            if board is None:
                raise ValueError("no skateboard in this world; start the body with --board")
            action = request.get("action", "state")
            if action == "mount":
                return board.mount(body, float(request.get("speed", 0.0)))
            if action == "scooter":
                return board.scooter(body)
            if action == "push":
                return board.push(float(request.get("speed", 0.0)))
            if action == "park":
                return board.park()
            if action == "state":
                return board.state()
            raise ValueError(f"unknown board action {action!r}: mount, scooter, push, park or state")
        raise ValueError(f"unknown op {op!r}")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


# ── the viewer's camera, without a mouse ─────────────────────────────────────
#
# The passive viewer opens on a free camera that only a mouse can move, and a duck that walks off
# or rolls over leaves the frame. `--view follow` locks the camera on the first duck's trunk at a
# distance, azimuth and elevation that keep a 12 cm robot filling the window, and the keyboard
# steers it from there: arrows orbit and tilt, Page Up/Down zoom. Home is the follow view, End is
# the viewer's own free camera — the overview it opened with, remembered before the follow took
# over — and each resets its view when pressed again; the same keys steer whichever is on, so the
# free camera is usable without a mouse too.
#
# **The viewer keeps its own bindings and gets them first**, so the keys here are the ones it
# leaves alone: every letter toggles a display flag (F is contact forces, which is what a
# "follow" key on F produced), the digits hide geometry groups, Left/Right step a paused
# simulation, Page Up selects a parent body, and Tab, Space, Backspace, [ ] and + - are taken
# too. Home, End, Up/Down and Page Down are free. GLFW key codes name physical keys, so the
# arrows are the arrows on any layout.

DEFAULT_VIEW = (0.7, 135.0, -20.0)
"""Metres from the trunk, degrees around it, degrees above it (negative looks down)."""

_KEY_LEFT, _KEY_RIGHT, _KEY_DOWN, _KEY_UP = 263, 262, 264, 265
_KEY_PAGE_UP, _KEY_PAGE_DOWN, _KEY_HOME, _KEY_END = 266, 267, 268, 269


def parse_view(spec: str | None) -> tuple[float, float, float] | None:
    """`follow`, `follow:<distance>,<azimuth>,<elevation>` (any trailing ones omitted keep their
    defaults), or `free` / nothing for the viewer's own camera."""
    if spec is None:
        return None
    spec = spec.strip()
    if spec in ("", "free"):
        return None
    head, _, rest = spec.partition(":")
    if head != "follow":
        raise SystemExit(f"--view {spec!r}: expected 'free', 'follow' or 'follow:<m>,<deg>,<deg>'")
    values = list(DEFAULT_VIEW)
    for index, word in enumerate(w for w in rest.split(",") if w.strip()):
        if index >= 3:
            raise SystemExit(f"--view {spec!r}: at most distance, azimuth, elevation")
        try:
            values[index] = float(word)
        except ValueError as error:
            raise SystemExit(f"--view {spec!r}: {word.strip()!r} is not a number") from error
    if values[0] <= 0:
        raise SystemExit(f"--view {spec!r}: the distance must be positive")
    return values[0], values[1], values[2]


class FollowCamera:
    """The viewer's camera, steered from the keyboard: locked on a body (Home), or the free
    overview the viewer opened with (End)."""

    def __init__(self, cam, body_id: int, view: tuple[float, float, float]):
        self.cam = cam
        self.body_id = body_id
        # Two views, each with its own numbers and its own reset point. The free one is what the
        # viewer chose before this took over: its look-at point and framing, kept so F gives back
        # exactly the picture there was.
        self.follow_home = view
        self.follow = list(view)
        self.free_home = (list(cam.lookat), cam.distance, cam.azimuth, cam.elevation)
        self.free = [cam.distance, cam.azimuth, cam.elevation]
        self.following = True
        self.apply()

    def apply(self) -> None:
        if self.following:
            self.cam.type = int(mujoco.mjtCamera.mjCAMERA_TRACKING)
            self.cam.trackbodyid = self.body_id
            distance, azimuth, elevation = self.follow
        else:
            self.cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
            self.cam.trackbodyid = -1
            self.cam.lookat[:] = self.free_home[0]
            distance, azimuth, elevation = self.free
        self.cam.distance = distance
        self.cam.azimuth = azimuth
        self.cam.elevation = max(-89.0, min(89.0, elevation))

    def key(self, keycode: int) -> None:
        view = self.follow if self.following else self.free
        if keycode == _KEY_LEFT:
            view[1] -= 10.0
        elif keycode == _KEY_RIGHT:
            view[1] += 10.0
        elif keycode == _KEY_UP:
            view[2] -= 5.0
        elif keycode == _KEY_DOWN:
            view[2] += 5.0
        elif keycode == _KEY_PAGE_UP:
            view[0] = max(0.1, view[0] / 1.2)
        elif keycode == _KEY_PAGE_DOWN:
            view[0] = min(20.0, view[0] * 1.2)
        elif keycode == _KEY_HOME:
            # Already following: back to where the follow view started.
            if self.following:
                self.follow = list(self.follow_home)
            self.following = True
        elif keycode == _KEY_END:
            # Already free: back to the overview as the viewer opened it.
            if not self.following:
                self.free = list(self.free_home[1:])
            self.following = False
        else:
            return
        self.apply()


def run(world: World, headless: bool, view: tuple[float, float, float] | None = None) -> None:
    """Step in real time.

    **Real time, not as fast as possible.** The daemon's loop is wall-clock and its health gate
    fails below 45 of 50 Hz, so a simulator running at its own pace does not merely look wrong — it
    makes every duck report unhealthy and the updater start rolling releases back.
    """
    viewer = None
    if not headless:
        try:
            import mujoco.viewer

            # The follow camera, once the viewer exists; the key callback is handed over before
            # that, so it looks it up each time rather than closing over it.
            follow: list[FollowCamera] = []

            def on_key(keycode: int) -> None:
                for camera in follow:
                    camera.key(keycode)

            # No side panels: this window is for watching ducks, and everything the panels would
            # drive belongs to the daemons.
            viewer = mujoco.viewer.launch_passive(
                world.model,
                world.data,
                show_left_ui=False,
                show_right_ui=False,
                key_callback=on_key,
            )
            if view is not None:
                trunk = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
                with viewer.lock():
                    follow.append(FollowCamera(viewer.cam, trunk, view))
        except Exception as error:
            print(f"== no viewer ({error}); running headless", flush=True)

    dt = world.model.opt.timestep
    # One control tick of world per pass: 20 ms, the same decimation `infer_policy.py` uses.
    batch = max(1, round(0.020 / dt))
    period = batch * dt
    # A frame every N passes, counted — not `data.time % 0.033`, which is float arithmetic on an
    # accumulating value and fires when it feels like it. 30 rather than 60: `viewer.sync()` copies
    # the scene on this thread, and with several ducks in it that is the difference between keeping
    # real time and not.
    passes_per_frame = max(1, round((1.0 / 30.0) / period))
    # The cameras, at their own rate — slower than the viewer and far slower than physics.
    eyes = [b for b in world.bodies if b.camera is not None]
    passes_per_eye = max(1, round((1.0 / CAMERA_FPS) / period))
    step = 0
    next_step = time.perf_counter()
    behind = 0
    try:
        while True:
            world.step(batch)
            if viewer is not None and not viewer.is_running():
                break
            next_step += period
            slack = next_step - time.perf_counter()
            # Only sleep when there is something worth sleeping for: `time.sleep` on a few
            # milliseconds overshoots by more than it waits.
            if slack > 0.002:
                time.sleep(slack)
            elif slack < -0.25:
                behind += 1
                print(
                    f"== behind real time by {-slack:.2f}s (x{behind}) — fewer ducks, or --headless",
                    flush=True,
                )
                next_step = time.perf_counter()
            step += 1
            if viewer is not None and step % passes_per_frame == 0:
                viewer.sync()
            if eyes and step % passes_per_eye == 0:
                for body in eyes:
                    if body.camera is not None:
                        body.camera.render(world)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--ducks", type=int, default=1, help="how many, sharing one world")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7801, help="the first duck's port; +1 each")
    parser.add_argument("--headless", action="store_true", help="no viewer window")
    parser.add_argument(
        "--view",
        default=None,
        help="the viewer's camera: 'free' (the default, mouse-driven) or 'follow' — locked on the "
        "first duck, optionally 'follow:<distance m>,<azimuth deg>,<elevation deg>'; arrows "
        "orbit and tilt, Page Up/Down zoom, Home is the follow view, End the free overview, "
        "and each resets its view when pressed again",
    )
    parser.add_argument(
        "--cameras",
        default="",
        help="which ducks render a head camera, by letter — `a`, `a,c`, or `all`. Opt in, because a "
        "rendered frame costs 12 ms and four cameras is most of a core; four ducks without them is "
        "nothing. Each becomes a frame port at --frame-port + its index",
    )
    parser.add_argument("--frame-port", type=int, default=7901, help="the first camera's port")
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument(
        "--limp",
        action="store_true",
        help="start with no torque, so a duck collapses where it stands — a robot found on the "
        "floor, which is what `robotd`'s seated-boot path is for",
    )
    parser.add_argument(
        "--board",
        action="store_true",
        help="put a skateboard in the world, parked beside the first duck. `{\"op\": \"board\", "
        "\"action\": \"mount\"}` on a duck's port slides it under that duck's feet",
    )
    parser.add_argument(
        "--keyframe",
        default="SIT",
        help="where to start. SIT is a duck folded on the floor, which is stable while it waits and "
        "which the standing policy rises from on its own. HOME is infer_policy.py's placement — "
        "home pose, trunk 0.125 m, upright — and STAND and FOLD are the scene's other poses",
    )
    args = parser.parse_args()

    if not args.scene.exists():
        raise SystemExit(
            f"no scene at {args.scene}. Available:\n  "
            + "\n  ".join(sorted(p.name for p in SCENES.glob("scene*.xml")))
        )
    if args.ducks < 1:
        raise SystemExit("--ducks needs at least one duck")

    world = World(args.scene, args.ducks, board=args.board)
    pose, trunk_z = pose_table(args.scene, args.keyframe)
    wanted = set()
    if args.cameras.strip() == "all":
        wanted = set(range(args.ducks))
    elif args.cameras.strip():
        wanted = {ord(c.strip()) - ord("a") for c in args.cameras.split(",") if c.strip()}
    servers = []
    for index in range(args.ducks):
        body = Body(world, index, limp=args.limp)
        body.place(pose, trunk_z, offset_y=index * SPACING)
        world.bodies.append(body)
        # Kinematics before anything can be asked for. `site_xpos` and `site_xmat` are unpopulated
        # until a forward pass has run — zero, not stale — and a ToF read that arrives first casts a
        # zero-length ray, which MuJoCo answers by aborting the process. Building a renderer takes
        # long enough that `tofd` won every time once cameras were switched on.
        mujoco.mj_forward(world.model, world.data)
        server = Server((args.host, args.port + index), Handler)
        server.body = body
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)

        if index in wanted:
            body.camera = Camera(world.model, f"{body.prefix}head_camera")
            frames = FrameServer((args.host, args.frame_port + index), FrameHandler)
            frames.camera = body.camera
            frames.fps = args.camera_fps
            threading.Thread(target=frames.serve_forever, daemon=True).start()
            servers.append(frames)

    print(f"== {args.scene.name}: {args.ducks} duck(s), starting at {args.keyframe}", flush=True)
    if args.board:
        print("==   a skateboard is parked beside duck 0", flush=True)
    for index in range(args.ducks):
        eye = f" · camera on {args.host}:{args.frame_port + index}" if index in wanted else ""
        print(f"==   duck {index}: robotd --sim {args.host}:{args.port + index}{eye}", flush=True)

    run(world, headless=args.headless, view=parse_view(args.view))


if __name__ == "__main__":
    main()
