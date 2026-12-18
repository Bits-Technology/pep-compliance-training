"""Pep's skateboard — a placeholder, until the real one is printed.

Nobody has built the board yet, so it is described here in numbers rather than exported from
CAD: a flat deck on four free-spinning wheels with fixed axles (it rolls straight; there are no
trucks to lean into a turn). Change the numbers below and every task that uses the board
follows — the model is generated from them, and the tasks import the same constants.

Sized for the duck standing SIDEWAYS on it, as a skater does: the deck's long axis (the board's
x, the way it rolls) runs across the duck, under both feet. At HOME the soles are 54 mm long and
126 mm apart outside to outside, so the deck leaves 13 mm in front and behind and 37 mm at
either end.

The body frame sits on the TOP of the deck, in the middle: the board's z at rest on a flat
floor is DECK_TOP_Z, which is the "floor" for a duck standing on it.
"""

import math
import os

import mujoco

# ── The deck ──────────────────────────────────────────────────────────────────
# PEP_DECK_LENGTH_MM / PEP_DECK_WIDTH_MM try another size for one run (training and its
# evaluation must be given the same), without editing this file: what to print is still open.
DECK_LENGTH = float(os.environ.get("PEP_DECK_LENGTH_MM", "200")) / 1000.0   # along the roll axis (board x), metres
DECK_WIDTH = float(os.environ.get("PEP_DECK_WIDTH_MM", "80")) / 1000.0      # across it (board y)
DECK_THICKNESS = 0.005
DECK_MASS = 0.060       # a printed deck with its axle blocks, kg
# Grip of the deck top. A contact uses the larger of the two surfaces' frictions, so this is
# kept below the soles' own range and randomised per task.
DECK_FRICTION = 0.6

# ── The wheels ────────────────────────────────────────────────────────────────
WHEEL_RADIUS = 0.012
WHEEL_WIDTH = 0.010
WHEEL_MASS = 0.005
# The axles keep their distance from the deck's ends and edges when its size changes:
# 130 mm and 56 mm on the standard 200 × 80 deck.
WHEELBASE = DECK_LENGTH - 0.070     # front axle to rear axle
TRACK = DECK_WIDTH - 0.024          # between wheel centres on one axle; inside the deck's width
WHEEL_FRICTION = 0.8
# Gap between the top of a wheel and the underside of the deck.
WHEEL_CLEARANCE = 0.002
# Bearing drag (N·m of dry friction per wheel). Zero here; tasks randomise it.
WHEEL_FRICTIONLOSS = 0.0
# Rotor inertia added to each wheel joint: keeps a 5 g wheel under a 0.8 kg duck well
# conditioned for the solver. 2e-6 kg·m² is what a 14 g rim at the wheel's radius would have.
WHEEL_ARMATURE = 2.0e-6

# ── How the duck stands on it ─────────────────────────────────────────────────
# Angle from the duck's heading to the board's roll axis. 90: sideways, left foot leading.
# 0 would face the duck down the board, which wants a deck wider than it is long.
STANCE_YAW_DEG = float(os.environ.get("PEP_SKATE_STANCE_YAW_DEG", "90"))
STANCE_YAW = math.radians(STANCE_YAW_DEG)
# Middle of the two soles, and of the two foot sites, from the trunk root at HOME, in the
# duck's own frame (forward, left). Measured on the 15-joint model 2026-12-17: the soles span
# x −19…+35 mm and y ±22…±63 mm; the sites sit 7 mm behind the middle of the soles. The
# board's centre goes under SOLES_CENTRE.
SOLES_CENTRE = (0.0083, 0.0)
FOOT_SITES_CENTRE = (0.0013, 0.0)

# The scooter stance, for pushing: the duck faces down the board with its LEFT foot on the deck
# and its right foot on the floor beside it. The board's centre goes under the left sole (its
# middle is 42.4 mm to the duck's left at HOME), and the left leg is folded by the deck's
# height: these joint angles, solved numerically on the 15-joint model 2026-12-17 for the
# standard 31 mm deck (HOME is −0.4579, −0.0049, +0.4530 on the three).
SCOOTER_CENTRE = (SOLES_CENTRE[0], 0.0424)
SCOOTER_LEFT_LEG_FOLDED = {"left_hip_pitch": 0.1166, "left_knee": 1.0644, "left_ankle": 0.9478}

# Height of the deck top above the floor when the board stands on its wheels.
DECK_TOP_Z = 2.0 * WHEEL_RADIUS + WHEEL_CLEARANCE + DECK_THICKNESS

BOARD_MASS = DECK_MASS + 4.0 * WHEEL_MASS

WHEEL_JOINT_NAMES = ("wheel_front_left", "wheel_front_right", "wheel_rear_left", "wheel_rear_right")

assert TRACK + WHEEL_WIDTH <= DECK_WIDTH, "the wheels must stay under the deck"
assert WHEELBASE + 2.0 * WHEEL_RADIUS <= DECK_LENGTH, "the wheels must stay under the deck"


def skateboard_xml() -> str:
    """The board as MJCF, generated from the constants above."""
    hl, hw, ht = DECK_LENGTH / 2.0, DECK_WIDTH / 2.0, DECK_THICKNESS / 2.0
    axle_z = -(DECK_THICKNESS + WHEEL_CLEARANCE + WHEEL_RADIUS)
    # Solid-cylinder inertia about the axle (the wheel's local z) and across it.
    i_axle = 0.5 * WHEEL_MASS * WHEEL_RADIUS**2
    i_cross = WHEEL_MASS * (3.0 * WHEEL_RADIUS**2 + WHEEL_WIDTH**2) / 12.0
    # Box inertia of the deck about its own centre.
    ixx = DECK_MASS * (DECK_WIDTH**2 + DECK_THICKNESS**2) / 12.0
    iyy = DECK_MASS * (DECK_LENGTH**2 + DECK_THICKNESS**2) / 12.0
    izz = DECK_MASS * (DECK_LENGTH**2 + DECK_WIDTH**2) / 12.0

    wheels = []
    for name, sx, sy in zip(WHEEL_JOINT_NAMES, (1, 1, -1, -1), (1, -1, 1, -1)):
        # The wheel body is turned so its local z is the board's +y: the cylinder's axis and
        # the hinge are both that z, and a positive joint velocity rolls the board towards +x.
        wheels.append(f"""
            <body name="{name}" pos="{sx * WHEELBASE / 2.0} {sy * TRACK / 2.0} {axle_z}" quat="0.7071068 -0.7071068 0 0">
                <joint name="{name}" type="hinge" axis="0 0 1" damping="0" frictionloss="{WHEEL_FRICTIONLOSS}" armature="{WHEEL_ARMATURE}"/>
                <inertial pos="0 0 0" mass="{WHEEL_MASS}" diaginertia="{i_cross} {i_cross} {i_axle}"/>
                <geom name="{name}_tire" type="cylinder" size="{WHEEL_RADIUS} {WHEEL_WIDTH / 2.0}" rgba="0.95 0.85 0.2 1" friction="{WHEEL_FRICTION} 0.005 0.0001"/>
            </body>""")

    return f"""
<mujoco model="microduck_skateboard">
    <compiler angle="radian" autolimits="true"/>
    <worldbody>
        <body name="board" pos="0 0 {DECK_TOP_Z}">
            <freejoint name="board_free"/>
            <inertial pos="0 0 {-ht}" mass="{DECK_MASS}" diaginertia="{ixx} {iyy} {izz}"/>
            <geom name="deck" type="box" pos="0 0 {-ht}" size="{hl} {hw} {ht}" rgba="0.75 0.2 0.25 1" friction="{DECK_FRICTION} 0.005 0.0001"/>{"".join(wheels)}
        </body>
    </worldbody>
</mujoco>
"""


def get_skateboard_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_string(skateboard_xml())


def skateboard_entity_cfg():
    """The board as an mjlab entity: a free-rolling prop, like the ball, with no actuators.
    Each task places it at reset; the position here only matters before the first reset.

    A function, with its import inside, so that the twin's body server can read this module's
    numbers without loading mjlab."""
    from mjlab.entity import EntityCfg

    return EntityCfg(
        spec_fn=get_skateboard_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, DECK_TOP_Z)),
    )
