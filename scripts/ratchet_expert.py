"""Scripted ratchet expert for the bolt-unscrewing task (memoryless: action = f(state), so DAgger can query it anywhere).

Cycle: close on the handle -> turn the wrist clockwise (joint 7 up to Q_HIGH) -> open -> turn back counter-clockwise until the pads are
aligned with the square handle again (every pi/2) -> close. Needs privileged state (handle site, bolt yaw), fine in simulation.

Action layout (7): dx dy dz drx dry drz grip; pos 1.0 = 0.025 m/step, rot 1.0 = 0.012 rad/step, grip +1 closed.
Run `python scripts/ratchet_expert.py [episodes]` to roll it out from every start stage and print success/steps.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import robosuite.utils.transform_utils as TU

POS_STEP, ROT_STEP = 0.025, 0.012
REMOVE_SLIDE = float(os.environ.get("REMOVE_SLIDE", "0.012"))  # same switch as train_bc_rl: how far up the bolt must go
LIFT_SLIDE = float(os.environ.get("LIFT_SLIDE", "0"))  # > REMOVE_SLIDE: after the thread, pull the bolt up out of the hole while holding it
Q_HIGH = 2.4          # joint 7 at which a turn ends (limit is 2.897)
Q_CLOSE = 1.6         # below this the wrist is "low": re-close once aligned (return from Q_HIGH takes ~pi/2, ending near 0.8)
NEAR_XY, NEAR_Z = 0.010, 0.012
HOVER = 0.07
HOLD_W, OPEN_W = 0.035, 0.06   # finger width: closed on the handle / clear of it


def _wrap(x, period=np.pi / 2):
    return (x + period / 2) % period - period / 2


def _hand_yaw(q):
    return np.arctan2(*TU.quat2mat(q)[:2, 1][::-1])  # direction of the finger axis in the xy plane


def _bolt_yaw(q):
    R = TU.quat2mat(q)
    return np.arctan2(R[1, 0], R[0, 0])


def _pos(err, gain=0.6, cap=1.0):
    return np.clip(gain * err / POS_STEP, -cap, cap)


def expert_action(fe, o):
    """fe: FlatEnv (privileged access), o: its 128-D flat observation."""
    env = fe.env
    sid = fe._handle_sid if hasattr(fe, "_handle_sid") else env.sim.model.site_name2id(env.nuts[0].important_sites["handle"])
    fe._handle_sid = sid
    handle = env.sim.data.site_xpos[sid]
    eef, q7, width = o[35:38], o[6], o[46] - o[47]
    err = handle - eef
    slide, prog = fe._joints()  # prog = clockwise turn, rad
    a = np.zeros(7, np.float32)
    REMOVE_SLIDE, LIFT_SLIDE, pitch = env.removal_slide, env.lift_slide, env.pitch  # per episode (bolt size)
    lifting = LIFT_SLIDE > REMOVE_SLIDE
    # lift variant: start pulling while the gripper is still closed on the handle, just before the env drops the thread (at REMOVE - 0.5 mm):
    # releasing the thread with the gripper open drops the bolt back into the hole
    if (lifting and slide >= REMOVE_SLIDE - 0.001) or (not lifting and slide >= REMOVE_SLIDE + 0.0005 and prog >= REMOVE_SLIDE / pitch * 2 * np.pi + 0.35):
        a[6] = 1.0  # done / lifting: stay closed
        if lifting and slide < LIFT_SLIDE + 0.003:
            a[2] = 0.6  # up, gripper closed on the handle
        return a
    e = _wrap(_hand_yaw(o[38:42]) - _bolt_yaw(o[60:64]))  # pad misalignment with the handle faces
    near = np.linalg.norm(err[:2]) < NEAR_XY and abs(err[2]) < NEAR_Z
    holding = near and width < HOLD_W
    if not near and not (holding and np.linalg.norm(err[:2]) < 3 * NEAR_XY):  # approach with the gripper open
        a[6] = -1.0
        if width < OPEN_W - 0.02 and np.linalg.norm(err[:2]) > NEAR_XY:  # open before moving sideways
            return a
        tgt = err.copy()
        if np.linalg.norm(err[:2]) > NEAR_XY:
            tgt[2] += HOVER  # hover over the handle first
        a[:3] = _pos(tgt)
        if q7 < Q_CLOSE and abs(e) > 0.05:
            a[5] = -np.clip(0.5 * e / ROT_STEP, -1, 1)
        return a
    if holding and (q7 < Q_HIGH):  # turn clockwise, following the rising bolt
        a[:3] = _pos(err, 0.5, 0.3)
        a[5], a[6] = -1.0, 1.0
        return a
    if holding:  # end of the turn: let go
        a[6] = -1.0
        return a
    # near the handle, not holding: close once the wrist is low and the pads line up with the handle faces, else turn back CCW
    # (each quarter turn of the hand re-aligns the pads with the square handle; direction-only rule, no threshold chatter)
    a[:3] = _pos(err, 0.5, 0.3)
    if q7 < Q_CLOSE and abs(e) < 0.1:
        a[5] = -np.clip(0.5 * e / ROT_STEP, -1, 1) if abs(e) > 0.03 else 0.0
        a[6] = 1.0
        return a
    a[6] = -1.0
    if width > OPEN_W:
        a[5] = 1.0 if q7 > -2.0 else -1.0  # CCW normally; CW if the wrist is next to its lower limit
    return a


def rollout(stage, max_steps=2000, seed=None):
    import train_bc_rl as T
    fe = T.FlatEnv([float(i == stage) for i in range(4)], max_steps)
    o, _ = fe.reset()
    best, steps, t_grasp = 0.0, 0, 0
    for steps in range(1, max_steps + 1):
        o, r, _, trunc, info = fe.step(expert_action(fe, o))
        s, p = fe._joints()
        best = max(best, p)
        if fe.env._check_success() or trunc:
            break
    return dict(stage=stage, success=bool(fe.env._check_success()), steps=steps, progress=best, slide=s)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for stage in (0, 1, 2):
        rs = [rollout(stage, int(os.environ.get("EXPERT_STEPS", "2000"))) for _ in range(n)]
        print(f"stage {stage}: success {np.mean([r['success'] for r in rs]):.2f} steps {np.mean([r['steps'] for r in rs]):.0f} "
              f"progress {np.mean([r['progress'] for r in rs]):.2f} rad slide {np.mean([r['slide'] for r in rs])*1000:.1f} mm", flush=True)
