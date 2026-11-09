"""Simulator-independent core to run a trained policy (train_bc_rl checkpoint) outside MuJoCo: only numpy + torch, no robosuite.

  Policy(ckpt)(obs128) -> action in [-1, 1]^7   (6D EEF delta + gripper, same convention as the MuJoCo env)
  build_obs(...)       -> the 128-D observation the MuJoCo env produces, from quantities any simulator/robot can provide

All frames are the MuJoCo (robosuite) WORLD frame: robot base at (-0.56, 0, 0.912), table top z = 0.82, bolt at about (0.13, 0.10, 0.85).
The caller converts from its own world (see policy_node.py). tests: sim_transfer/test_core.py (checks both functions against the real env).
"""
import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 128
NOISY = list(range(28, 35)) + list(range(91, 98))  # joint acceleration (+ its proprio copy): zeroed by the normalisation, like in training
POS_STEP, ROT_STEP = 0.025, 0.012  # m and rad per unit action
SITE_FROM_EEF = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)  # eef_quat_site = eef_quat * Rz(-90 deg), verified on the env


def quat2mat(q):  # xyzw
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat2quat(R):  # xyzw, w >= 0 not enforced: robosuite does not either, the policy sees whatever the env gives (sign flips only matter for q ~ -q)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    return q if q[3] >= 0 else -q  # robosuite's mat2quat returns w >= 0 (verified on 128k training frames)


def align_err(o):
    """Same as train_bc_rl.align_err: hand-vs-handle misalignment (rad, wrapped to +-pi/4) from the observation."""
    x, y, z, w = (o[..., 38 + i] for i in range(4))
    hand = np.arctan2(1 - 2 * (x * x + z * z), 2 * (x * y - z * w))
    x, y, z, w = (o[..., 60 + i] for i in range(4))
    bolt = np.arctan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))
    return (hand - bolt + np.pi / 4) % (np.pi / 2) - np.pi / 4


def build_obs(q, qd, eef_pos, eef_quat, f1, f2, f1d, f2d, bolt_pos, bolt_hinge, qdd=None):
    """q, qd: 7 arm joints (rad, rad/s); eef_pos/eef_quat(xyzw): hand pose in the MuJoCo world; f1, f2, f1d, f2d: position/velocity of the two finger
    joints, both positive when opening (0 closed .. 0.04 open; they are not exactly equal under load); bolt_pos: bolt body position in the MuJoCo world; bolt_hinge: the bolt's thread
    angle (rad, negative = unscrewing); qdd: joint accelerations (finite difference of qd; zeros if None).
    Quaternion conventions of the env (checked on the training data): eef_quat has x >= 0; the relative ones w >= 0; the bolt's is
    (0, 0, sin(h/2), cos(h/2)) of the hinge angle h WITHOUT sign normalisation (w < 0 in 41% of the frames: it encodes the turn count mod 2 turns)."""
    q, qd, eef_pos, eef_quat = (np.asarray(v, float) for v in (q, qd, eef_pos, eef_quat))
    eef_quat = eef_quat if eef_quat[0] >= 0 else -eef_quat
    bolt_pos = np.asarray(bolt_pos, float)
    bolt_quat = np.array([0.0, 0.0, np.sin(bolt_hinge / 2), np.cos(bolt_hinge / 2)])
    qdd = np.zeros(7) if qdd is None else np.asarray(qdd, float)
    Re, Rb = quat2mat(eef_quat), quat2mat(bolt_quat)
    site = mat2quat(Re @ SITE_FROM_EEF)
    prop = np.concatenate([q, np.cos(q), np.sin(q), qd, qdd, eef_pos, eef_quat, site, [f1, -f2], [f1d, -f2d]])  # 50
    obj = np.concatenate([Re.T @ (bolt_pos - eef_pos), mat2quat(Re.T @ Rb), bolt_pos, bolt_quat])  # 14: bolt in the eef frame, then in the world
    return np.concatenate([prop, obj, prop, obj]).astype(np.float32)  # env layout: [prop, obj, prop copy, obj copy]


def feat(o):
    return np.concatenate([o, align_err(o)[..., None]], -1).astype(np.float32)


class Policy:
    def __init__(self, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.om, self.os = ck["om"].numpy(), ck["os"].numpy()
        sd = {k[4:]: v for k, v in ck["actor"].items() if k.startswith("net.")}
        w = [sd[k] for k in sorted(sd) if k.endswith("weight") and sd[k].ndim == 2]  # the three Linear layers
        dims = [w[0].shape[1], w[0].shape[0], w[1].shape[0], w[2].shape[0]]
        self.net = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.LayerNorm(dims[1]), nn.ReLU(), nn.Dropout(0.0),
                                 nn.Linear(dims[1], dims[2]), nn.LayerNorm(dims[2]), nn.ReLU(), nn.Dropout(0.0), nn.Linear(dims[2], dims[3]))
        self.net.load_state_dict(sd)
        self.net.eval().to(device)
        self.am, self.as_ = ck["am"].numpy(), ck["as_"].numpy()
        self.device = device

    def norm(self, o):
        if len(self.om) == len(o) + 1:  # trained with the alignment feature
            o = feat(o)
        z = np.clip((o - self.om) / np.maximum(self.os, 1e-2), -5, 5).astype(np.float32)
        z[..., NOISY] = 0.0
        return z

    def __call__(self, o):
        with torch.no_grad():
            raw = self.net(torch.tensor(self.norm(o), device=self.device)[None])[0].cpu().numpy() * self.as_ + self.am
        return np.clip(raw, -1, 1).astype(np.float32)
