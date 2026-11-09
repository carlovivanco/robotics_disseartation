"""ROS 2 node: runs the bolt-unscrewing policy on a simulated/real Franka (Gazebo here, same topics as TeamProject's sim_ros2).

  reads : /joint_states (fr3_joint1..7, fr3_finger_joint1/2), TF fr3_link0 -> fr3_hand_tcp, /bolt/joint_states (bolt_hinge [, bolt_slide])
  writes: /cartesian_impedance_example_controller/equilibrium_pose (PoseStamped, fr3_link0)  [consumed by ik_node.py]
          /gripper_position_controller/commands (Float64MultiArray, finger_joint1 target)
  run   : python sim_transfer/policy_node.py --ckpt ~/runs/dagger7/final.pt
Frames: the policy lives in the MuJoCo world (robot base at BASE_MJ); we add that offset to everything read from fr3_link0.
Unverified in Gazebo (see sim_transfer/README.md): TCP/eef offset, bolt hole position, thread pitch sign.
"""
import argparse
import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.path.dirname(__file__))
import policy_core as C

BASE_MJ = np.array([-0.56, 0.0, 0.912])  # fr3_link0 origin in the MuJoCo world
ARM = [f"fr3_joint{i}" for i in range(1, 8)]
PITCH = 0.012  # m per turn; slide = -PITCH * hinge / 2pi (unscrewing = negative hinge), clipped to [0, 0.03]


class PolicyNode(Node):
    def __init__(self, a):
        super().__init__("policy_node")
        self.pol = C.Policy(os.path.expanduser(a.ckpt))
        self.hole = np.array(a.hole) + BASE_MJ  # bolt at slide=0, MuJoCo world
        self.yaw = a.eef_yaw
        self.hinge0 = a.hinge_offset  # hinge reading at rest (Isaac's bolt settles ~0.36 rad off at start)
        self.q = self.qd = self.f = self.fd = self.bolt = None
        self.tf = Buffer(); TransformListener(self.tf, self)
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        self.create_subscription(JointState, "/bolt/joint_states", self.on_bolt, 10)
        self.pose = self.create_publisher(PoseStamped, "/cartesian_impedance_example_controller/equilibrium_pose", 10)
        self.grip = self.create_publisher(Float64MultiArray, "/gripper_position_controller/commands", 10)
        self.create_timer(1 / 20, self.tick)
        self.n = 0
        self._prev = None

    def on_js(self, m):
        g = lambda n, f: f[m.name.index(n)]
        if all(n in m.name for n in ARM + ["fr3_finger_joint1", "fr3_finger_joint2"]):
            self.q = np.array([g(n, m.position) for n in ARM])
            self.f = (g("fr3_finger_joint1", m.position), g("fr3_finger_joint2", m.position))
            if len(m.velocity) == len(m.name):
                self.qd = np.array([g(n, m.velocity) for n in ARM])
                self.fd = (g("fr3_finger_joint1", m.velocity), g("fr3_finger_joint2", m.velocity))
            else:  # Isaac publishes positions only: finite-difference velocity (shortcut: noisier than the simulator's own, fine for a smoke test)
                t = self.get_clock().now().nanoseconds * 1e-9
                if self._prev is not None and t - self._prev[0] > 1e-3:
                    dt = t - self._prev[0]
                    self.qd = (self.q - self._prev[1]) / dt
                    self.fd = ((self.f[0] - self._prev[2][0]) / dt, (self.f[1] - self._prev[2][1]) / dt)
                elif self.qd is None:
                    self.qd, self.fd = np.zeros(7), (0.0, 0.0)
                self._prev = (t, self.q, self.f)

    def on_bolt(self, m):
        d = dict(zip(m.name, m.position))
        if "bolt_hinge" in d:
            h = d["bolt_hinge"] - self.hinge0
            self.bolt = (h, d.get("bolt_slide", float(np.clip(-PITCH * h / (2 * np.pi), 0, 0.03))))

    def tick(self):
        if self.q is None or self.bolt is None:
            return
        try:
            t = self.tf.lookup_transform("fr3_link0", "fr3_hand_tcp", rclpy.time.Time())
        except Exception:
            return
        p, o = t.transform.translation, t.transform.rotation
        R = C.quat2mat(np.array([o.x, o.y, o.z, o.w]))
        Rz = np.array([[np.cos(self.yaw), -np.sin(self.yaw), 0], [np.sin(self.yaw), np.cos(self.yaw), 0], [0, 0, 1]])
        Re = R @ Rz  # robosuite eef frame = TCP frame turned by eef_yaw
        eef = np.array([p.x, p.y, p.z]) + BASE_MJ
        hinge, slide = self.bolt
        obs = C.build_obs(self.q, self.qd, eef, C.mat2quat(Re), self.f[0], self.f[1], self.fd[0], self.fd[1],
                          self.hole + [0, 0, slide], hinge)
        a = self.pol(obs)
        w = a[3:6] * C.ROT_STEP  # world-frame axis-angle delta, like the OSC controller
        th = np.linalg.norm(w)
        if th > 1e-9:
            k = w / th
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            Re = (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ Re
        Rt = Re @ Rz.T
        tgt = PoseStamped(); tgt.header.frame_id = "fr3_link0"; tgt.header.stamp = self.get_clock().now().to_msg()
        pt = np.array([p.x, p.y, p.z]) + a[:3] * C.POS_STEP
        tgt.pose.position.x, tgt.pose.position.y, tgt.pose.position.z = map(float, pt)
        q = C.mat2quat(Rt)
        tgt.pose.orientation.x, tgt.pose.orientation.y, tgt.pose.orientation.z, tgt.pose.orientation.w = map(float, q)
        self.pose.publish(tgt)
        self.grip.publish(Float64MultiArray(data=[0.0 if a[6] > 0 else 0.04]))  # robosuite: action > 0 closes
        self.n += 1
        if self.n % 20 == 0:
            self.get_logger().info(f"eef {np.round(eef, 3)} hinge {hinge:.2f} slide {slide * 1000:.1f} mm a {np.round(a, 2)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="~/runs/dagger7/final.pt")
    ap.add_argument("--hole", type=float, nargs=3, default=[0.69, 0.10, -0.062], help="bolt hole (slide=0) in fr3_link0 frame")
    ap.add_argument("--eef-yaw", dest="eef_yaw", type=float, default=0.0, help="rotation of robosuite eef frame about TCP z (calibrate)")
    ap.add_argument("--hinge-offset", dest="hinge_offset", type=float, default=0.0, help="subtract this from the bolt hinge reading")
    args, ros = ap.parse_known_args()
    rclpy.init(args=ros)
    rclpy.spin(PolicyNode(args))
