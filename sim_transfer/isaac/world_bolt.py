"""Bolt-unscrewing variant (policy test). UNTESTED (written without running Isaac Sim; ~/isaacsim 6.0.1 is installed on this machine, not yet tried). Derived from TeamProject sim_isaac/world.py.
Adds the table at robosuite height, a hinged bolt (publishes /bolt/joint_states bolt_hinge) and puts the robot base at z=0.912.
Run policy with sim_transfer/policy_node.py (same topics; needs ik_node.py from TeamProject sim_ros2).

Original doc: Isaac Sim replacement for Gazebo + ros2_control: same scene as sim_ros2/world.sdf, same ROS topics.

Run through sim_isaac/demo.launch.py (needs the URDF it writes), or by hand:
  ~/isaacsim/python.sh sim_isaac/world.py --urdf /tmp/fr3_isaac/fr3.urdf [--headless]

Topics in : /arm_position_controller/commands, /gripper_position_controller/commands (Float64MultiArray)
Topics out: /joint_states, /camera/color/image_raw, /camera/depth/image_raw
"""
import argparse
import os
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True)
ap.add_argument("--headless", action="store_true", default=bool(os.environ.get("DEMO_HEADLESS")))
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless, "renderer": "RaytracedLighting"})  # path tracing is too heavy for 6 GB

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils

app_utils.enable_extension("isaacsim.ros2.bridge")
app_utils.enable_extension("omni.scene.optimizer.core")
app_utils.enable_extension("isaacsim.robot.schema")
simulation_app.update()

import omni.graph.core as og
import omni.usd
import rclpy
import usdrt.Sdf
from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

HERE = os.path.dirname(os.path.abspath(__file__))
BOLT_X = 0.34 + float(os.environ.get("BOLT_DX", "0"))  # bolt hole x in the gz world; BOLT_DX < 0 brings it closer to the arm (pass the same shift to policy_node --hole)
ROBOT_X, ROBOT_Z = -0.35, 0.912  # MuJoCo world shifted +0.21 in x (see sim_transfer/README.md)
ARM = [f"fr3_joint{i}" for i in range(1, 8)]
FINGERS = ["fr3_finger_joint1", "fr3_finger_joint2"]

# tools from sim_ros2/world.sdf: name -> (x, y, yaw, [(box centre xyz, box size xyz, rgb)]); z = table top 0.2
TOOLS = {}


def box(stage, path, centre, size, rgb, collide=True, material=None):
    c = UsdGeom.Cube.Define(stage, path)
    c.GetSizeAttr().Set(1.0)
    x = UsdGeom.Xformable(c)
    x.AddTranslateOp().Set(Gf.Vec3d(*centre))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    c.GetDisplayColorAttr().Set([Gf.Vec3f(*rgb)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        if material:
            UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    return c


def build_scene(stage):
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3000)
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(500)
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    mat = UsdShade.Material.Define(stage, "/World/Looks/grip")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(1.5), pm.CreateDynamicFrictionAttr(1.5)

    box(stage, "/World/ground", (0, 0, -0.05), (10, 10, 0.1), (0.7, 0.7, 0.7))
    box(stage, "/World/table", (0.1, 0, 0.41), (0.8, 1.2, 0.82), (0.45, 0.3, 0.2))
    # bolt hole at gz-world (0.34, 0.10, 0.85); head = shank + handle bar, free to turn about z (handle size is a guess)
    box(stage, "/World/bolt_base", (BOLT_X, 0.10, 0.82), (0.03, 0.03, 0.06), (0.4, 0.4, 0.4))
    head = UsdGeom.Xform.Define(stage, "/World/bolt")
    UsdGeom.Xformable(head).AddTranslateOp().Set(Gf.Vec3d(BOLT_X, 0.10, 0.87))
    UsdPhysics.RigidBodyAPI.Apply(head.GetPrim())
    UsdPhysics.MassAPI.Apply(head.GetPrim()).CreateMassAttr(0.05)
    box(stage, "/World/bolt/shank", (0, 0, 0), (0.005, 0.005, 0.04), (0.7, 0.7, 0.75))
    box(stage, "/World/bolt/handle", (0, 0, 0.025), (0.012, 0.045, 0.012), (0.7, 0.7, 0.75), material=mat)
    j = UsdPhysics.RevoluteJoint.Define(stage, "/World/bolt_hinge")
    j.CreateBody0Rel().SetTargets([Sdf.Path("/World/bolt_base")]); j.CreateBody1Rel().SetTargets([Sdf.Path("/World/bolt")])
    j.CreateAxisAttr("Z")
    j.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.05)); j.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0)); j.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    # the bolt base is a free body by default: make it static, and damp the hinge like the Gazebo joint (damping 0.002, friction 0.0005)
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/World/bolt_base")).CreateKinematicEnabledAttr(True)
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    drive.CreateTypeAttr("force"); drive.CreateStiffnessAttr(0.0); drive.CreateDampingAttr(0.002)


def add_robot(stage):
    cfg = URDFImporterConfig(
        urdf_path=args.urdf, usd_path=os.path.join(os.path.dirname(args.urdf), "usd"), fix_base=True,
        joint_target_type="position", joint_drive_type="force",
        override_joint_stiffness={"fr3_joint.*": 4000.0, "fr3_finger.*": 2000.0},
        override_joint_damping={"fr3_joint.*": 400.0, "fr3_finger.*": 40.0})
    usd = URDFImporter(cfg).import_urdf()
    stage_utils.add_reference_to_stage(usd, "/World/fr3")
    r = UsdGeom.Xformable(stage.GetPrimAtPath("/World/fr3"))
    r.ClearXformOpOrder()
    r.AddTranslateOp().Set(Gf.Vec3d(ROBOT_X, 0, ROBOT_Z))


def add_camera(stage):
    # Gazebo camera: looks along +X, rpy (0, 0.7, pi) at (0.5, 0, 0.85). USD camera looks along -Z, up +Y.
    cy, sy, cp, sp = np.cos(np.pi), np.sin(np.pi), np.cos(0.7), np.sin(0.7)
    R_gz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    R = R_gz @ np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])  # columns: usd right, up, back in the gz frame
    cam = UsdGeom.Camera.Define(stage, "/World/camera")
    m = Gf.Matrix4d(1.0)
    m.SetRotateOnly(Gf.Matrix3d(*R.T.flatten().tolist()))  # Gf is row-vector convention
    m.SetTranslateOnly(Gf.Vec3d(0.5, 0, 0.85))
    UsdGeom.Xformable(cam).AddTransformOp().Set(m)
    aperture = 20.955
    cam.GetHorizontalApertureAttr().Set(aperture)
    cam.GetVerticalApertureAttr().Set(aperture * 480 / 640)
    cam.GetFocalLengthAttr().Set(aperture / 2 / np.tan(1.0472 / 2))  # fx = 554.256 px at 640x480
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 10))

    keys = og.Controller.Keys
    g, *_ = og.Controller.edit(
        {"graph_path": "/ROS_Camera", "evaluator_name": "push",
         "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND},
        {keys.CREATE_NODES: [("OnTick", "omni.graph.action.OnTick"),
                             ("rp", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                             ("rgb", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                             ("depth", "isaacsim.ros2.bridge.ROS2CameraHelper")],
         keys.CONNECT: [("OnTick.outputs:tick", "rp.inputs:execIn"),
                        ("rp.outputs:execOut", "rgb.inputs:execIn"), ("rp.outputs:execOut", "depth.inputs:execIn"),
                        ("rp.outputs:renderProductPath", "rgb.inputs:renderProductPath"),
                        ("rp.outputs:renderProductPath", "depth.inputs:renderProductPath")],
         keys.SET_VALUES: [("rp.inputs:cameraPrim", [usdrt.Sdf.Path("/World/camera")]),
                           ("rp.inputs:width", 640), ("rp.inputs:height", 480),
                           ("rgb.inputs:topicName", "/camera/color/image_raw"), ("rgb.inputs:type", "rgb"),
                           ("rgb.inputs:frameId", "camera"),
                           ("depth.inputs:topicName", "/camera/depth/image_raw"), ("depth.inputs:type", "depth"),
                           ("depth.inputs:frameId", "camera")]})
    og.Controller.evaluate_sync(g)


class Bridge(Node):
    def __init__(self, robot):
        super().__init__("isaac_bridge")
        self.robot = robot
        self.bolt = RigidPrim('/World/bolt', reset_xform_op_properties=True)
        self.hinge, self.last = 0.0, 0.0
        self.bolt_pub = self.create_publisher(JointState, '/bolt/joint_states', 10)
        self.names = list(robot.dof_names)
        self.target = None  # filled with the current positions on the first tick
        self.create_subscription(Float64MultiArray, "/arm_position_controller/commands", self.on_arm, 10)
        self.create_subscription(Float64MultiArray, "/gripper_position_controller/commands", self.on_gripper, 10)
        self.pub = self.create_publisher(JointState, "/joint_states", 10)

    def _set(self, joints, values):
        if self.target is not None:
            for j, v in zip(joints, values):
                self.target[self.names.index(j)] = v

    def on_arm(self, msg):
        self._set(ARM, msg.data)

    def on_gripper(self, msg):
        self._set(FINGERS, [msg.data[0]] * 2)  # the URDF <mimic> is not honoured: drive both fingers

    def tick(self):
        q = np.asarray(self.robot.get_dof_positions().numpy()).reshape(-1)
        if self.target is None:
            self.target = q.copy()
        self.robot.set_dof_position_targets(self.target.reshape(1, -1))
        js = JointState(name=self.names, position=q.tolist())
        js.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(js)
        _, o = self.bolt.get_world_poses()
        w, x, y, z = np.asarray(o.numpy()).reshape(-1)
        yaw = 2 * np.arctan2(z, w)  # rotation about z only
        self.hinge += (yaw - self.last + np.pi) % (2 * np.pi) - np.pi  # unwrap: many turns
        self.last = yaw
        self.bolt_pub.publish(JointState(name=['bolt_hinge'], position=[float(self.hinge)]))


stage_utils.set_stage_units(meters_per_unit=1.0)
stage = omni.usd.get_context().get_stage()
build_scene(stage)
add_robot(stage)
add_camera(stage)
SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
simulation_app.update()

CONTACTS = {}
if os.environ.get("DIAG_CONTACTS"):  # diagnosis: which bodies touch the bolt / its base (printed every ~3 s of sim time)
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools, PhysxSchema
    for path in ("/World/bolt", "/World/bolt_base", "/World/table"):
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.0)

    def _on_contact(headers, data):
        for h in headers:
            pair = (str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1)))
            CONTACTS[pair] = CONTACTS.get(pair, 0) + 1
    _contact_sub = get_physx_simulation_interface().subscribe_contact_report_events(_on_contact)

rclpy.init()
app_utils.play()
simulation_app.update()
bridge = Bridge(Articulation("/World/fr3"))
_t_print = time.time()
while simulation_app.is_running():
    simulation_app.update()
    rclpy.spin_once(bridge, timeout_sec=0.0)
    bridge.tick()
    if CONTACTS and (time.time() - _t_print) > 3.0:
        print("CONTACTS", {f"{a.split('/')[-1]}<->{b.split('/')[-1]}": n for (a, b), n in sorted(CONTACTS.items(), key=lambda kv: -kv[1])[:8]}, flush=True)
        CONTACTS.clear(); _t_print = time.time()
bridge.destroy_node()
simulation_app.close()
