import numpy as np
import pytest

from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.bolt_screwdriving_dissassembly import BoltScrewdrivingDisassembly


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_init_stage(stage):
    cfg = load_composite_controller_config(controller=None, robot="Panda")
    cfg["body_parts"]["right"].update({"type": "OSC_POSE", "control_delta": False, "input_ref_frame": "base"})
    probs = tuple(float(i == stage) for i in range(4))
    env = BoltScrewdrivingDisassembly(
        robots="Panda", controller_configs=cfg, has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, single_object_mode=2, nut_type="m5", init_mode="mixed", init_probs=probs,
    )
    env.reset()
    nut = env.nuts[0]
    handle = [g for g in nut.contact_geoms if "handle_geom" in g]
    grasped = env._check_grasp(gripper=env.robots[0].gripper, object_geoms=handle)
    slide = env.sim.data.get_joint_qpos(nut.joints[0])
    assert grasped == (stage >= 1)
    if stage >= 1:  # the grasp must survive the first policy steps, not just the reset
        hold = np.zeros(env.action_dim)
        hold[-1] = 1.0
        for _ in range(5):
            env.step(hold)
        assert env._check_grasp(gripper=env.robots[0].gripper, object_geoms=handle)
    assert (slide > 0.0005) == (stage >= 2)  # stage 2 samples 4-10 mm but the fingers settle it to ~3 mm
