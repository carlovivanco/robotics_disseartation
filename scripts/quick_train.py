import sys, time; sys.path.insert(0, "/home/carlo/Desktop/Robotics/Thesis/robotics_disseartation/scripts")
import numpy as np, torch
import export_sim_video as e
from robosuite.environments.manipulation.bolt_screwdriving_dissassembly import BoltScrewdrivingDisassembly
from robosuite.wrappers import GymWrapper
from stable_baselines3 import TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

def cfg():
    c = e.controller_config()
    # 0.03 m/step (0.6 m/s) instead of 0.1: gentler contact with the bolt. Rotation keeps 0.1 rad/step.
    c["body_parts"]["right"]["output_max"] = [0.03] * 3 + [0.1] * 3
    c["body_parts"]["right"]["output_min"] = [-0.03] * 3 + [-0.1] * 3
    return c

def mk():
    def _i():
        env = BoltScrewdrivingDisassembly(robots="Panda", gripper_types="default", env_configuration="opposed",
            controller_configs=cfg(), has_renderer=False, has_offscreen_renderer=False,
            control_freq=20, horizon=2000, use_object_obs=True, use_camera_obs=False, reward_shaping=True,
            single_object_mode=2, nut_type="m5", init_mode="mixed")
        return Monitor(GymWrapper(env))
    return _i

class Log(BaseCallback):
    def __init__(s): super().__init__(); s.t0 = time.time()
    def _on_step(s):
        if s.n_calls % 1250 == 0:
            m = [i["episode"]["r"] for i in s.locals["infos"] if "episode" in i]
            print(f"t={s.num_timesteps} elapsed={time.time()-s.t0:.0f}s ep_rew_recent={np.mean(m) if m else float('nan'):.1f}", flush=True)
        if s.n_calls % 6250 == 0:  # every 100k steps with 16 envs; model and VecNormalize stats must go together
            s.model.save("ckpt_td3"); s.model.get_vec_normalize_env().save("ckpt_vecnorm.pkl")
        return True

if __name__ == "__main__":
    steps = int(sys.argv[1])
    venv = VecNormalize(SubprocVecEnv([mk() for _ in range(16)]), norm_obs=True, norm_reward=True, clip_obs=10.)
    m = TD3("MlpPolicy", venv, verbose=0, policy_kwargs=dict(net_arch=dict(pi=[512,256], qf=[512,256]), activation_fn=torch.nn.ReLU),
            learning_rate=1.5546e-4, buffer_size=1_000_000, batch_size=512, tau=0.01417, gamma=0.99,
            train_freq=(2,"step"), gradient_steps=32, learning_starts=10_000,
            action_noise=NormalActionNoise(np.zeros(7), 0.15*np.ones(7)), device="cuda")
    m.learn(steps, callback=Log())
    m.save("quick_td3_fixed"); venv.save("quick_vecnorm_fixed.pkl")
    print("done")
