import sys
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.sim.env import Manipulator2DOFEnv


def generate_multisine_trajectory(duration: float, dt: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, dt)
    num_harmonics = 4
    
    q_des = np.zeros((len(t), 2))
    dq_des = np.zeros((len(t), 2))
    
    for j in range(2):
        freqs = rng.uniform(0.3, 2.2, size=num_harmonics)
        amps = rng.uniform(0.15, 0.45, size=num_harmonics) / np.arange(1, num_harmonics + 1)
        phases = rng.uniform(0, 2 * np.pi, size=num_harmonics)
        
        for f, a, p in zip(freqs, amps, phases):
            w = 2 * np.pi * f
            q_des[:, j] += a * np.sin(w * t + p)
            dq_des[:, j] += a * w * np.cos(w * t + p)
            
    return t, q_des, dq_des


def collect_dataset(mode: str = "free", num_episodes: int = 25, duration: float = 8.0, render: bool = False):
    damping = 0.0 if mode == "free" else 0.8
    frictionloss = 0.0 if mode == "free" else 0.4
    
    env = Manipulator2DOFEnv(mode=mode, damping=damping, frictionloss=frictionloss)
    dt = env.model.opt.timestep
    
    kp = np.array([45.0, 30.0])
    kd = np.array([4.0, 2.5])
    
    dataset = {k: [] for k in ["q", "dq", "ddq", "tau", "tau_passive", "tau_contact", "energy_pot", "energy_kin"]}
    viewer = mujoco.viewer.launch_passive(env.model, env.data) if render else None
    
    try:
        for ep in range(num_episodes):
            t, q_des, dq_des = generate_multisine_trajectory(duration, dt, seed=100 + ep)
            state = env.reset(q0=q_des[0], dq0=dq_des[0])
            
            for i in range(len(t)):
                if viewer is not None and not viewer.is_running():
                    return
                
                step_start = time.time()
                tau_cmd = kp * (q_des[i] - state["q"]) + kd * (dq_des[i] - state["dq"])
                tau_cmd = np.clip(tau_cmd, -50.0, 50.0)
                
                env.data.ctrl[:] = tau_cmd
                mujoco.mj_forward(env.model, env.data)
                current_state = env.get_state()
                
                for key in dataset:
                    dataset[key].append(current_state[key])
                
                state = env.step(tau_cmd)
                
                if viewer is not None and i % 8 == 0:
                    viewer.sync()
                    elapsed = time.time() - step_start
                    if dt * 8 - elapsed > 0:
                        time.sleep(dt * 8 - elapsed)
                        
            print(f"[{mode.upper()}] Episode {ep + 1}/{num_episodes} collected.")
    finally:
        if viewer is not None:
            viewer.close()

    out_dir = ROOT_DIR / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"dataset_{mode}.npz"
    
    np_dataset = {k: np.array(v, dtype=np.float32) for k, v in dataset.items()}
    np.savez_compressed(out_path, **np_dataset)
    print(f"Saved {len(np_dataset['q'])} samples to {out_path}")


if __name__ == "__main__":
    # Сначала прогоним с визуализацией 2 эпизода контакта, чтобы убедиться, что 2dof.xml работает корректно
    collect_dataset(mode="free", num_episodes=25, duration=8.0, render=False)
    collect_dataset(mode="contact", num_episodes=25, duration=8.0, render=False)
