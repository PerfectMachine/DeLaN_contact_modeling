import sys
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.sim.env import Manipulator2DOFEnv


def run_visual_demo(mode: str = "contact", duration: float = 15.0):
    damping = 0.0 if mode == "free" else 0.8
    frictionloss = 0.0 if mode == "free" else 0.4

    env = Manipulator2DOFEnv(mode=mode, damping=damping, frictionloss=frictionloss)
    dt = env.model.opt.timestep

    kp = np.array([45.0, 30.0])
    kd = np.array([4.0, 2.5])

    state = env.reset(q0=np.array([0.0, 0.0]), dq0=np.array([0.0, 0.0]))
    steps = int(duration / dt)

    print(f"Запуск визуализации в режиме '{mode}'. Закройте окно для выхода.")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        # Выставляем удобный вид сбоку на плоскость движения XZ
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -10
        viewer.cam.distance = 2.0
        viewer.cam.lookat[:] = [0.25, 0.0, 0.45]

        for i in range(steps):
            if not viewer.is_running():
                break

            step_start = time.time()
            t = i * dt

            # Задаем размашистую синусоиду, чтобы робот гарантированно доставал до стенки (x = 0.65 м)
            q_des = np.array([
                0.6 * np.sin(1.5 * t),
                0.8 * np.cos(1.2 * t)
            ])
            dq_des = np.array([
                0.6 * 1.5 * np.cos(1.5 * t),
                -0.8 * 1.2 * np.sin(1.2 * t)
            ])

            tau_cmd = kp * (q_des - state["q"]) + kd * (dq_des - state["dq"])
            tau_cmd = np.clip(tau_cmd, -50.0, 50.0)

            state = env.step(tau_cmd)

            # Печатаем в консоль момент возникновения контакта
            if state["n_contacts"] > 0 and i % 100 == 0:
                print(f"t={t:.2f}s | Контакт! Момент реакции опоры: {np.round(state['tau_contact'], 2)}")

            if i % 8 == 0:
                viewer.sync()
                elapsed = time.time() - step_start
                if dt * 8 - elapsed > 0:
                    time.sleep(dt * 8 - elapsed)


if __name__ == "__main__":
    run_visual_demo(mode="contact", duration=20.0)
