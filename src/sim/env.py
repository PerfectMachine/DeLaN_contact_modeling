import mujoco
import numpy as np
from pathlib import Path


class Manipulator2DOFEnv:
    def __init__(self, xml_path: str = None, mode: str = "free", damping: float = 0.0, frictionloss: float = 0.0):
        if xml_path is None:
            xml_path = str(Path(__file__).parent / "2dof.xml")
        
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.mode = mode

        self._configure_physics(mode, damping, frictionloss)

    def _configure_physics(self, mode: str, damping: float, frictionloss: float):
        # Ищем геометрию стенки, если она есть в 2dof.xml
        wall_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wall_geom")
        
        if mode == "free":
            if wall_geom_id != -1:
                self.model.geom_contype[wall_geom_id] = 0
                self.model.geom_conaffinity[wall_geom_id] = 0
                self.model.geom_rgba[wall_geom_id, 3] = 0.08
            self.model.dof_damping[:] = 0.0
            self.model.dof_frictionloss[:] = 0.0
        elif mode == "contact":
            if wall_geom_id != -1:
                self.model.geom_contype[wall_geom_id] = 1
                self.model.geom_conaffinity[wall_geom_id] = 1
                self.model.geom_rgba[wall_geom_id, 3] = 0.5
            self.model.dof_damping[:] = damping
            self.model.dof_frictionloss[:] = frictionloss
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'free' or 'contact'.")

    def reset(self, q0=None, dq0=None):
        mujoco.mj_resetData(self.model, self.data)
        if q0 is not None:
            self.data.qpos[:] = q0
        if dq0 is not None:
            self.data.qvel[:] = dq0
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def step(self, tau: np.ndarray):
        self.data.ctrl[:] = tau
        mujoco.mj_step(self.model, self.data)
        return self.get_state()

    def get_state(self):
        mujoco.mj_energyPos(self.model, self.data)
        mujoco.mj_energyVel(self.model, self.data)
        
        return {
            "q": self.data.qpos.copy(),
            "dq": self.data.qvel.copy(),
            "ddq": self.data.qacc.copy(),
            "tau": self.data.ctrl.copy(),
            "tau_bias": self.data.qfrc_bias.copy(),          # C(q, dq)*dq + g(q)
            "tau_passive": self.data.qfrc_passive.copy(),    # Силы трения
            "tau_contact": self.data.qfrc_constraint.copy(), # Контактные моменты
            "energy_pot": float(self.data.energy[0]),
            "energy_kin": float(self.data.energy[1]),
            "n_contacts": int(self.data.ncon),
        }
