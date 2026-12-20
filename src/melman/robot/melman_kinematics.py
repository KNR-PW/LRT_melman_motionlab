from pathlib import Path

import mujoco
import numpy as np


class MelmanKinematics:

    def __init__(self, mj_model_path: Path):
        self.mj_model_path = mj_model_path

        if mj_model_path.suffix.lower() != ".xml":
            raise ValueError("Model file must have an .xml extension")
        
        self.model = mujoco.MjModel.from_xml_path(str(mj_model_path))
        self.data = mujoco.MjData(self.model)


    def get_current_pos_xyz(self) -> np.ndarray:
        return self.data.xpos[:].copy()

    
    def get_body_position(self, name:str) -> np.ndarray:
        return self.data.body(name).xpos.copy()


    def get_body_orientation(self, name:str) -> np.ndarray:
        return self.data.body(name).xmat.copy()


    def get_dof_limit(self, name: str) -> np.ndarray:
        joint = self.model.joint(name)

        if not joint.limited.item():
            return np.array([-np.inf, np.inf])

        return joint.range.copy()


    def forward_kinematics(self, q: np.ndarray) -> None:
        if q.shape != (self.model.nq,):
            raise ValueError(f"Expected q shape ({self.model.nq},), got {q.shape}")

        self.data.qpos[:] = q

        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)


    def forward_kinematics_dof(self, name: str, q: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)

        return self.data.joint(name).xanchor.copy()


    def compute_com_jacobian(self) -> np.ndarray:
        """Jacobian of the whole robot CoM in the current FK frame."""
        jacobian = np.empty((3, self.model.nv))
        mujoco.mj_jacSubtreeCom(self.model, self.data, jacobian, self.model.body("base_link").id)
        return jacobian


    def compute_jacobian(self, body_name: str, position: np.ndarray) -> np.ndarray:
        body_id = self.model.body(body_name).id

        jacp = np.zeros((3, self.model.nv))

        mujoco.mj_jac(self.model, self.data, jacp, None, position, body_id)

        return jacp
