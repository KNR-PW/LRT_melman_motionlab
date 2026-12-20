from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from melman.robot.floating_base import load_floating_model


class MelmanRenderer:

    def __init__(self, model_path: Path, width: int, height: int):
        self.model = load_floating_model(model_path)
        # The free joint occupies qpos[:7], followed by Melman's hinge angles.
        self.joint_names = [
            self.model.joint(int(j)).name
            for j in np.argsort(self.model.jnt_qposadr)
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        self.data = mujoco.MjData(self.model)
        self.width = width
        self.height = height
        self.model.vis.global_.offwidth = width
        self.model.vis.global_.offheight = height
        self.renderer = mujoco.Renderer(self.model, width=width, height=height)
        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = 0
        self.options.geomgroup[1] = 1
        self.set_camera()


    def render(
        self,
        q: np.ndarray,
        base_position: np.ndarray | None = None,
        base_quat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render joint angles with an optional world position and wxyz orientation."""
        if q.shape != (len(self.joint_names),):
            raise ValueError(f"Expected {len(self.joint_names)} joint angles, got {q.shape}")

        if not np.isfinite(q).all():
            raise ValueError("Joint angles must be finite")
        
        self.data.qpos[:7] = self.model.qpos0[:7]
        if base_position is not None:
            if base_position.shape != (3,) or not np.isfinite(base_position).all():
                raise ValueError("Expected three finite base coordinates")
            self.data.qpos[:3] = base_position
        if base_quat is not None:
            norm = np.linalg.norm(base_quat)
            if base_quat.shape != (4,) or not np.isfinite(norm) or norm < 1e-8:
                raise ValueError("Expected a finite nonzero wxyz quaternion")
            self.data.qpos[3:7] = base_quat / norm
        self.data.qpos[7:] = q
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)

        return self.renderer.render()


    def set_camera(self):
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = [0.0, 0.0, 0.28]
        self.camera.distance = 1.05
        self.camera.azimuth = 180.0
        self.camera.elevation = -8.0


    def frame_trajectory(self, positions: np.ndarray, quaternions: np.ndarray) -> None:
        """Keep a single front view covering the pelvis path, without following each step."""
        self.set_camera()
        data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, data)
        # Hip centers are fixed relative to the free base, even when the legs move.
        center = (data.body("Left_Hip").xpos + data.body("Right_Hip").xpos) / 2
        local = data.body("base_link").xmat.reshape(3, 3).T @ (center - data.body("base_link").xpos)
        pelvis = positions + Rotation.from_quat(quaternions, scalar_first=True).apply(local)
        lower = pelvis[:, :2].min(axis=0)
        upper = pelvis[:, :2].max(axis=0)
        self.camera.lookat[:2] = (lower + upper) / 2
        depth, lateral = (upper - lower) / 2
        tan_half_fov = np.tan(np.deg2rad(self.model.vis.global_.fovy) / 2) * self.width / self.height
        self.camera.distance += depth + lateral / tan_half_fov


    def close(self):
        self.renderer.close()
