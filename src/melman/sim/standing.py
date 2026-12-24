"""Hold a fixed standing pose with torque PD on a free-floating Melman."""

import argparse
import time
from pathlib import Path

import numpy as np

from melman.control.pd_controller import PDController
from melman.sim.simulation import Simulation
from melman.sim.simulation_model import SimulationModel


MODEL_PATH = Path(__file__).resolve().parents[3] / "assets/melman/melman_raw.xml"

# Symmetric gains keyed by joint name without L/R.
# Values are (Kp, Kd) in Nm/rad and Nm s/rad.
GAINS = {
    "Tz": (15, 0.08),
    "Tx": (70, 0.16),
    "Ty": (70, 0.16),
    "Sy": (70, 0.16),
    "Fy": (70, 0.10),
    "Fx": (25, 0.035),
    "Ay": (6, 0.08),
    "Ax": (6, 0.08),
    "FAy": (3, 0.04),
}


def standing_controller(scene: SimulationModel) -> PDController:
    kp, kd = np.array([GAINS[name[1:]] for name in scene.joint_names]).T
    return PDController(scene.model, kp, kd)


def run_standing(simulation: Simulation, duration: float, viewer=None) -> None:
    controller = standing_controller(simulation.scene)
    target = simulation.reset()
    data = simulation.data
    dt = simulation.model.opt.timestep
    start = time.perf_counter()
    peak_torque = 0.0
    peak_tilt = 0.0
    trunk = data.body("Trunk")
    for step in range(round(duration / dt)):
        simulation.step(controller.compute(data, target))
        peak_torque = max(peak_torque, np.abs(data.ctrl).max())
        peak_tilt = max(peak_tilt, np.arccos(np.clip(trunk.xmat[8], -1, 1)))
        if viewer is not None and step % max(1, round(1 / (60 * dt))) == 0:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(max(0.0, start + data.time - time.perf_counter()))

    left, right = simulation.get_foot_contact_forces()
    print(f"Final foot loads: left {left:.2f} N, right {right:.2f} N")
    print(f"Simulated {data.time:.3f} s, peak trunk tilt {np.degrees(peak_tilt):.3f} deg, peak torque {peak_torque:.3f} Nm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=10.0, help="Simulation time in seconds")
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    scene = SimulationModel(MODEL_PATH)
    if not np.isfinite(args.duration) or args.duration < scene.model.opt.timestep:
        parser.error("Duration must cover at least one simulation step")
    simulation = Simulation(scene)
    if args.visualize:
        from mujoco.viewer import launch_passive

        with launch_passive(scene.model, simulation.data, show_left_ui=False, show_right_ui=False) as viewer:
            viewer.cam.lookat[:] = [0, 0, 0.27]
            viewer.cam.distance = 1.15
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -12
            run_standing(simulation, args.duration, viewer)
    else:
        run_standing(simulation, args.duration)


if __name__ == "__main__":
    main()
