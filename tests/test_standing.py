import numpy as np
import pytest

from melman.sim.simulation import Simulation
from melman.sim.simulation_model import SimulationModel
from melman.sim.standing import MODEL_PATH, standing_controller


@pytest.mark.parametrize("initial_speed", [0.0, -0.03, 0.03])
def test_free_standing_for_ten_seconds(initial_speed):
    scene = SimulationModel(MODEL_PATH)
    model = scene.model
    simulation = Simulation(scene)
    data = simulation.data
    controller = standing_controller(scene)
    target = simulation.reset()
    data.joint("root").qvel[0] = initial_speed
    ground = model.geom("ground").id
    feet = {model.body("Left_Foot").id: 0, model.body("Right_Foot").id: 1}
    trunk = data.body("Trunk")
    steps = round(10 / model.opt.timestep)
    loads = np.zeros((steps, 2))

    for step in range(steps):
        simulation.step(controller.compute(data, target))
        loads[step] = simulation.get_foot_contact_forces()
        assert trunk.xmat[8] > np.cos(np.deg2rad(3))
        assert trunk.xpos[2] > 0.43
        assert np.all(np.abs(data.ctrl) < model.actuator_ctrlrange[:, 1])
        for contact in data.contact:
            a, b = contact.geom
            if b == ground:
                a, b = b, a
            assert a == ground, "Unexpected self-contact"
            body = model.geom_bodyid[b]
            assert body in feet, "A body other than a foot touched the floor"

    assert data.time == pytest.approx(10)
    # At t=0 the soles just touch the plane, with no compression yet.
    assert np.all(loads[1:] > 1.0)
    weight = model.body_mass.sum() * -model.opt.gravity[2]
    assert loads[-round(1 / model.opt.timestep):].sum(axis=1).mean() == pytest.approx(weight, rel=0.01)
    assert np.max(np.abs(data.qvel)) < 0.001
    np.testing.assert_allclose(data.qpos[controller.qpos_indices], target, atol=0.01)
