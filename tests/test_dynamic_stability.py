import copy
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from melman.robot.floating_base import load_floating_model
from melman.stability.analyze_trajectory import analyze_trajectory, main, print_dynamic_summary
from melman.stability.dynamic_stability import (
    analyze_dynamic_stability, compute_centroidal_momentum, compute_derivative, compute_dynamic_stability_margin,
    compute_generalized_velocities, compute_ground_reaction_force, compute_zmp,
)


@pytest.fixture(scope="module")
def model():
    return load_floating_model(Path(__file__).resolve().parents[1] / "assets/melman/melman_raw.xml")


@pytest.fixture
def standing(model):
    n = 21
    return dict(timestamps_ms=np.arange(n) * 40, valid=np.ones(n, bool),
                joint_names=np.array([model.joint(i).name for i in range(1, model.njnt)]),
                q_ref=np.zeros((n, model.nq - 7)), base_position=np.tile([0., 0., -0.005935], (n, 1)),
                base_quat=np.tile([2., 0., 0., 0.], (n, 1)), foot_contact=np.ones((n, 2), bool))


@pytest.mark.parametrize("window", [3, 5, 7, 9, 11])
def test_local_derivative_irregular_time_and_edges(window):
    times = np.arange(21)**2 * 1.21
    t = times / 1000
    values = np.column_stack((t**2, 4*t + 1, -3*t**2 + t))
    slope = compute_derivative(values, times, window)
    r = window // 2
    assert np.isnan(slope[:r]).all() and np.isnan(slope[-r:]).all()
    expected = np.column_stack((2*t, np.full_like(t, 4), 1-6*t))
    np.testing.assert_allclose(slope[r:-r], expected[r:-r], atol=1e-11)


@pytest.mark.parametrize("window", [True, 1, 2, 4, 5.0, -3])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="Window"):
        compute_derivative(np.zeros(7), np.arange(7), window)


@pytest.mark.parametrize("ticks", [[0, 0, 2], [0, 2, 1], [0, np.nan, 2], [1]])
def test_invalid_time(ticks):
    with pytest.raises(ValueError, match="timestamps"):
        compute_derivative(np.zeros(3), np.array(ticks))


def test_nonuniform_quaternion_rotation_and_hinge_velocity(model):
    t = np.array([0., .02, .07, .11, .13])
    q = np.tile(model.qpos0, (len(t), 1))
    q[:, 0], q[:, 7] = t*t, -3*t
    # Rotate about local Z at 2 rad/s. Negating a quaternion leaves its pose unchanged.
    q[:, 3:7] = np.column_stack((np.cos(t), 0*t, 0*t, np.sin(t)))
    q[::2, 3:7] *= -2
    v = compute_generalized_velocities(model, q, 1000*t, np.ones(len(t), bool))
    np.testing.assert_allclose(v[1:-1, 0], 2*t[1:-1])
    np.testing.assert_allclose(v[1:-1, 5], 2.)
    np.testing.assert_allclose(v[1:-1, 6], -3.)
    assert np.isnan(v[[0, -1]]).all()


@pytest.mark.parametrize("axis,acceleration", [(0, 0.), (0, 2.), (1, -2.)])
def test_translation_and_static_limit(model, standing, axis, acceleration):
    t = standing["timestamps_ms"] / 1000
    standing["base_position"][:, axis] += .2*t + .5*acceleration*t**2
    before = standing["base_quat"].copy()
    r = analyze_trajectory(model, standing, dynamic=True)
    ok = r["dynamic_assessable"]
    np.testing.assert_array_equal(np.flatnonzero(ok), np.arange(3, 18))
    np.testing.assert_array_equal(standing["base_quat"], before)
    np.testing.assert_allclose(r["com_velocity"][ok, axis], .2 + acceleration*t[ok])
    np.testing.assert_allclose(r["angular_momentum"][ok], 0, atol=1e-12)
    np.testing.assert_allclose(r["required_ground_force"][ok, 2], 9.81*r["robot_mass"])
    expected = r["com"][ok, :2].copy()
    expected[:, axis] -= r["com"][ok, 2]*acceleration/9.81
    np.testing.assert_allclose(r["zmp"][ok], expected, atol=1e-12)
    np.testing.assert_allclose(r["zmp_lipm"][ok], expected, atol=1e-12)
    if acceleration == 0:
        np.testing.assert_allclose(r["dynamic_margin"][ok], r["stability_margin"][ok], atol=1e-12)


def test_rest_and_invalid_hole(model, standing):
    standing["valid"][10] = False
    standing["q_ref"][10] = np.nan
    r = analyze_trajectory(model, standing, dynamic=True)
    np.testing.assert_array_equal(np.flatnonzero(r["dynamic_assessable"]), [3, 4, 5, 6, 14, 15, 16, 17])
    assert np.isnan(r["com_acceleration"][7:14]).all()
    assert np.all(r["dynamic_status"][7:14] == "INVALID")
    assert np.all(r["dynamic_status"][3:7] == "INSIDE")
    np.testing.assert_allclose(r["zmp"][3:7], r["com"][3:7, :2])


def test_centroidal_momentum_against_sum_of_link_momenta(model):
    rng = np.random.default_rng(42)
    data = mujoco.MjData(model)
    data.qpos[:] = rng.normal(0, .25, model.nq)
    mujoco.mj_normalizeQuat(model, data.qpos)
    data.qvel[:] = rng.normal(size=model.nv)
    mujoco.mj_forward(model, data)
    velocity, momentum = compute_centroidal_momentum(model, data.qpos[None], data.qvel[None])
    center = np.average(data.xipos, axis=0, weights=model.body_mass)
    linear, angular = np.zeros(3), np.zeros(3)
    for i in np.flatnonzero(model.body_mass):
        jac, rot = np.empty((2, 3, model.nv))
        mujoco.mj_jacBodyCom(model, data, jac, rot, i)
        p = model.body_mass[i] * (jac @ data.qvel)
        basis = data.ximat[i].reshape(3, 3)
        inertia = basis @ np.diag(model.body_inertia[i]) @ basis.T
        linear += p
        angular += inertia @ (rot @ data.qvel) + np.cross(data.xipos[i] - center, p)
    np.testing.assert_allclose(velocity[0], linear / model.body_mass.sum(), atol=1e-12)
    np.testing.assert_allclose(momentum[0], angular, atol=1e-12)


def test_rate_and_force_signs_from_moment_balance():
    com = np.tile([0.3, -0.1, 0.4], (3, 1))
    force = np.array([[0., 0., 40.], [0., 0., 40.], [6., -4., 50.]])
    rate = np.array([[2., 0., 0.], [0., 1., 0.], [2., -3., 1.]])
    xy = compute_zmp(com, force, rate, 0)
    point = np.column_stack((xy, np.zeros(3)))
    np.testing.assert_allclose(np.cross(point - com, force)[:, :2], rate[:, :2], atol=1e-12)


def test_free_fall_and_low_force(model):
    a = np.tile(model.opt.gravity, (4, 1))
    force = compute_ground_reaction_force(model, a)
    np.testing.assert_allclose(force, 0)
    force[:, 2] = [-1., 0., 1., 1.01]
    xy = compute_zmp(np.zeros((4, 3)), force, np.zeros((4, 3)), 1.)
    assert np.isnan(xy[:3]).all() and np.isfinite(xy[3]).all()


def test_flight_and_transition_excluded_without_hiding_forces(model, standing):
    standing["foot_contact"][6:15] = False
    standing["base_position"][6:15, 2] += .1
    r = analyze_trajectory(model, standing, dynamic=True)
    assert np.all(r["dynamic_status"][6:15] == "FLIGHT")
    assert np.isnan(r["zmp"][6:15]).all()
    assert np.all(r["dynamic_status"][3:6] == "TRANSITION")
    assert np.all(r["dynamic_status"][15:18] == "TRANSITION")
    assert not r["dynamic_assessable"].any()
    # A hovering trajectory is inconsistent with free fall. The force exposes this.
    assert r["required_ground_force"][10, 2] == pytest.approx(9.81 * r["robot_mass"])
    assert r["flight_force_error"][10] == pytest.approx(9.81 * r["robot_mass"])
    assert np.isnan(r["flight_force_error"][6])


def test_ballistic_flight_has_zero_residual(model, standing, capsys):
    t = (standing["timestamps_ms"] - 400) / 1000
    standing["base_position"][:, 2] += 1 - 4.905*t**2
    standing["foot_contact"][:] = False
    result = analyze_trajectory(model, standing, dynamic=True)
    ok = result["flight_assessable"]
    assert ok.sum() == 15
    assert np.isnan(result["zmp"]).all()
    np.testing.assert_allclose(result["flight_force_error"][ok], 0, atol=1e-11)
    np.testing.assert_allclose(result["flight_moment_error"][ok], 0, atol=1e-11)
    print_dynamic_summary(result)
    assert "Free flight, 15" in capsys.readouterr().out


def test_negative_required_force_on_support(model, standing):
    t = (standing["timestamps_ms"] - 400) / 1000
    standing["base_position"][:, 2] -= 6*t**2
    r = analyze_trajectory(model, standing, dynamic=True)
    assert r["dynamic_status"][10] == "INVALID_FORCE"
    assert np.isnan(r["zmp"][10]).all()
    assert r["dynamic_status"][5] == "EXCESSIVE_PENETRATION"


def test_polygon_sign_and_degenerate_contacts():
    polygon = np.tile([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], (4, 1, 1))
    zmp = np.array([[.25, .6], [1.1, .6], [0., 0.], [0., 0.]])
    margins = compute_dynamic_stability_margin(zmp, polygon, np.array([4, 4, 2, 4]), np.array([True, True, True, False]))
    np.testing.assert_allclose(margins, [.25, -.1, np.nan, np.nan])


def test_short_sequence_and_static_compatibility(model, standing, capsys):
    static = analyze_trajectory(model, standing)
    dynamic = analyze_trajectory(model, standing, dynamic=True, window_length=25)
    for key in static:
        np.testing.assert_array_equal(static[key], dynamic[key])
    assert "zmp" not in static
    print_dynamic_summary(dynamic)
    assert "No reliable ZMP" in capsys.readouterr().out


def test_bad_model_and_metadata(model, standing):
    static = analyze_trajectory(model, standing)
    with pytest.raises(ValueError, match="timestamps"):
        analyze_dynamic_stability(model, standing, dict(static, timestamps_ms=standing["timestamps_ms"] + 1))
    with pytest.raises(ValueError, match="ratio"):
        analyze_dynamic_stability(model, standing, static, min_force_ratio=-1)
    broken = copy.copy(model)
    broken.body_inertia[model.body("Trunk").id, 0] = 100
    with pytest.raises(ValueError, match="Trunk"):
        analyze_dynamic_stability(broken, standing, static)


def test_dynamic_cli_separate_archive(tmp_path, standing, monkeypatch, capsys):
    path = tmp_path / "pose.npz"
    np.savez(path, **standing)
    args = ["analyze_trajectory", str(path), "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    main()
    args.extend(["--dynamic", "--window-length", "7"])
    main()
    folder = tmp_path / tmp_path.name
    assert (folder / "pose_geometric_5mm.npz").exists()
    with np.load(folder / "pose_geometric_5mm_dynamic_w7.npz", allow_pickle=False) as report:
        assert report["window_length"] == 7
        assert report["dynamic_assessable"].sum() == 13
        assert report["zmp"].shape == (21, 2)
    output = capsys.readouterr().out
    assert "ZMP inside: 13" in output
    output.encode("cp1250")
