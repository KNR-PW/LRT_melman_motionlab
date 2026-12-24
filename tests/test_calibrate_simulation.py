import csv
from dataclasses import replace

import numpy as np
import pytest

from melman.sim import calibrate_simulation as calibration
from melman.sim import motion_tracking
from melman.sim.simulation_model import SimulationModel, SimulationModelParams


def test_working_preset_does_not_change_raw_controls():
    params = SimulationModelParams()
    assert params.timestep == 0.001
    assert params.legs != params.arms
    assert calibration.RAW != params
    raw = SimulationModel(calibration.MODEL_PATH, calibration.RAW).model
    for field in ("armature", "damping", "frictionloss"):
        np.testing.assert_array_equal(getattr(raw, f"dof_{field}"), 0)
        assert getattr(params.legs, field) > 0
        assert getattr(params.arms, field) > 0


def test_reproducible_design_includes_controls_and_independent_sweeps():
    configs = calibration.configurations(64, 42)
    assert configs == calibration.configurations(64, 42)
    assert len(set(configs.values())) == len(configs) == 107
    raw = configs["raw_1000"]
    for field in ("armature", "damping", "frictionloss"):
        for group in ("arms", "legs"):
            prefix = f"{field}_{group}_"
            sweep = [params for name, params in configs.items() if name.startswith(prefix)]
            assert len(sweep) >= 6
            for params in sweep:
                dynamics = getattr(params, group)
                assert getattr(dynamics, field) > 0
                assert replace(params, **{group: replace(dynamics, **{field: None})}) == raw
    for name, params in configs.items():
        if name.startswith("combined_"):
            assert params.timestep == 0.001
            for dynamics in (params.legs, params.arms):
                assert min(dynamics.damping, dynamics.armature, dynamics.frictionloss) > 0


def test_score_rejects_failures_and_penalizes_ripple():
    row = dict(status="completed", position_rmse_deg=1., velocity_rmse_rad_s=0.1,
               saturation_percent=0., max_trunk_tilt_deg=1., peak_accel_rad_s2=20.,
               delta_error_2ms_rad_s=0.)
    score = calibration.screening_score
    assert score([row, row]) < score([row, dict(row, delta_error_2ms_rad_s=0.1)])
    assert np.isinf(score([row, dict(row, status="transition_fall")]))
    assert np.isinf(score([row]))


def test_short_calibration_writes_metrics_in_motor_order(tmp_path, monkeypatch):
    monkeypatch.setattr(motion_tracking, "STABILIZATION_TIME", 0.02)
    monkeypatch.setattr(motion_tracking, "TRANSITION_TIME", 0.1)
    params = calibration.NOMINAL
    scene = SimulationModel(calibration.MODEL_PATH, params)
    q = calibration.Simulation(scene).reset()
    np.savez(tmp_path / "short.npz", timestamps_ms=[0, 100], joint_names=scene.joint_names,
             q_ref=[q, q], valid=[True, True])
    rows = calibration.evaluate_configuration("trial", params, tmp_path, (("short", "arms"), ("short", "full")))
    assert [row["group"] for row in rows] == ["arms", "full"]
    assert np.isfinite(calibration.screening_score(rows))
    for row in rows:
        assert row["completion_percent"] == pytest.approx(100)
        assert row["reference_limit_percent"] == 0
        assert row["legs_armature"] == params.legs.armature
        assert row["arms_frictionloss"] == params.arms.frictionloss
    path = tmp_path / "trials.csv"
    calibration.save_rows(path, rows)
    with path.open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 2
