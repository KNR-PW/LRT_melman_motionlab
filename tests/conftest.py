from pathlib import Path

import pytest

from melman.robot.melman_kinematics import MelmanKinematics
from melman.pose.skeleton.melman_mapping import melman_tpose
from melman.retargeting.retargeting_cost import RetargetingCost


@pytest.fixture
def kinematics() -> MelmanKinematics:
    model_path = Path(__file__).resolve().parents[1] / "assets/melman/melman_raw.xml"
    if not model_path.is_file():
        pytest.fail("Missing generated Melman model. Run uv run python src/melman/robot/build_mj_model.py` from the project root.")
    return MelmanKinematics(model_path)


@pytest.fixture
def cost(kinematics):
    reference = melman_tpose(kinematics)
    return RetargetingCost(kinematics, reference, reference)
