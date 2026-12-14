import sys
from pathlib import Path

import mujoco
import numpy as np

from physai.sim.mujoco import domain_randomization as dr

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))

XML = '<mujoco><worldbody><camera name="front" pos="0 0 1"/><camera name="wrist" pos="0 1 1"/></worldbody></mujoco>'


def test_only_the_named_camera_keeps_its_drawn_offset(monkeypatch):
    from shift_one_camera import shift_only

    config = dr.DomainRandomizationConfig(enabled=True, camera_position_jitter=0.02)

    def moved():
        model = mujoco.MjModel.from_xml_string(XML)
        nominal = model.cam_pos.copy()
        dr.DomainRandomizationEngine(model, config).apply(np.random.default_rng(0))
        return model.cam_pos - nominal

    both = moved()
    monkeypatch.setattr(
        dr.DomainRandomizationEngine, "apply", dr.DomainRandomizationEngine.apply
    )  # restored after the test
    shift_only("wrist")
    one = moved()
    assert np.all(one[0] == 0)
    assert np.array_equal(one[1], both[1]) and np.any(one[1] != 0)
