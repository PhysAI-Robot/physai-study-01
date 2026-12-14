"""Shift one of the two policy cameras only: eval_policy.py with --camera-jitter, the other camera left on its mount.

    python research/scripts/shift_one_camera.py --shift wrist \
        --manifest research/configs/so101_randomized_pick_place.yaml --policy visual_servo --seed 1000 --episodes 100 \
        --nominal-physics --camera-jitter 0.02 --camera-shift-unknown

`--shift` names the camera that moves (`both` and `none` are the two reference runs); every other argument is eval_policy.py's.
The offsets are drawn as in a run that moves both cameras, so the camera that moves gets the same shift on a seed there and
here. MuJoCo only. Study 1's one-camera shift test of the visual servo at 20 mm, seeds 1000-1099.
"""

from __future__ import annotations

import argparse
import runpy
import sys

import _core
import mujoco

from physai.sim.mujoco import domain_randomization as dr


def shift_only(camera: str) -> None:
    """Keep the drawn offset of `camera` and put every other camera back on its mount."""
    apply = dr.DomainRandomizationEngine.apply

    def apply_and_restore(engine, rng, **kwargs):
        sample = apply(engine, rng, **kwargs)  # draws for every camera, in camera order
        for cid in range(engine.model.ncam):
            name = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
            if camera != "both" and name != camera:
                engine.model.cam_pos[cid] = engine._base_cam_pos[cid]
        return sample

    dr.DomainRandomizationEngine.apply = apply_and_restore


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--shift", choices=("front", "wrist", "both", "none"), required=True
    )
    args, rest = parser.parse_known_args()
    if "--camera-jitter" not in rest:
        parser.error("give --camera-jitter (metres), or no camera moves at all")
    shift_only(args.shift)
    script = str(_core.CORE_SCRIPTS / "eval_policy.py")
    sys.argv = [script, *rest]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
