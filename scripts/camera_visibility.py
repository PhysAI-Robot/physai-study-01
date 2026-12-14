"""Count the pixels of the cube and the target pad in the SO-101 and ViperX cameras at episode start (MuJoCo).

    python research/scripts/camera_visibility.py --robot so101 --seeds 1300
    python research/scripts/camera_visibility.py --robot viperx300s --seeds 1300
    python research/scripts/camera_visibility.py --robot so101 --seeds 100 --start 900

Each object is counted by hiding it (alpha 0) and diffing the render: a pixel counts if any colour
channel changes by more than 12. The count is made on the whole frame and on the centred square that the
policies see (every camera frame is cropped to a square of the shorter side, 240 px of 320x240, and then
resized to 128 px), so a cube near the left or right edge can be cut by the crop.

Writes outputs/<robot>/camera_visibility.json (git-ignored) and prints, per camera and object, the smallest
count over the whole frame and inside the square, the seeds cut by the square, and the seeds with fewer
than 20 pixels. If seeds 1000 to 1299 are in the range, the same counts are printed for them too (the test seeds).
"""

from __future__ import annotations

import argparse
import json

import _core  # noqa: F401
import mujoco
import numpy as np
from _core import ROOT

from physai.config import load_manifest
from physai.config.compat import with_overrides
from physai.runtime import create_session

THRESHOLD = 12  # per-channel difference that counts as changed
MIN_VISIBLE = 20  # pixels below which an object counts as not visible
MANIFESTS = {
    "so101": ROOT / "research" / "configs" / "so101_randomized_pick_place.yaml",
    "viperx300s": ROOT
    / "research"
    / "configs"
    / "viperx300s_single_cube_randomized_place.yaml",
}
OBJECTS = ("cube_geom", "target_pad")


def make_env(robot: str, max_steps: int = 600):
    """The research session of the robot, whose sampler is the manifest's, for the caller to drive."""
    manifest = with_overrides(
        load_manifest(MANIFESTS[robot]),
        simulator="mujoco",
        policy="idle",
        max_steps=max_steps,
    )
    return create_session(manifest, render=True).runtime.robot


def hidden_diff(env, camera: str, geom: int, base: np.ndarray) -> np.ndarray:
    alpha = env.model.geom_rgba[geom, 3]
    env.model.geom_rgba[geom, 3] = 0.0
    try:
        hidden = env.render_camera(camera)
    finally:
        env.model.geom_rgba[geom, 3] = alpha
    return np.abs(base.astype(int) - hidden.astype(int)).max(axis=-1) > THRESHOLD


def summary(rows: list[dict], label: str) -> None:
    print(label)
    for camera in ("front", "wrist"):
        for key in OBJECTS:
            sel = [r for r in rows if r["camera"] == camera and r["object"] == key]
            full = np.array([r["full"] for r in sel])
            inside = np.array([r["inside"] for r in sel])
            print(
                f"  {camera:5s} {key:10s} min full {full.min():4d} (seed {sel[int(full.argmin())]['seed']}), "
                f"min inside the square {inside.min():4d}; cut by the square in {int((inside < full).sum())} of {len(sel)}; "
                f"under {MIN_VISIBLE} px: {int((full < MIN_VISIBLE).sum())} whole frame, {int((inside < MIN_VISIBLE).sum())} inside the square"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=sorted(MANIFESTS), required=True)
    ap.add_argument("--seeds", type=int, default=1300)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    env = make_env(args.robot)
    geoms = {
        name: mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in OBJECTS
    }
    rows, shape = [], None
    for seed in range(args.start, args.start + args.seeds):
        env.reset(seed=seed)
        for camera in ("front", "wrist"):
            base = env.render_camera(camera)
            shape = base.shape[:2]
            side = min(shape)
            left = (shape[1] - side) // 2  # the same rule as the policies' centre-crop
            for key, geom in geoms.items():
                mask = hidden_diff(env, camera, geom, base)
                rows.append(
                    {
                        "seed": seed,
                        "camera": camera,
                        "object": key,
                        "full": int(mask.sum()),
                        "inside": int(mask[:, left : left + side].sum()),
                    }
                )
    out = ROOT / "outputs" / args.robot
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera_visibility.json").write_text(
        json.dumps({"frame_hw": shape, "rows": rows}), encoding="utf-8"
    )

    side = min(shape)
    left = (shape[1] - side) // 2
    print(
        f"{args.robot}: frame (h, w) = {shape}, the square keeps columns {left} to {left + side - 1}"
    )
    summary(rows, f"seeds {args.start} to {args.start + args.seeds - 1}")
    test = [r for r in rows if 1000 <= r["seed"] <= 1299]
    if test and len(test) < len(rows):
        summary(test, "test seeds 1000 to 1299")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
