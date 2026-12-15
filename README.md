# physai-study-01

Code to reproduce study 1 of [physai-robot-starter](https://github.com/PhysAI-Robot/physai-robot-starter):
randomized SO-101 and ViperX 300 S pick-and-place, and how much of a policy's loss between two simulators is the
renderer's. It holds the scripted experts, the camera-only visual servo, the ACT, Diffusion Policy and SmolVLA training and
evaluation code, the probes and the checks, and the manifests. Nothing else: checkpoints and data are on Hugging Face.

Paper: Aulia Khilmi Rizgi, "How Much of a Simulator Gap Is Visual? A Physics-by-Renderer Factorial for Learned Pick-and-Place Policies", engrXiv preprint, 2026. https://doi.org/10.31224/8878

## Cite

If you use this code or the released checkpoints, please cite the preprint:

```bibtex
@misc{rizgi2026simulatorgap,
  author    = {Rizgi, Aulia Khilmi},
  title     = {How Much of a Simulator Gap Is Visual? A Physics-by-Renderer Factorial for Learned Pick-and-Place Policies},
  year      = {2026},
  publisher = {engrXiv},
  doi       = {10.31224/8878},
  url       = {https://doi.org/10.31224/8878},
  note      = {Preprint}
}
```

GitHub's "Cite this repository" shows the same reference, taken from `CITATION.cff`.

## What is in this repository

The Isaac Sim numbers of the study were all scored on one stack, Isaac Sim 6.2.0.0.

| Part | Where |
| --- | --- |
| scripted experts (privileged state, collect demonstrations): SO-101 and ViperX 300 S | `scripted_experts/` |
| visual servo (camera only) | `classical_control/` |
| ACT, Diffusion Policy and SmolVLA: dataset, training, loading, probes | `imitation_learning/` |
| task manifests (randomized pick-and-place, floor variants, randomized look; SO-101 and ViperX 300 S) | `configs/` |
| camera comparison between simulators, render-parity check, ViperX checks, pad-visible wrapper, workspace success maps, cube-start table (`cube_start_table.py`) | `scripts/` |
| the queues and analyses behind the paper's tables, named by what they do (the table in [REPRODUCE.md](REPRODUCE.md) maps them to the paper), with the cube-start tables they read | `experiments/` |
| tests | `tests/` |

## Setup

This repository is a plugin of the framework: it must be checked out as the folder `research/` inside a clone of
the framework at the version it was run with (a manifest loads it with `plugins: [research.plugin]`). Both
repositories carry the tag `study-01`; check both out at it:

```bash
git clone --branch study-01 https://github.com/PhysAI-Robot/physai-robot-starter
git clone --branch study-01 https://github.com/PhysAI-Robot/physai-study-01 physai-robot-starter/research
cd physai-robot-starter
uv sync                                           # MuJoCo, Newton, ACT and Diffusion Policy; add --extra isaac for Isaac Sim, --extra smolvla for SmolVLA
uv run python scripts/fetch_assets.py --robot so101
uv run python scripts/fetch_assets.py --robot viperx300s
```

Any simulator pairs with any renderer through `--sim` and `--render`.

Seeds: demonstrations use episode seeds 0-199 (200 demos) or 0-399 (400 demos); settings are chosen on 900-999;
every reported score uses 1000-1299 (1000-1099 on Isaac Sim) and never the demonstration seeds.

## Quick start

From the framework root, after Setup (MuJoCo; add `--sim isaac` for Isaac Sim). The scripted expert and the visual servo, 300 episodes each:

```bash
M=research/configs/so101_randomized_pick_place.yaml
uv run python scripts/eval_policy.py --manifest $M --policy scripted --episodes 300 --seed 1000 --json outputs/scripted.json
uv run python scripts/eval_policy.py --manifest $M --policy visual_servo --episodes 300 --seed 1000 --json outputs/visual_servo.json
```

Everything else (the full tables, every queue and probe) is in [REPRODUCE.md](REPRODUCE.md).

## Checkpoints and data

- Checkpoints, 45 models (27 ACT and 4 Diffusion Policy on the SO-101, 4 ACT on the ViperX 300 S, 10 SmolVLA) with their scores, training seeds and, in
  `results/<checkpoint>/` (index: `results/INDEX.tsv`), the per-seed success lists the paired tests are computed from, for every score of the study.
  It also publishes the per-seed validation files (MuJoCo seeds 900-999) of runs whose weights are not published, and the colour-jitter ACT model
  of the image-edit probes: [rizgiak/physai-study-01-checkpoints](https://huggingface.co/rizgiak/physai-study-01-checkpoints). Use one
  directly: `--checkpoint hf:rizgiak/physai-study-01-checkpoints/act_randomized_look_seed0@5b9ae21fb8fc0af08c333282225e1ca9e7127328`
  (downloaded into `checkpoints/`; `scripts/fetch_checkpoints.py` downloads ahead of time).
- The Isaac Sim replays (400 episodes): [rizgiak/physai-study-01-isaac-replays](https://huggingface.co/datasets/rizgiak/physai-study-01-isaac-replays).
  The MuJoCo demonstrations are regenerated with the `--save-dataset` commands in [REPRODUCE.md](REPRODUCE.md).

## Notes on the paper

- Scores of one recipe on Isaac Sim differ by up to 29 points between runs: 22 for the six ACT runs with 200 demonstrations, 28 for the Diffusion Policy, 29 for the three ACT runs with 400 demonstrations.
- The paper cites Hub commit `9d9ff23`; the weights are the same in later commits. For the per-seed files use `5b9ae21` or later.
- `measurements/` on Hugging Face lists the measurements behind numbers of the paper that are not success counts; its `INDEX.tsv` says which numbers each file holds.

The other notes, and the hardware and timing notes, are in [REPRODUCE.md](REPRODUCE.md).

## License

Apache License 2.0, see `LICENSE`.
