<h1 align="center">
    Function-based Parametric Co-Design <br/> Optimization of Dexterous Hands
</h1>

<div align="center">
  <a href="https://www.aminmirzaee.com/" target="_blank">Mohammad Amin Mirzaee</a> &nbsp;•&nbsp;
  <a href="https://hgupt3.github.io/" target="_blank">Harsh Gupta</a> &nbsp;•&nbsp;
  <a href="https://siebelschool.illinois.edu/about/people/all-faculty/yuanwz" target="_blank">Wenzhen Yuan</a>
  <br/>
  University of Illinois Urbana-Champaign &nbsp;·&nbsp; IROS 2026
</div>

<h4 align="center">
  🌐 <a href="https://www.aminmirzaee.com/HandCDO/"><b>Website</b></a> &nbsp;&nbsp;&nbsp;&nbsp;
  📄 <a href="https://arxiv.org/abs/2604.27557"><b>Paper</b></a> &nbsp;&nbsp;&nbsp;&nbsp;
  🎬 <a href="https://www.aminmirzaee.com/HandCDO/summary_video.mp4"><b>Video</b></a>
</h4>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2604.27557-b31b1b.svg)](https://arxiv.org/abs/2604.27557)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/framework.jpg" alt="HandCDO co-design framework: parametric hand sampling, hand generation, grasp optimization, and wrench-space scoring" width="100%">
</p>

HandCDO is a parametric framework for generating and co-designing robotic hands for a task. A single design space covers palm structure, finger placement and kinematics, fingertip geometry, and fine-scale surface curvature. Each candidate hand is generated as a simulation- and fabrication-ready model, scored on grasp stability in simulation, and fed back to an optimizer that proposes the next design. The best designs are 3D printed, assembled, and tested on real tool use. For the interactive 3D viewer and full results, see the [website](https://www.aminmirzaee.com/HandCDO/) and the [paper](https://arxiv.org/abs/2604.27557).

---

### ✋ One design space, from palm to fingertip

Every clip below varies one family of parameters while the rest of the hand stays fixed. All hands are produced by the generator in this repository.

<p align="center">
  <img src="assets/design_space.gif" alt="Design-space parameter sweeps" width="100%">
</p>

| Group | Parameters |
|---|---|
| Palm & layout | Palm outline shape, size, aspect ratio, orientation, and smoothing; number of fingers; where each digit sits on the outline |
| Finger mounting | Per-finger offset along the attachment normal; base orientation of the outer fingers and the thumb |
| Kinematics | Independent length of every link; joint types and topology, encoded per digit (`R-BEFORE-AFTER` for fingers, `R--AFTER` for the thumb) |
| Contact geometry | Surface deformation kernels on the palm and finger pads (height, width, aspect, position, orientation); fingertip width, depth, and length |

---

### 🔁 The co-design loop

An outer optimizer proposes hands; an inner grasp search measures how well each one can hold the task's tool (letters refer to the figure at the top).

- **A. Sample a design.** A tree-structured Parzen estimator (TPE) proposes the next hand: finger number, angles, offsets, link lengths, finger and thumb codes, fingertip size, and surface kernels.
- **B. Generate the hand.** The parametric generator turns those values into meshes and a URDF, ready for simulation and fabrication.
- **Task.** Each task starts from a human-demonstrated grasp and tool trajectory, recorded with the tool's 6-D pose.
- **C. Search grasp poses** around the demonstrated grasp.
- **D–E. Search joint space and close the grasp** in simulation.
- **F. Score in wrench space.** Forces along and torques about each axis are applied in turn (12 tests); how well the tool is held is the score returned to the optimizer.

The reported run searches **28 design parameters**, scoring **8 hands per iteration**, and converges after about **200 iterations**. Finger number and thumb normal offset have the largest effect on the score.

---

### 🔨 Real-world tool use

Three optimized designs, with simulated grasp scores of 0.81, 0.60, and 0.45, were 3D printed, mounted on a UR5e, and used to stir, hammer, and cut. The tool's in-hand rotational slip was measured with OptiTrack, and the high-score hand slips the least in all three tasks.

<p align="center">
  <img src="assets/tool_use.gif" alt="Stirring, hammering and cutting on a UR5e, with the measured in-hand rotational slip of the high-, mid- and low-score hands" width="100%">
  <br/>
  <sub>Left: stirring, hammering and cutting. Right: relative in-hand rotational slip of the tool (degrees) over time (s).</sub>
</p>

---

### 📁 Repository layout

```text
HandCDO/
  generation_v2/              # Current hand generator (recommended)
    blender/                  #   Blender add-on and component library
  iros_paper_codebase/        # Code used for the paper's reported results
    generation/               #   Original hand generator
    optimization/             #   Nested design optimization
      grasp_evaluation/       #   Isaac Lab grasp simulation and scoring
  assets/                     # Images used in this README
```

- **`generation_v2/`** is the improved generator: randomized parameter sampling, single and batch generation, Blender assembly and export, and a Blender add-on for designing hands interactively. See [`generation_v2/README.md`](generation_v2/README.md).
- **`iros_paper_codebase/`** keeps the generator and nested optimizer exactly as used for the paper. See [`iros_paper_codebase/README.md`](iros_paper_codebase/README.md) and [`optimization/README.md`](iros_paper_codebase/optimization/README.md).

---

### ⚡ Quick start: generate hands

The generator is plain Python (NumPy, Matplotlib) and calls [Blender](https://www.blender.org/) to assemble and export each hand. Point it at your Blender executable:

```bash
export BLENDER_EXE=/path/to/blender
cd generation_v2

# Sample and build 10 random hands
python GenerateHands.py --output_dir generated_hands --num_hands 10

# Keep generating until 50 hands build successfully (at most 80 attempts)
python GenerateHandsBatch.py --output_dir generated_hands_batch --target_successes 50 --max_attempts 80
```

Each hand directory contains its sampled configs (`palm_cfg.py`, `finger_cfg_*.py`, `thumb_cfg_*.py`, `hand_cfg.py`), assembly data, the assembled `assembled_hand_model.blend`, and `urdf_hand_export/` when URDF export is run.

To design a hand by hand, install `generation_v2/blender/HandGeneratorV2.py` as a Blender add-on; it exposes the palm, digit, pad, and per-finger code controls in the Blender UI.

---

### 📚 Citation

If you find this work useful, please cite:

```bibtex
@misc{mirzaee2026handcdo,
  title         = {Function-based Parametric Co-Design Optimization of Dexterous Hands},
  author        = {Mirzaee, Mohammad Amin and Gupta, Harsh and Yuan, Wenzhen},
  year          = {2026},
  eprint        = {2604.27557},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2604.27557}
}
```

### 📄 License

This project is released under the MIT License. See [`LICENSE`](LICENSE).
