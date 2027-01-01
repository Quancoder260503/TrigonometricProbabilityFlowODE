# Trigonometric Probability Flow ODE Solver

A training-free multistep solver for pretrained [EDM](https://github.com/NVlabs/edm) diffusion models (Karras et al., 2022). It solves the probability flow ODE in the angle ω = arctan(σ / σ_data), reuses previous network evaluations, and can apply a corrector at no extra cost, so N noise levels need N function evaluations (NFE). This is a personal project and the goal is to show an improvement over the 2nd order Heun solver of EDM at a low NFE, however the step sizes are a simple hand-picked heuristic, not an optimal schedule leaving some room for improvement in the future.

## Results

FID on 50,000 images, lower is better. "This work" is the 2nd order multistep solver with the corrector, on the mixed grid (`mix_rate` 0.25, ρ = 7).

| Dataset | Solver | 10 NFE | 20 NFE | 30 NFE | 50 NFE |
| :-- | :-- | --: | --: | --: | --: |
| CIFAR-10 32×32 | Heun* | 14.39 | 2.20 | **1.83** | |
| | This work | **6.57** | **2.14** | 1.95 | |
| FFHQ 64×64 | Heun* | 180.12 | 4.37 | 2.88 | |
| | This work | **7.73** | **2.84** | **2.56** | |
| ImageNet 64×64 | Heun* | | 3.23 | 2.57 | 2.36 |
| | This work | | **2.54** | **2.35** | **2.28** |

\* Heun always uses an odd number of evaluations, so it runs at 11, 21, 31 and 51 NFE.

## 1. Install

You need an NVIDIA GPU and Python 3.11. On Python 3.12 or later, also install `setuptools`, because NVIDIA's `dnnlib` imports `distutils`.

```bash
git clone https://github.com/Quancoder260503/ProbabilityFlowODE.git
cd ProbabilityFlowODE
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt requests imageio-ffmpeg
```

## 2. Download the checkpoints and FID statistics

The weights and reference statistics belong to NVIDIA and are not included here. Download them from NVIDIA's server:

```bash
mkdir -p karras_weights fid-refs

# Pretrained EDM networks
W=https://nvlabs-fi-cdn.nvidia.com/edm/pretrained
wget -P karras_weights $W/edm-cifar10-32x32-cond-vp.pkl
wget -P karras_weights $W/edm-ffhq-64x64-uncond-vp.pkl
wget -P karras_weights $W/edm-afhqv2-64x64-uncond-vp.pkl
wget -P karras_weights $W/edm-imagenet-64x64-cond-adm.pkl

# Reference statistics for FID
R=https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs
wget -P fid-refs $R/cifar10-32x32.npz
wget -P fid-refs $R/ffhq-64x64.npz
wget -P fid-refs $R/imagenet-64x64.npz
```

If a link stops working, look in NVIDIA's [checkpoint folder](https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/) and [statistics folder](https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/).

The checkpoints are Python pickles, and loading a pickle can run code. Only load files from a source you trust.

## 3. Generate a few images

```bash
python Main.py --mode sample_process \
  --model_architecture karras_net \
  --karras_model_weight karras_weights/edm-ffhq-64x64-uncond-vp.pkl \
  --model_version FFHQ64 --doc FFHQ64 \
  --dataset CIFAR10 --image_size 64 \
  --sampler fast_edm --multistep True --solver_order 2 \
  --centroid True --corrector True \
  --num_sampling_steps 10 --rho 7 --radian_space False --mix_rate 0.25 \
  --num_display 32
```

This writes `samples.png`, `process_strip.png` and `process.gif` to a folder under `experiments/FFHQ64/gen_image/`.

Keep `--dataset CIFAR10` for every checkpoint. The runner always builds a data loader, so CIFAR-10 is downloaded on the first run, but sampling does not use it.

For the other checkpoints, change these flags, and give each checkpoint its own `--doc`:

| Checkpoint | `--image_size` | `--num_classes` |
| :-- | --: | --: |
| `edm-cifar10-32x32-cond-vp.pkl` | 32 | 10 |
| `edm-ffhq-64x64-uncond-vp.pkl` | 64 | leave out |
| `edm-afhqv2-64x64-uncond-vp.pkl` | 64 | leave out |
| `edm-imagenet-64x64-cond-adm.pkl` | 64 | 1000 |

## 4. Compute the FID

First generate 50,000 images, here for CIFAR-10 at 10 NFE:

```bash
python Main.py --mode sample_fid \
  --model_architecture karras_net \
  --karras_model_weight karras_weights/edm-cifar10-32x32-cond-vp.pkl \
  --model_version CIFAR10 --doc CIFAR10 \
  --dataset CIFAR10 --image_size 32 --num_classes 10 \
  --sampler fast_edm --multistep True --solver_order 2 \
  --centroid True --corrector True \
  --num_sampling_steps 10 --rho 7 --radian_space False --mix_rate 0.25 \
  --num_fid_samples 50000 --sampling_batch_size 32
```

Then score the folder it wrote, whose name lists the solver settings:

```bash
python EDMFid.py calc --use_pkl \
  --images experiments/CIFAR10/gen_image/fid_solver_fast_edm_multisteps_True_steps_10_order_2_radian_False_centroid_True_rho_7.0_corrector_True_mix_rate_0.25 \
  --ref fid-refs/cifar10-32x32.npz
```

`EDMFid.py` downloads NVIDIA's Inception network on the first run. To try the pipeline quickly, generate fewer images and pass the same number to `--num`. That FID is not comparable with the table. The noise depends on `--sampling_batch_size`, so expect small differences from the numbers above.

For the other solvers, replace the solver flags:

| Solver | Flags |
| :-- | :-- |
| Multistep, mixed grid | `--sampler fast_edm --multistep True --centroid True --corrector True --solver_order 2 --rho 7 --radian_space False --mix_rate 0.25` |
| Multistep, even grid in ω | the same, with `--radian_space True` (`--rho` and `--mix_rate` are then ignored) |
| Heun (EDM baseline) | `--sampler edm --solver_order 2 --rho 7` |

- Use `--solver_order 3` for the 3rd order multistep solver. On the mixed grid it breaks down at 10 NFE.
- `--num_sampling_steps N` costs N evaluations with the multistep solver and 2N − 1 with Heun. For Heun at 11, 21, 31 and 51 NFE, use 6, 11, 16 and 26.

## Files

| File | What it is |
| :-- | :-- |
| `Main.py`, `DiffusionRunner.py` | Command line, training, sampling |
| `VPEGaussianDiffusion.py` | The solver (`fast_variance_sampler`) and the Heun baseline (`variance_sampler`) |
| `KarrasModel.py`, `EDMFid.py` | EDM networks and FID, modified from NVIDIA |
| `dnnlib/`, `torch_utils/` | NVIDIA's helper code, needed to load the checkpoints |
| `Unet.py`, `GaussianDiffusion.py`, `Dataset.py`, `EMA.py` | UNet, data and training code |
| `VPEToyRun.py`, `Toydata.py`, `PlotToy.py` | 2D toy experiments |

## License and credits

Copyright © 2026 Minh Quan Le. Portions copyright © 2022 NVIDIA CORPORATION & AFFILIATES, and © 2021 OpenAI.

This repository is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), see [LICENSE](LICENSE). Parts of it are adapted from NVIDIA's EDM code, which uses this license and requires adaptations to keep it. In short, you may use and share the code for **non-commercial purposes only**, with credit, a note of what you changed, and the same license. It comes without any warranty.

| Material | Source | License |
| :-- | :-- | :-- |
| `dnnlib/`, `torch_utils/` | [NVlabs/edm](https://github.com/NVlabs/edm), unmodified | CC BY-NC-SA 4.0 |
| `KarrasModel.py`, `EDMFid.py` | [NVlabs/edm](https://github.com/NVlabs/edm) (`networks.py`, `fid.py`), modified | CC BY-NC-SA 4.0 |
| Noise schedules and Heun sampler in `VPEGaussianDiffusion.py` | [NVlabs/edm](https://github.com/NVlabs/edm) (`generate.py`), modified | CC BY-NC-SA 4.0 |
| Parts of `Unet.py` and `GaussianDiffusion.py` | [openai/guided-diffusion](https://github.com/openai/guided-diffusion), modified | MIT, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| `make_smiley_face` in `Toydata.py` | [Diffusion-Explorer](https://github.com/helblazer811/Diffusion-Explorer), modified | No license found, not covered by this repository's license |
| EDM checkpoints and FID statistics (not included) | NVIDIA | CC BY-NC-SA 4.0 |

The models were trained on datasets with their own terms. [FFHQ](https://github.com/NVlabs/ffhq-dataset) is CC BY-NC-SA 4.0, and its photos keep their authors' licenses. [AFHQv2](https://github.com/clovaai/stargan-v2) is CC BY-NC 4.0. [ImageNet](https://image-net.org/accessagreement) is for non-commercial research and education only. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) asks you to cite Krizhevsky (2009).

This project is not affiliated with or endorsed by NVIDIA or OpenAI.

## Citation

If you find this project useful, you can cite it as:

```bibtex
@misc{le2026trigflowsolver,
  author       = {Le, Minh Quan},
  title        = {Trigonometric Probability Flow {ODE} Solver},
  year         = {2026},
  howpublished = {\url{https://github.com/Quancoder260503/ProbabilityFlowODE}}
}
```

If you use the EDM code or checkpoints, please also cite the original paper:

```bibtex
@inproceedings{Karras2022edm,
  author    = {Tero Karras and Miika Aittala and Timo Aila and Samuli Laine},
  title     = {Elucidating the Design Space of Diffusion-Based Generative Models},
  booktitle = {Proc. NeurIPS},
  year      = {2022}
}
```
