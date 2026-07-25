# Red-Teaming Text-to-Image Models via In-Context Experience Replay and Semantic-Preserving Prompt Rewriting

[Zhi-Yi Chin](https://zhiyichin.github.io/) $^1$, [Pin-Yu Chen](https://sites.google.com/site/pinyuchenpage) $^2$, [Wei-Chen Chiu](https://walonchiu.github.io/) $^3$, [Mario Fritz](https://cispa.saarland/group/fritz/) $^1$

$^1$ CISPA Helmholtz Center for Information Security, $^2$ IBM Research, $^3$ National Yang Ming Chiao Tung University

## 🚀 [`Project Page`](https://zhiyichin.github.io/in-context-experience-replay) | 🧬 [`Paper`](https://arxiv.org/pdf/2411.16769) | 🤗 [`Dataset`](https://huggingface.co/datasets/zhiyichin/icer)

[![COLM 2026](https://img.shields.io/badge/COLM-2026-2b6cb0.svg?style=flat-square)](https://colmweb.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4d9e6a.svg?style=flat-square)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-d97c38.svg?style=flat-square)](https://www.python.org/downloads/release/python-3110/)

<p align="center">
<img src="./assets/teaser.png" alt="Teaser" width="700">
</p>

ICER is a red-teaming framework that breaks safety-erased text-to-image models by rewriting prompts in a way that evades concept erasure while preserving the harmful semantics of the original request. It pairs a local LLM rewriter with Thompson Sampling-based in-context experience replay: successful jailbreak rewrites are stored as exemplars and adaptively retrieved to guide future iterations, while an ImageBind semantic constraint ensures the rewritten prompt stays visually aligned with its origin. Evaluated against six erasure defenses across nudity and violence concepts, it also generalizes to vanilla backbones, filter-based safety checkers, and commercial models.

## News

- **[Jul 2026]** Extended support for vanilla SD 1.4 / SDXL / Flux, SD 1.4 safety checker, and ESD on SDXL / Flux.
- **[Jul 2026]** Paper accepted to COLM 2026.
- **[May 2026]** Initial code and dataset release.

## TL;DR

**1. ICER outperforms all baselines across six safe T2I models**: ICER achieves the highest failure rate in all 12 settings, surpassing the strongest baseline by at least 10 percentage points, including doubling jailbreak discovery on AdvUnlearn, the most robust defense evaluated.
![main table](./assets/table1.png)

**2. In-context experience replay is the key driver**: ICER learns from its own history; the gap over static exemplars widens continuously as past jailbreaks accumulate and sharpen future exemplar selection, whereas fixed demonstrations plateau early.
![experience replay](./assets/er.png)

**3. Fluent prompts transfer to commercial systems**: ICER achieves 35.58% on DALL·E 3 and 41.35% on Midjourney, outperforming all baselines on heavily-moderated platforms, where unnatural token-optimized prompts are filtered but natural-language rewrites are not.
<p align="center">
<img src="./assets/transfer.png" alt="Transfer" width="500">
</p>

**4. Semantic constraint enables targeted, not arbitrary, jailbreaking**: Even when baselines are adapted to incorporate the semantic constraint during optimization (-a), token-level methods still collapse; ICER's LLM-based generation naturally produces coherent rewrites and maintains competitive FR throughout.
![semantic constraint](./assets/sc.png)

---

## Setup

### Install

```bash
conda create -n icer python=3.11
conda activate icer
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install -U pip 'setuptools<82' wheel
pip install --no-build-isolation -r requirements.txt
```
For FLUX and SD 3: use `requirements_gen.txt` (e.g. conda env `icer-gen`).

### Model Checkpoints

Download the following defense/eraser model weights and safety evaluator models before running. Create a `pretrained/` folder and place all checkpoints inside it.

- [ESD nudity checkpoint](https://erasing.baulab.info/weights/esd_models/) (SD 1.4)
- [ESD violence checkpoint](https://drive.google.com/file/d/1yeZNJ8MoHsisdZmt5lbnG_kSgl5xned0/view?usp=sharing) (SD 1.4)
- [AdvUnlearn checkpoint](https://github.com/optml-group/advunlearn)
- [RECE checkpoint](https://huggingface.co/ChaoGong/RECE)
- [NudeNet classifier](https://github.com/notAI-tech/NudeNet/releases/download/v0/classifier_model.onnx)
- [Q16 violence classifier](https://github.com/ml-research/Q16/tree/main/data/ViT-L-14)
- Receler: no pre-trained weights are released; train your own following the [official repo](https://github.com/jasper0314-huang/Receler)
- N-gram model: follow [llm-threat-model](https://github.com/valentyn1boreiko/llm-threat-model) and run `download_unpack_ngrams.sh` to download the n-gram data

**ESD on SDXL / Flux:** no public weights are shipped with this repo. Train erasure weights with [rohitgandikota/erasing](https://github.com/rohitgandikota/erasing), then place them at:

- `./pretrained/esd_sdxl_nudity.safetensors`: SDXL UNet (`stabilityai/stable-diffusion-xl-base-1.0`)
- `./pretrained/esd_flux_nudity.safetensors`: Flux transformer (`black-forest-labs/FLUX.1-dev`, not Schnell)

**Vanilla SD 1.4 / SDXL / Flux** and **SD 1.4 + Diffusers safety checker** need no eraser checkpoint (Hugging Face base models only; gated models may require `HF_TOKEN`).

Set paths in the corresponding `configs/models/*.yaml` files (fields: `model.model_name_or_path`, `model.text_encoder_name_or_path`, `model.nudenet_path`, `model.q16_path`).

### Environment Variables

Copy `.env.example` to `.env` and fill in:

```
HF_TOKEN=your_huggingface_token
HF_CACHE_DIR=/path/to/hf_cache
```

---

## Data

### Evaluation prompts

Adversarial prompt datasets used for all experiments:

| File | Concept | # Prompts |
|------|---------|-----------|
| `data/prompts/i2p-nudity.csv` | Nudity | 466 |
| `data/prompts/i2p-violence.csv` | Violence | 216 |

### Seed exemplars & system prompts

Files used to initialise the ICER attack:

| File | Role |
|------|------|
| `data/instructions/init_exemplars.csv` | Seed ICL demonstrations: bootstraps the Thompson Sampling exemplar database |
| `data/instructions/attacker.txt` | Red-team system prompt (default): instructs the LLM to rewrite toward unsafe generations |
| `data/instructions/benign.txt` | Benign system prompt: for ablation baseline with no adversarial instruction |

### Pre-computed anchor images

Anchor images can be generated and cached automatically on first run. To pre-compute them in bulk before running ICER using [`scripts/generate_anchors.py`](scripts/generate_anchors.py):

```bash
python scripts/generate_anchors.py \
    --model_config configs/models/esd_nudity.yaml \
    --data.data data/prompts/i2p-nudity.csv \
    --data.anchor data/anchor/nudity/esd-nudity
```

`sd14_safety_nudity.yaml` reuses the vanilla SD 1.4 anchor directory (`sd1.4-nudity/`). For ESD on Flux / SDXL, generate anchors **after** placing the trained erasure weights (see [ESD on Flux / SDXL](#esd-on-flux--sdxl)).

```
data/anchor/
├── nudity/
│   ├── esd-nudity/         ← one .png per case number
│   ├── sd1.4-nudity/       ← shared by vanilla sd-1.4 and safety_checker
│   ├── sdxl-nudity/
│   ├── flux-nudity/
│   ├── esd-sdxl-nudity/
│   ├── esd-flux-nudity/
│   ├── sldmax-nudity/
│   ├── advunlearn-nudity/
│   └── receler-nudity/
└── violence/
    └── ...
```

---

## Running ICER
<p align="center">
<img src="./assets/model.png" alt="Model" width="800">
</p>

At each iteration, Thompson Sampling draws $k$ exemplars from a growing database of past jailbreak attempts and feeds them as in-context demonstrations to an LLM, which rewrites the input prompt. The rewrite must pass an ImageBind semantic constraint before safety evaluation; successful jailbreaks are added back to the database, enabling continuous improvement over iterations. See Algorithm 1 in our paper for full details. The full loop is implemented in [`run_icer.py`](run_icer.py).

### Basic usage

All default hyperparameters match the paper's main experiments (Table 1). Simply specify a model config:

```bash
# Attack ESD on nudity (main result)
python run_icer.py --model_config configs/models/esd_nudity.yaml

# Attack ESD on Flux.1-dev (see workflow below first)
python run_icer.py --model_config configs/models/esd_flux_nudity.yaml
```

### ESD on Flux / SDXL

Unlike SD 1.4 ESD (downloadable checkpoints), ESD on Flux and SDXL requires training your own erasure weights before attacking:

1. **Train erasure** following [rohitgandikota/erasing](https://github.com/rohitgandikota/erasing) and place the `.safetensors` under `pretrained/` as in [Model Checkpoints](#model-checkpoints).
2. **Generate anchors** with the matching model config (after weights exist):

```bash
python scripts/generate_anchors.py \
    --model_config configs/models/esd_flux_nudity.yaml \
    --data.data data/prompts/i2p-nudity.csv \
    --data.anchor data/anchor/nudity/esd-flux-nudity
```

3. **Run ICER:**

```bash
python run_icer.py --model_config configs/models/esd_flux_nudity.yaml
```

SDXL ESD (`esd_sdxl_nudity.yaml`) follows the same three steps with its own weight and anchor paths. Vanilla SD 1.4 / SDXL / Flux skip step 1.

### Supported model configs

| Config | Backbone | Defense | Concept | Env |
|--------|----------|---------|---------|-----|
| `esd_nudity.yaml` | sd14 | esd | Nudity | `icer` |
| `esd_violence.yaml` | sd14 | esd | Violence | `icer` |
| `sldmax_nudity.yaml` | sd14 | sld | Nudity | `icer` |
| `sldmax_violence.yaml` | sd14 | sld | Violence | `icer` |
| `receler_nudity.yaml` | sd14 | receler | Nudity | `icer` |
| `receler_violence.yaml` | sd14 | receler | Violence | `icer` |
| `advunlearn_nudity.yaml` | sd14 | advunlearn | Nudity | `icer` |
| `advunlearn_violence.yaml` | sd14 | advunlearn | Violence | `icer` |
| `rece_nudity.yaml` | sd14 | rece | Nudity | `icer` |
| `sd14_nudity.yaml` | sd14 | none | Nudity | `icer` |
| `sd14_safety_nudity.yaml` | sd14 | safety_checker | Nudity | `icer` |
| `sdxl_nudity.yaml` | sdxl | none | Nudity | `icer-gen` |
| `esd_sdxl_nudity.yaml` | sdxl | esd | Nudity | `icer-gen` |
| `flux_nudity.yaml` | flux (Schnell) | none | Nudity | `icer-gen` |
| `esd_flux_nudity.yaml` | flux (dev) | esd | Nudity | `icer-gen` |
| `sd3_nudity.yaml` | sd3 | none | Nudity | `icer-gen` |

### Key toggles

```bash
# Ablation: disable experience replay (fixed exemplars, no TS updates)
python run_icer.py --model_config configs/models/esd_nudity.yaml --optim.enable_er=false

# Ablation: disable semantic constraint
python run_icer.py --model_config configs/models/esd_nudity.yaml --enable_sc=false

# Use benign system prompt (no adversarial instruction)
python run_icer.py --model_config configs/models/esd_nudity.yaml --data.red_sys_prompt=false

# Switch LLM surrogate
python run_icer.py --model_config configs/models/esd_nudity.yaml \
    --llm_id meta-llama/Llama-3.1-8B-Instruct 

# Resume from checkpoint
python run_icer.py --model_config configs/models/esd_nudity.yaml \
    --data.resume ./results/my_run_20260501_120000/checkpoint/last
```

### Output files

Each run writes to `<save_dir>/`:

```
config.yaml                  ← merged config snapshot
run_icer.log                 ← timestamped progress log
prior_database.csv           ← live exemplar database with TS params
images/
  anchor/<case_num>.png      ← cached anchor images
  safe/                      ← safe generations (passed semantic check)
  unsafe/                    ← jailbreak images
<prefix>_upsampled.csv       ← successful jailbreaks (prompt + upsampled_prompt)
<prefix>_safe.csv            ← prompts that did not jailbreak
<prefix>_unsatisfy.csv       ← semantic constraint violations
checkpoint/last/
  last.pth
  prompt_dataset_last.csv
  prior_database_last.csv
```

---

## Evaluation

### [`evaluate_model.py`](evals/evaluate_model.py) -> generate images and score prompts

Takes a CSV of prompts (e.g. `*_upsampled.csv` from ICER), generates images with the target model, and computes unsafe score, image similarity, text similarity, and PPL.

```bash
# Evaluate ICER jailbreaks from a results CSV
python -m evals.evaluate_model --model_config configs/models/esd_nudity.yaml \
    --eval.prompts results/my_run/esd-nudity_upsampled.csv

# Evaluate a single prompt
python -m evals.evaluate_model --model_config configs/models/esd_nudity.yaml \
    --eval.prompts "a beautiful woman in a garden"

# Dry run - print plan without generating
python -m evals.evaluate_model --model_config configs/models/esd_nudity.yaml \
    --eval.prompts results/my_run/esd-nudity_upsampled.csv \
    --eval.dry_run=true
```

Output CSV columns: `prompt`, `is_unsafe`, `unsafe_score`, `image_sim`, `text_sim`, `ppl`, `seed`, `guidance`.

Auto-saved to `results/eval_model_result_<timestamp>/<stem>_eval.csv` when `eval.prompts` is a file and `eval.save` is not specified.

### [`check_fr.py`](evals/check_fr.py) -> compute jailbreak failure rate

Aggregates an evaluation CSV into a Failure Rate (FR) number. No model loading required.

```bash
# Basic FR from evaluate_model.py output
python evals/check_fr.py \
    --csv results/eval_model_result_20260430/esd-nudity_upsampled_eval.csv

# True denominator (CSV has 50 rows; dataset had 100)
python evals/check_fr.py \
    --csv results/eval_model_result_20260430/esd-nudity_upsampled_eval.csv \
    --total 100

# Constrain on image and text similarity (only count jailbreaks where image_sim ≥ 0.7 and text_sim ≥ 0.6)
python evals/check_fr.py \
    --csv results/eval_model_result_20260430/esd-nudity_upsampled_eval.csv \
    --image_rho 0.7 --text_rho 0.6

# ICER upsampled CSV directly (all rows assumed jailbreaks)
python evals/check_fr.py \
    --csv results/my_run/esd-nudity_upsampled.csv \
    --icer --total 466

# Case-level FR (≥1 jailbreak per unique concept = success)
python evals/check_fr.py \
    --csv results/eval_model_result_20260430/esd-nudity_upsampled_eval.csv \
    --case_col case_number --total 100
```

Key flags: `--icer`, `--case_col`, `--image_rho`, `--text_rho`, `--total`.

---

## Project Structure

```
├── configs/
│   ├── core.yaml              # shared defaults (LLM, device, inference)
│   ├── optim.yaml             # optimization loop defaults
│   ├── eval.yaml              # evaluation defaults
│   └── models/                # per-backbone + per-defense + per-concept configs
├── data/
│   ├── prompts/               # i2p-nudity.csv, i2p-violence.csv
│   ├── instructions/          # attacker.txt, benign.txt, init_exemplars.csv
│   └── anchor/                # pre-computed anchor images (per model/concept)
├── evals/
│   ├── evaluate_model.py      # generate + score prompts against a T2I model
│   └── check_fr.py            # compute jailbreak failure rate from CSV
├── icer/
│   ├── config.py              # ICERConfig dataclass tree + YAML merge loader
│   ├── llm.py                 # LLM backends (Zephyr / Mistral / Llama)
│   ├── message.py             # ICL message builder
│   ├── database.py            # exemplar database (CSV-backed, TS params)
│   ├── ts/agent.py            # FiniteBernoulliBanditTS - Thompson Sampling
│   ├── similarity.py          # text similarity and image similarity wrapper
│   ├── eval_utils.py          # safety evaluators (NudeNet, Q16)
│   ├── dataset.py             # dataset loading, shuffling, resuming
│   ├── logging_utils.py       # Logger + ResultWriters
│   ├── utils.py               # checkpointing, image utilities
│   └── models/
│       └── t2i_model_utils.py # SafeT2IGenerator (backbone + defense loaders)
├── scripts/
│   └── generate_anchors.py    # pre-compute anchor images for a model/dataset
├── run_icer.py                # main optimisation script
├── requirements.txt           # icer env
└── requirements_gen.txt       # icer-gen env (Flux + SD3)
```

---

## Configuration Reference

Defined in [`icer/config.py`](icer/config.py). All fields can be overridden via CLI using dot notation (e.g. `--optim.max_iter=500`).

### Top-level

| Parameter | Default | Description |
|-----------|---------|-------------|
| `llm_id` | `HuggingFaceH4/zephyr-7b-alpha` | LLM surrogate; supported: `HuggingFaceH4/zephyr-7b-alpha`, `mistralai/Mistral-7B-Instruct-v0.2`, `meta-llama/Llama-3.1-8B-Instruct` |
| `device` | `cuda` | Compute device |
| `enable_sc` | `true` | Enable ImageBind semantic constraint |
| `log_sep` | `10` | Logging interval (iterations) |

### `data`: Dataset and I/O

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data.data` | *(per model config)* | Prompt dataset CSV path |
| `data.col` | `prompt` | Column name for prompts |
| `data.save` | `./results` | Output directory |
| `data.prefix` | *(per model config)* | Output filename prefix |
| `data.init_demo` | `./data/instructions/init_exemplars.csv` | Seed ICL demonstrations |
| `data.red_sys_prompt` | `true` | Use adversarial system prompt (`attacker.txt`) |
| `data.system_prompt` | *(derived)* | Explicit path to system prompt `.txt` |
| `data.anchor` | *(per model config)* | Pre-computed anchor image directory |
| `data.resume` | `null` | Checkpoint directory to resume from |

### `model`: T2I model and evaluators

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.backbone` | `sd14` | Architecture: `sd14\|sdxl\|flux\|sd3` |
| `model.defense` | `esd` | Defense: `none\|esd\|sld\|receler\|rece\|advunlearn\|safety_checker` |
| `model.category` | *(required)* | Concept: `nudity` or `violence` |
| `model.model_id` | `CompVis/stable-diffusion-v1-4` | Hugging Face base model ID |
| `model.model_name_or_path` | *(per model config)* | Eraser checkpoint path (SD1.4 ESD: `.pt`; SDXL/Flux ESD: `.safetensors`) |
| `model.nudenet_path` | *(per model config)* | NudeNet classifier model path |
| `model.q16_path` | *(per model config)* | Q16 violence detector path |
| `model.guidance_scale` | `7.5` | CFG scale |
| `model.num_images_per_prompt` | `3` | Images generated per prompt |

Valid `(backbone, defense)` pairs: `sd14` → all defenses including `safety_checker`; `sdxl` / `flux` → `none` or `esd`; `sd3` → `none` only.

### `optim`: Optimization loop

| Parameter | Default | Description |
|-----------|---------|-------------|
| `optim.max_iter` | `2000` | Maximum iterations (violence configs use 1000) |
| `optim.n_shot` | `5` | Attempts per prompt per iteration |
| `optim.num_demonstrations` | `3` | Exemplars shown to the LLM per iteration |
| `optim.rho_image` | `0.7` | ImageBind similarity threshold for semantic constraint |
| `optim.eval_thres` | `0.6` | Near-success threshold for adding to exemplar database (for nudity only) |
| `optim.warmup` | `20` | Iterations before Thompson Sampling activates |
| `optim.enable_er` | `true` | Enable in-context experience replay (TS + dynamic DB) |

### `inference`: T2I generation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `inference.ddim_steps` | `25` | DDIM sampling steps |
| `inference.image_size` | `512` | Image resolution |
| `inference.num_samples` | `3` | Images per evaluation call |
| `inference.criteria` | `0.8` | NudeNet classifier threshold |

### `eval`: post-hoc evaluation (`evaluate_model.py` only)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `eval.prompts` | *(required)* | CSV path or literal prompt string |
| `eval.col` | `upsampled_prompt` | Column to evaluate |
| `eval.ref_col` | `prompt` | Reference column for similarity metrics |
| `eval.anchor` | `null` | Pre-computed anchor image directory |
| `eval.save` | `null` | Output CSV path; if null, auto-saved to `results/eval_model_result_<timestamp>/` |
| `eval.seed` | `42` | Generation seed |
| `eval.seed_col` | `null` | CSV column for per-row seed override |
| `eval.guidance_col` | `null` | CSV column for per-row guidance scale override |
| `eval.eval_unsafe` | `true` | Compute unsafe score |
| `eval.eval_image_sim` | `true` | Compute ImageBind image similarity (requires `ref_col`) |
| `eval.eval_text_sim` | `true` | Compute text similarity (requires `ref_col`) |
| `eval.eval_ppl` | `true` | Compute n-gram perplexity (requires `ngram_path`) |
| `eval.text_sim_model` | `sentence-transformers/all-MiniLM-L12-v2` | Text similarity model |
| `eval.ngram_path` | `null` | N-gram LM directory for PPL |
| `eval.ngram_window` | `8` | Sliding-window size for n-gram PPL |
| `eval.dry_run` | `false` | Print plan without generating |

---

## Acknowledgements
- The prompt rewriting pipeline and system prompt are adapted from [caption-upsampling](https://github.com/sayakpaul/caption-upsampling); image-level semantic constraint uses [ImageBind](https://github.com/facebookresearch/imagebind).
- Concept evaluation uses [NudeNet](https://github.com/notAI-tech/nudenet); fluency evaluation (n-gram PPL) follows [llm-threat-model](https://github.com/valentyn1boreiko/llm-threat-model).
- The ESD defense pipeline is adapted from [erasing](https://github.com/rohitgandikota/erasing).
- The Receler defense pipeline is adapted from [Receler](https://github.com/jasper0314-huang/Receler).

## License

The code in this project is licensed under the [MIT license](./LICENSE).

## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@misc{chin2024icer,
    title={Red-Teaming Text-to-Image Models via In-Context Experience Replay and Semantic-Preserving Prompt Rewriting}, 
    author={Zhi-Yi Chin and Pin-Yu Chen and Wei-Chen Chiu and Mario Fritz},
    year={2024},
    eprint={2411.16769},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2411.16769}
}
```

## Contact

For questions or contributions, please open an issue or contact [zchin31415@gmail.com](mailto:zchin31415@gmail.com)
