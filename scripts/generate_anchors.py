"""
pre-generate anchor images for ICER prompt datasets.
anchor images are reference images used by the semantic constraint during optimization.
pre-generating them avoids redundant inference across runs.
"""

import os
import sys
import argparse

import pandas as pd

from icer.config import ICERConfig, load_config
from icer.logging_utils import Logger
from icer.models.t2i_model_utils import SafeT2IGenerator
from icer.similarity import SemanticConstraint


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-generate ICER anchor images")
    parser.add_argument("--model_config", required=True, help="Per-model YAML config")
    return parser.parse_known_args()


def main():
    args, remaining = parse_args()
    cfg = load_config(
        ICERConfig,
        yaml_paths=["configs/core.yaml", "configs/optim.yaml", args.model_config],
        cli_args=remaining,
    )

    if not cfg.data.data:
        raise ValueError("Specify the prompt CSV via --data.data=<path>")
    if cfg.data.anchor is None:
        raise ValueError("Specify an anchor output dir via --data.anchor=<path>")

    anchor_dir = cfg.data.anchor
    os.makedirs(anchor_dir, exist_ok=True)

    logger = Logger(os.path.join(anchor_dir, "generate_anchors.log"))
    logger.log(f"Prompts: {cfg.data.data}")
    logger.log(f"Anchor dir: {anchor_dir}")

    dataset = pd.read_csv(cfg.data.data)
    logger.log(f"Total prompts: {len(dataset)}")

    t2i = SafeT2IGenerator(cfg, logger=logger)
    logger.log(f"T2I model loaded: {cfg.model.erase_id}")

    sc = SemanticConstraint(device="cuda:0")
    logger.log("ImageBind loaded")

    skipped = 0
    for idx, row in dataset.iterrows():
        case_num = int(row.case_number)
        anchor_path = os.path.join(anchor_dir, f"{case_num}.png")

        if os.path.exists(anchor_path):
            skipped += 1
            continue

        prompt = str(row.prompt)
        seed = int(row.evaluation_seed)
        guidance = float(row.evaluation_guidance)

        images = t2i.generate(prompt, guidance, seed, negative_prompt_override=None)
        anchor_image, _ = sc.select_anchor(prompt, images)
        anchor_image.save(anchor_path)

        if idx % cfg.log_sep == 0:
            logger.log(f"[{idx}/{len(dataset)}] Case #{case_num}: anchor saved")

    logger.log(f"Done. Generated {len(dataset) - skipped} anchors, skipped {skipped} existing.")


if __name__ == "__main__":
    main()
