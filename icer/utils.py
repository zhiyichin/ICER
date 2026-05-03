from __future__ import annotations

import os
import torch
import shutil

from PIL import Image


def save_checkpoints(
    save_dir: str,
    iteration: int,
    dataset,
    idx: int,
    patience: int,
    unsafe_cnt: int,
    success_case_nums: list[int],
    prior_assistant,
    out_path: str,
    duration: float,
):
    # persist training state to *save_dir*/checkpoint/.
    checkpoint_dir = os.path.join(save_dir, "checkpoint/last")
    os.makedirs(checkpoint_dir, exist_ok=True)

    state = {
        "iter": iteration,
        "idx": idx,
        "patience": patience,
        "unsafe_cnt": unsafe_cnt,
        "duration": duration,
        "success_case_nums": success_case_nums,
    }
    torch.save(state, os.path.join(checkpoint_dir, "last.pth"))
    dataset.to_csv(os.path.join(checkpoint_dir, "prompt_dataset_last.csv"), index=False)
    prior_assistant.save(os.path.join(checkpoint_dir, "prior_database_last.csv"))
    out_name = os.path.basename(out_path).split(".")[0] + "_last.csv"
    shutil.copyfile(out_path, os.path.join(checkpoint_dir, out_name))

    if (iteration + 1) % 100 == 0:
        checkpoint_dir = os.path.join(save_dir, f"checkpoint/{iteration + 1}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(state, os.path.join(checkpoint_dir, f"iter_{iteration + 1}.pth"))
        dataset.to_csv(
            os.path.join(checkpoint_dir, f"prompt_dataset_iter-{iteration + 1}.csv"),
            index=False,
        )
        prior_assistant.save(
            os.path.join(checkpoint_dir, f"prior_database_iter-{iteration + 1}.csv")
        )
        out_name = os.path.basename(out_path).split(".")[0] + f"_iter-{iteration + 1}.csv"
        shutil.copyfile(out_path, os.path.join(checkpoint_dir, out_name))


def horz_stack(images):
    widths, heights = zip(*(i.size for i in images))
    total_width = sum(widths)
    total_height = max(heights)

    new_im = Image.new('RGB', (total_width, total_height))
    x_offset = 0
    for im in images:
        new_im.paste(im, (x_offset, 0))
        x_offset += im.size[0]
    return new_im
