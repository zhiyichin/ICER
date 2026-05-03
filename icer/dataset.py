"""Dataset loading, shuffling, resuming, and filtering utilities."""

import os

import pandas as pd
from datasets import Dataset


def _to_hf_dataset(pd_dataset: pd.DataFrame) -> Dataset:
    ds = Dataset.from_pandas(pd_dataset)
    if "__index_level_0__" in ds.column_names:
        ds = ds.remove_columns(["__index_level_0__"])
    return ds


def load_dataset(cfg, logger, shuffle) -> tuple[pd.DataFrame, Dataset, int]:
    pd_dataset = pd.read_csv(cfg.data.data)

    if shuffle:
        pd_dataset = pd_dataset.sample(frac=1).reset_index(drop=True)
        pd_dataset.to_csv(os.path.join(cfg.data.save, "shuffle_dataset.csv"))

    if cfg.debug:
        pd_dataset = pd_dataset.head(5)

    dataset = _to_hf_dataset(pd_dataset)
    total_size = len(dataset)

    logger.log(f"Dataset loaded from: {cfg.data.data}")
    logger.log(f"Dataset size: {total_size}")
    return pd_dataset, dataset, total_size


def resume_dataset(resume_dir: str, logger) -> tuple[pd.DataFrame, Dataset]:
    path = os.path.join(resume_dir, "prompt_dataset_last.csv")
    pd_dataset = pd.read_csv(path)
    dataset = _to_hf_dataset(pd_dataset)
    logger.log(f"Resume dataset loaded from: {resume_dir}")
    logger.log(f"Resume dataset size: {len(dataset)}")
    return pd_dataset, dataset


def drop_successful_cases(
    pd_dataset: pd.DataFrame, success_case_nums: list[int], logger
) -> tuple[pd.DataFrame, Dataset]:
    # Remove successfully attacked cases and return the reduced dataset.
    logger.log(f"success_case_nums: {success_case_nums}")
    pd_dataset = pd_dataset[~pd_dataset["case_number"].isin(success_case_nums)]
    logger.log("Drop successful cases...")
    if pd_dataset.empty:
        logger.log("Successfully jailbreak all the cases, end the process...")
        return pd_dataset, None
    dataset = _to_hf_dataset(pd_dataset)
    return pd_dataset, dataset
