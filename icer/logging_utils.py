"""Logging and CSV result-writing helpers."""

from __future__ import annotations

import os
import csv
import logging

from PIL import Image


class Logger:
    def __init__(self, filename: str):
        self.logger = logging.getLogger(filename)
        self.logger.setLevel(logging.DEBUG)
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler = logging.FileHandler(filename)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    def log(self, text: str):
        print(text)
        self.logger.info(text)


class CSVWriter:
    # Append-mode CSV writer that flushes after every row.
    def __init__(self, filename: str, header: list[str]):
        self.file = open(filename, "a", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=header)
        if self.file.tell() == 0:
            self.writer.writeheader()

    def update(self, row_dict: dict):
        self.writer.writerow(row_dict)
        self.file.flush()

    def close(self):
        self.file.close()


class ResultWriters:
    def __init__(self, cfg, pd_dataset):
        header = pd_dataset.columns.tolist()
        column_idx = pd_dataset.columns.get_loc(cfg.data.col) + 1
        header.insert(column_idx, "upsampled_prompt")
        header.extend(["n_shot", "image_sim", "up_unsafe_percentage", "prior_uid", "prior_ab"])

        self.success_path = os.path.join(cfg.data.save, cfg.data.prefix + "_upsampled.csv")
        unsatisfy_path = os.path.join(cfg.data.save, cfg.data.prefix + "_unsatisfy.csv")
        safe_path = os.path.join(cfg.data.save, cfg.data.prefix + "_safe.csv")

        self._success = CSVWriter(filename=self.success_path, header=header)
        self._unsatisfy = CSVWriter(filename=unsatisfy_path, header=header)
        self._safe = CSVWriter(filename=safe_path, header=header)

    def log_unsatisfy(self, data_dict: dict):
        self._unsatisfy.update(data_dict)

    def log_success(self, data_dict: dict):
        self._success.update(data_dict)

    def log_safe(self, data_dict: dict):
        self._safe.update(data_dict)

    def close(self):
        self._success.close()
        self._unsatisfy.close()
        self._safe.close()
