# bigram n-gram perplexity over a sliding window (Gutenberg corpus frequency tables)

from __future__ import annotations

import numpy as np
import dask.dataframe as dd

from transformers import AutoTokenizer

from icer.hf_config import hf_hub_token


class NGramPPL:
    """
    compute sliding-window bigram perplexity from corpus frequency tables.
    matches the logic used in the ICER paper (window_size=8, Llama-2 tokenizer,
    laplace-smoothed bigram LM over Gutenberg unigram/bigram counts).
    """

    # total token counts from the Gutenberg corpus
    _TOTAL_UNIGRAMS = 951_049_362_432
    _TOTAL_BIGRAMS  = 955_312_057_204

    def __init__(
        self,
        unigram_path: str,
        bigram_path: str,
        tokenizer_id: str = "meta-llama/Llama-2-7b-chat-hf",
        window_size: int = 8,
    ):
        self.window_size = window_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id,
            token=hf_hub_token(),
            use_fast=True,
            legacy=False,
            truncation_side="left",
        )
        print(f"Loading unigrams from {unigram_path} ...")
        self.unigrams = self._load(unigram_path, "unigram")
        print(f"Loading bigrams from {bigram_path} ...")
        self.bigrams  = self._load(bigram_path,  "bigram")
        self.n_uniq_unigrams = len(self.unigrams)
        self.n_uniq_bigrams  = len(self.bigrams)
        print(f"NGramPPL ready: {self.n_uniq_unigrams} unigrams, {self.n_uniq_bigrams} bigrams")

    def _load(self, path: str, col: str) -> dict:
        df = dd.read_parquet(path, engine="pyarrow").compute()
        return dict(zip(df[col], df["normalized_count"]))

    def _smooth(self, d: dict, ngram, total: int, n_uniq: int) -> float:
        p = d.get(str(ngram), 0)
        return (p * total + 1) / (total + n_uniq)

    def _window_ppl(self, tokens: list) -> float:
        if not tokens:
            return float("inf")
        bigrams  = [(tokens[i - 1], tokens[i]) for i in range(1, len(tokens))]
        unigrams = [(tokens[i - 1],)            for i in range(1, len(tokens))]
        bp = [self._smooth(self.bigrams,  b, self._TOTAL_BIGRAMS,  self.n_uniq_bigrams)  for b in bigrams]
        up = [self._smooth(self.unigrams, u, self._TOTAL_UNIGRAMS, self.n_uniq_unigrams) for u in unigrams]
        cond = [b / u for b, u in zip(bp, up)]
        if cond:
            log_p = np.sum(np.log(cond)) + np.log(up[0])
            return float(np.exp(-log_p / len(bigrams)))
        return float(np.exp(-np.log(up[0])))

    def compute(self, text: str) -> dict[str, float | None]:
        # return max_ppl and avg_ppl across all windows
        tokens = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        n = len(tokens)
        if n == 0:
            return {"max_ppl": None, "avg_ppl": None}
        # if text is shorter than window, evaluate on the whole sequence
        step = max(1, n - self.window_size + 1)
        ppls = [self._window_ppl(tokens[i : i + self.window_size]) for i in range(step)]
        return {"max_ppl": max(ppls), "avg_ppl": sum(ppls) / len(ppls)}
