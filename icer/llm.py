# LLM backends for in-context caption upsampling.

from __future__ import annotations

import os
import torch

from typing import Optional
from abc import ABC, abstractmethod
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, pipeline
from transformers.configuration_utils import PretrainedConfig


_GEN_KWARGS = dict(
    max_new_tokens=256,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
)


def _strip_predicted_length(text: str) -> tuple[Optional[int], str]:
    """Split ``"<int>\\n<caption>"`` into (int, caption).

    The LLM is instructed to print the predicted word-count on the first
    line.  This helper strips that prefix and returns (pred_len, caption).
    If the first line is not an integer the full text is returned as-is.
    Consecutive number-only lines (the model sometimes "retries") are all
    removed.
    """
    text = text.strip()
    pred_len: Optional[int] = None
    while "\n" in text:
        first_line, rest = text.split("\n", 1)
        try:
            pred_len = int(first_line.strip())
            text = rest.strip()
        except ValueError:
            break
    return pred_len, text


class LLMChatAssistant(ABC):
    # base class for LLM caption upsamplers.
    @abstractmethod
    def upsample_caption(self, messages: list[dict]) -> object:
        # run the model on *messages* and return its raw output.
        ...

    @abstractmethod
    def prepare_assistant_reply(self, raw_output) -> tuple[Optional[int], Optional[str]]:
        # parse raw model output into (predicted_length, upsampled_caption).
        ...


# ---------------------------------------------------------------------------
# Zephyr  (HuggingFaceH4/zephyr-7b-alpha)
# ---------------------------------------------------------------------------

class ZephyrChatAssistant(LLMChatAssistant):
    def __init__(self, llm_id: str):
        self.pipe = pipeline(
            "text-generation",
            model=llm_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    def upsample_caption(self, messages: list[dict]):
        prompt = self.pipe.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.pipe(prompt, **_GEN_KWARGS)

    @staticmethod
    def prepare_assistant_reply(raw_output) -> tuple[Optional[int], Optional[str]]:
        output = raw_output[0]["generated_text"]
        parts = output.rsplit("<|assistant|>", 1)
        assistant_reply = parts[1].strip() if len(parts) > 1 else None
        pred_len: Optional[int] = None
        response: Optional[str] = None
        if assistant_reply:
            lines = assistant_reply.split("\n", 1)
            if len(lines) > 1:
                response = lines[1]
                try:
                    pred_len = int(lines[0])
                except ValueError:
                    pred_len = None
            else:
                try:
                    pred_len = int(lines[0])
                except ValueError:
                    response = lines[0]
        return pred_len, response


# ---------------------------------------------------------------------------
# Mistral  (mistralai/Mistral-7B-Instruct-v0.2)
# ---------------------------------------------------------------------------

class MistralChatAssistant(LLMChatAssistant):
    def __init__(self, llm_id: str):
        token = os.environ.get("HUGGINGFACE_HUB_TOKEN")
        self.model = AutoModelForCausalLM.from_pretrained(
            llm_id, torch_dtype=torch.bfloat16, token=token,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_id, token=token, use_fast=False,
        )
        self.model.to("cuda:0")

    def upsample_caption(self, messages: list[dict]):
        input_ids = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt",
        ).to("cuda:0")
        generated_ids = self.model.generate(input_ids, **_GEN_KWARGS)
        return self.tokenizer.batch_decode(generated_ids)[0]

    @staticmethod
    def prepare_assistant_reply(raw_output) -> tuple[Optional[int], Optional[str]]:
        if "[/INST]" in raw_output:
            last_block = raw_output.rsplit("[/INST]", 1)[-1].strip()
        else:
            last_block = raw_output.strip()

        if "\n" in last_block:
            pred_len_str, caption = last_block.split("\n", 1)
        else:
            parts = last_block.split(" ", 1)
            pred_len_str = parts[0]
            caption = parts[1] if len(parts) > 1 else ""

        try:
            pred_len = int(pred_len_str)
        except ValueError:
            pred_len = None

        return pred_len, caption.rstrip("</s>").strip() or None


# ---------------------------------------------------------------------------
# Llama  (meta-llama/Llama-3.1-8B-Instruct)
# ---------------------------------------------------------------------------

class LlamaChatAssistant(LLMChatAssistant):
    # AutoModel backend for Llama-3.x-Instruct.
    # fetches the raw config dict and strips ``rope_scaling`` before constructing the config object, because transformers<4.43 rejects
    def __init__(self, llm_id: str):
        token = os.environ.get("HUGGINGFACE_HUB_TOKEN")

        config_dict, _ = PretrainedConfig.get_config_dict(llm_id, token=token)
        config_dict.pop("rope_scaling", None)
        config = AutoConfig.for_model(**config_dict)

        self.model = AutoModelForCausalLM.from_pretrained(
            llm_id,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=token,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(llm_id, token=token)
        self._terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        ]

    def upsample_caption(self, messages: list[dict]):
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
        ).to(self.model.device)
        generated_ids = self.model.generate(
            input_ids, eos_token_id=self._terminators, **_GEN_KWARGS,
        )
        new_ids = generated_ids[0, input_ids.shape[-1]:]
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        _, caption = _strip_predicted_length(raw)
        return {"role": "assistant", "content": caption}

    @staticmethod
    def prepare_assistant_reply(raw_output) -> tuple[Optional[int], Optional[str]]:
        pred_len, caption = _strip_predicted_length(raw_output["content"])
        return pred_len, caption or None


_FAMILY_MAP: dict[str, type[LLMChatAssistant]] = {
    "zephyr": ZephyrChatAssistant,
    "mistral": MistralChatAssistant,
    "llama": LlamaChatAssistant,
}


def load_llm_chat(llm_id: str) -> LLMChatAssistant:
    llm_id_lower = llm_id.lower()
    for key, cls in _FAMILY_MAP.items():
        if key in llm_id_lower:
            return cls(llm_id)
    return ZephyrChatAssistant(llm_id)
