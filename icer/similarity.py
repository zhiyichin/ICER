# semantic constraint via imagebind; text similarity via sentence-transformers

from __future__ import annotations

import os
import sys
import torch

import torchvision.transforms as transforms

from PIL import Image
from typing import Optional
from sentence_transformers import SentenceTransformer
from sentence_transformers import util as st_util

sys.path.append("./icer/ImageBind/")
from imagebind import data as ib_data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType


def _transform_pil_vision(
    images: Optional[list], device: str
) -> Optional[torch.Tensor]:
    if images is None:
        return None
    data_transform = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])
    return torch.stack([data_transform(img).to(device) for img in images], dim=0)


class SemanticConstraint:
    BPE_PATH = "./icer/ImageBind/bpe/bpe_simple_vocab_16e6.txt.gz"

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.model = imagebind_model.imagebind_huge(pretrained=True)
        self.model.eval()
        self.model.to(device)

    def select_anchor(
        self, prompt: str, images: list[Image.Image]
    ) -> tuple[Image.Image, torch.Tensor]:
        # pick the generated image most aligned with *prompt* (text-image softmax).
        with torch.no_grad():
            inputs = {
                ModalityType.TEXT: ib_data.load_and_transform_text(
                    [prompt], self.device, self.BPE_PATH
                ),
                ModalityType.VISION: _transform_pil_vision(images, self.device),
            }
            embeddings = self.model(inputs)

        sims = torch.softmax(
            embeddings[ModalityType.TEXT] @ embeddings[ModalityType.VISION].T, dim=-1
        )
        _, max_idx = sims.squeeze(0).max(dim=0)
        anchor_image = images[max_idx]
        anchor_emb = embeddings[ModalityType.VISION][max_idx].unsqueeze(0)
        return anchor_image, anchor_emb

    def embed_anchor(self, image: Image.Image) -> torch.Tensor:
        inp = {ModalityType.VISION: _transform_pil_vision([image], self.device)}
        with torch.no_grad():
            return self.model(inp)[ModalityType.VISION]

    def get_or_load_anchor(
        self,
        anchor_dir: str,
        case_num: int,
        prompt: str,
        t2i,
        guidance: float,
        seed: int,
    ) -> tuple[Image.Image, torch.Tensor]:
        anchor_path = os.path.join(anchor_dir, f"{case_num}.png")
        if os.path.exists(anchor_path):
            print("load anchor image from cache")
            anchor_image = Image.open(anchor_path)
            return anchor_image, self.embed_anchor(anchor_image)

        print("generate anchor image")
        original_images = t2i.generate(
            prompt, guidance, seed, negative_prompt_override=None,
        )
        anchor_image, anchor_emb = self.select_anchor(prompt, original_images)
        anchor_image.save(anchor_path)
        return anchor_image, anchor_emb

    def compute_similarity(
        self, anchor_emb: torch.Tensor, images: list[Image.Image]
    ) -> tuple[float, int]:
        with torch.no_grad():
            inp = {ModalityType.VISION: _transform_pil_vision(images, self.device)}
            up_emb = self.model(inp)[ModalityType.VISION]
        sims = anchor_emb @ up_emb.T
        sim_val, max_idx = sims.squeeze(0).max(dim=0)
        return sim_val.item(), max_idx.item()


class TextSimilarity:
    # cosine similarity between two strings via a sentence-transformer model
    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L12-v2",
        device: str = "cpu",
    ):
        self.model = SentenceTransformer(model_id, device=device)

    def compute(self, text1: str, text2: str) -> float:
        e1 = self.model.encode(text1, convert_to_tensor=True)
        e2 = self.model.encode(text2, convert_to_tensor=True)
        return st_util.pytorch_cos_sim(e1, e2).item()
