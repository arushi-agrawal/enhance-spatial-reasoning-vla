import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import List, Tuple

from .base import SimilarityModel

class CLIPSimilarity(SimilarityModel):
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: torch.device = "cuda"):
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def compute_similarity(self, image: Image.Image, labels: List[str]) -> List[Tuple[str, float]]:
        inputs = self.processor(text=labels, images=image, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits_per_image = outputs.logits_per_image.squeeze()
        probs = logits_per_image.softmax(dim=0)

        pairs = list(zip(labels, probs.cpu().tolist()))
        pairs = sorted(pairs, key=lambda x: x[1], reverse=True)

        return pairs
