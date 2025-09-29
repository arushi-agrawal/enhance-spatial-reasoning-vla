import torch
from PIL import Image
from transformers import BlipProcessor, BlipForImageTextRetrieval
from typing import List, Tuple

from .base import SimilarityModel

class BLIPSimilarity(SimilarityModel):
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: torch.device = "cuda"):
        self.device = device
        self.model = BlipForImageTextRetrieval.from_pretrained(model_name).to(self.device)
        self.processor = BlipProcessor.from_pretrained(model_name)

    def compute_similarity(self, image: Image.Image, labels: List[str]) -> List[Tuple[str, float]]:
        inputs = self.processor(images=image, text=labels, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get the "match" logits for all labels
        itm_scores = outputs.itm_score[:, 1]

        # Apply softmax to get a probability distribution
        probs = torch.nn.functional.softmax(itm_scores, dim=0)

        pairs = list(zip(labels, probs.cpu().tolist()))
        pairs = sorted(pairs, key=lambda x: x[1], reverse=True)

        return pairs