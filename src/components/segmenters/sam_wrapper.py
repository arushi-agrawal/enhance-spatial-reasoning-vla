import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor

from .base import Segmenter

class SAMSegmenter(Segmenter):
    def __init__(self, encoder_version: str, checkpoint_path: str, device: torch.device):
        self.model = sam_model_registry[encoder_version](checkpoint=checkpoint_path).to(device)
        self.predictor = SamPredictor(self.model)

    def segment(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """
        Generates a list of binary masks for each bounding box in the image.

        Args:
            image (np.ndarray): RGB image.
            boxes (np.ndarray): Nx4 array of bounding boxes [x1, y1, x2, y2].

        Returns:
            np.ndarray: A numpy array of masks.
        """
        self.predictor.set_image(image)
        masks = []
        for box in boxes:
            mask_set, scores, _ = self.predictor.predict(box=box, multimask_output=True)
            masks.append(mask_set[np.argmax(scores)])
        return np.array(masks)
