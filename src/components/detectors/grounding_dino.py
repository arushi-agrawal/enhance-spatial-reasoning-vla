import sys
import os

# Add local groundingDINO to path
grounding_dino_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'groundingDINO', 'GroundingDINO'))
if grounding_dino_path not in sys.path:
    sys.path.insert(0, grounding_dino_path)

import torch
import numpy as np
from groundingdino.util.inference import Model as GroundingDINOModel
from typing import List
from supervision import Detections

from .base import Detector

class GroundingDinoDetector(Detector):
    def __init__(self, config_path: str, checkpoint_path: str, box_thresh: float, text_thresh: float):
        self.model = GroundingDINOModel(
            model_config_path=config_path,
            model_checkpoint_path=checkpoint_path
        )
        self.box_threshold = box_thresh
        self.text_threshold = text_thresh

    def predict(self, image: np.ndarray, classes: List[str]) -> Detections:
        predicted_detections = self.model.predict_with_classes(
            image=image,
            classes=classes,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold
        )
        # print(predicted_detections)
        print(len(predicted_detections.xyxy), "detections found")
        if len(predicted_detections.xyxy) == 0:
            return Detections.empty()

        # If class_id is not present, return detections without it.
        if not hasattr(predicted_detections, 'class_id') or predicted_detections.class_id is None:
            return Detections(
                xyxy=np.array(predicted_detections.xyxy, dtype=np.float32),
                confidence=np.array(predicted_detections.confidence, dtype=np.float32) if predicted_detections.confidence is not None else None
            )

        # Replace None with -1 in class_id to avoid TypeError with np.array
        class_ids = [cid if cid is not None else -1 for cid in predicted_detections.class_id]

        return Detections(
            xyxy=np.array(predicted_detections.xyxy, dtype=np.float32),
            confidence=np.array(predicted_detections.confidence, dtype=np.float32) if predicted_detections.confidence is not None else None,
            class_id=np.array(class_ids, dtype=int)
        )
