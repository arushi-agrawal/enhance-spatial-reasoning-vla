import torch
import numpy as np
from PIL import Image
from supervision import Detections
from typing import List
import sys

# Add Detic to path
sys.path.insert(0, '/home/a50047777/scripts/Detic')
sys.path.insert(0, '/home/a50047777/scripts/Detic/third_party/CenterNet2')

from detic.config import add_detic_config
from detic.predictor import VisualizationDemo
from detectron2.config import get_cfg

from .base import Detector

class DeticDetector(Detector):
    def __init__(self, config_path: str, weights_path: str, device: torch.device, confidence_threshold: float = 0.5):
        self.device = device
        self.confidence_threshold = confidence_threshold
        
        cfg = get_cfg()
        add_detic_config(cfg)
        cfg.merge_from_file(config_path)
        cfg.MODEL.WEIGHTS = weights_path
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.confidence_threshold
        cfg.MODEL.DEVICE = device.type
        self.predictor = VisualizationDemo(cfg)

    def predict(self, image: np.ndarray, classes: List[str]) -> Detections:
        
        # Detic's predictor takes BGR image
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        predictions, _ = self.predictor.run_on_image(image_bgr, custom_vocabulary=",".join(classes))
        
        instances = predictions["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor
        scores = instances.scores
        
        return Detections(xyxy=boxes.numpy(), confidence=scores.numpy())