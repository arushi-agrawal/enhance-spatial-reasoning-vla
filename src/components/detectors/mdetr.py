import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
from supervision import Detections
from typing import List

from .base import Detector

# Helper functions from the notebook
def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=1)

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b

class MdetrDetector(Detector):
    def __init__(self, checkpoint_path: str, device: torch.device, confidence_threshold: float = 0.7):
        self.device = device
        self.confidence_threshold = confidence_threshold
        
        self.model, _ = torch.hub.load('ashkamath/mdetr:main', 'mdetr_resnet101', pretrained=False, return_postprocessor=True)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.model.load_state_dict(checkpoint["model"], strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.transform = T.Compose([
            T.Resize(800),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def predict(self, image: np.ndarray, classes: List[str]) -> Detections:
        pil_image = Image.fromarray(image)
        caption = ". ".join(classes)

        img_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            memory_cache = self.model(img_tensor, [caption], encode_and_save=True)
            outputs = self.model(img_tensor, [caption], encode_and_save=False, memory_cache=memory_cache)

        probas = 1 - outputs['pred_logits'].softmax(-1)[0, :, -1].cpu()
        keep = probas > self.confidence_threshold

        boxes = rescale_bboxes(outputs['pred_boxes'].cpu()[0, keep], pil_image.size)
        scores = probas[keep]

        return Detections(xyxy=boxes.numpy(), confidence=scores.numpy())