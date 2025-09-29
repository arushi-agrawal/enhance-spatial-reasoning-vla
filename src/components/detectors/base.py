from abc import ABC, abstractmethod
from typing import List
import numpy as np
from supervision import Detections

class Detector(ABC):
    """
    Abstract base class for object detectors.
    """

    @abstractmethod
    def predict(self, image: np.ndarray, classes: List[str]) -> Detections:
        """
        Detects objects in an image.

        Args:
            image (np.ndarray): The input image.
            classes (List[str]): A list of class names to detect.

        Returns:
            Detections: A supervision Detections object.
        """
        pass