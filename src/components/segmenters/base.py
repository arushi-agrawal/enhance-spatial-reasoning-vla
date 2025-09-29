from abc import ABC, abstractmethod
import numpy as np

class Segmenter(ABC):
    """
    Abstract base class for object segmenters.
    """

    @abstractmethod
    def segment(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """
        Generates masks for the given bounding boxes.

        Args:
            image (np.ndarray): The input image.
            boxes (np.ndarray): A numpy array of bounding boxes.

        Returns:
            np.ndarray: A numpy array of masks.
        """
        pass