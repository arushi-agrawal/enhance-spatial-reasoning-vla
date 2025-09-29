from abc import ABC, abstractmethod
from PIL import Image
import numpy as np

class Preprocessor(ABC):
    """
    Abstract base class for preprocessors.
    """

    @abstractmethod
    def preprocess(self, image: Image.Image) -> Image.Image:
        """
        Preprocesses an image.

        Args:
            image (Image.Image): The input image.

        Returns:
            Image.Image: The preprocessed image.
        """
        pass