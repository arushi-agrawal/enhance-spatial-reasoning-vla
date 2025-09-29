from abc import ABC, abstractmethod
from typing import List, Tuple
from PIL import Image

class SimilarityModel(ABC):
    """
    Abstract base class for similarity models.
    """

    @abstractmethod
    def compute_similarity(self, image: Image.Image, labels: List[str]) -> List[Tuple[str, float]]:
        """
        Computes the similarity between an image and a list of labels.

        Args:
            image (Image.Image): The input image.
            labels (List[str]): A list of labels.

        Returns:
            List[Tuple[str, float]]: A list of (label, score) tuples, sorted by score.
        """
        pass