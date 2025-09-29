import sys
import os

# Add local RealESRGAN to path
realesrgan_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts', 'RealESRGAN'))
if realesrgan_path not in sys.path:
    sys.path.insert(0, realesrgan_path)

import cv2
import numpy as np
from PIL import Image
import torch

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan.utils import RealESRGANer

from .base import Preprocessor

class RealESRGAN(Preprocessor):
    """
    A preprocessor for upscaling images using Real-ESRGAN.
    """

    def __init__(self, model_path: str, scale: int = 4):
        """
        Initializes the RealESRGAN preprocessor.

        Args:
            model_path (str): Path to the pre-trained model weights.
            scale (int): The upscaling factor.
        """
        self.scale = scale
        model = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=self.scale
        )
        
        self.upsampler = RealESRGANer(
            scale=self.scale,
            model_path=model_path,
            model=model,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=False
        )

    def preprocess(self, image: Image.Image) -> Image.Image:
        """
        Upscales an image using Real-ESRGAN.

        Args:
            image (Image.Image): The input image.

        Returns:
            Image.Image: The upscaled image.
        """
        img = np.array(image)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        output, _ = self.upsampler.enhance(img, outscale=self.scale)
        return Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))