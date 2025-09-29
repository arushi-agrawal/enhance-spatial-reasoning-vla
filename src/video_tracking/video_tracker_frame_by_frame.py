import os
import torch
import numpy as np
import sys
from typing import Dict, Any

# Add local Track-Anything to path
track_anything_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Track-Anything")
if track_anything_path not in sys.path:
    sys.path.append(track_anything_path)

from tracker.base_tracker import BaseTracker

class VideoTrackerStateful:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        
        # Instantiate the underlying tracker which holds the memory state
        self.tracker = BaseTracker(
            xmem_checkpoint=self.cfg.checkpoints.xmem,
            device=self.device
        )

    def initialize(self, first_frame: np.ndarray, initial_masks: np.ndarray):
        """
        Initializes the tracker with the first frame and a set of masks.
        
        Args:
            first_frame (np.ndarray): The first video frame.
            initial_masks (np.ndarray): A boolean mask array of shape (N, H, W).
        """
        if initial_masks.ndim != 3:
            raise ValueError("initial_masks must be a 3D array (N, H, W)")

        # Combine the stack of boolean masks into a single label mask
        # where each object is represented by a unique integer.
        label_mask = np.zeros(initial_masks.shape[1:], dtype=np.uint8)
        for i, mask in enumerate(initial_masks):
            label_mask[mask] = i + 1  # Object IDs for the tracker must start from 1

        # This first call to track() initializes the tracker's memory
        self.tracker.track(first_frame, label_mask)

    def track_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Tracks objects in the next frame.
        
        Args:
            frame (np.ndarray): The current video frame.
            
        Returns:
            np.ndarray: A (H, W) label mask with updated object locations.
        """
        # Subsequent calls to track() use the internal memory
        tracked_mask, _, _ = self.tracker.track(frame)
        return tracked_mask

    def clear(self):
        """Clears the tracker's memory."""
        self.tracker.clear_memory()