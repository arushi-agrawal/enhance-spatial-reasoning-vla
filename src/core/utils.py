import cv2
from typing import List, Optional
import numpy as np
from PIL import Image
import supervision as sv

def crop_and_mask(image: np.ndarray, mask: np.ndarray, box: np.ndarray) -> Image.Image:
    """
    Crops the image using the bounding box and applies the mask to make the background transparent.

    Args:
        image (np.ndarray): Original RGB image.
        mask (np.ndarray): Binary mask for the object.
        box (np.ndarray): Bounding box (x1, y1, x2, y2).

    Returns:
        PIL.Image: Cropped image with applied mask.
    """
    x1, y1, x2, y2 = map(int, box)
    h, w, _ = image.shape

    # Clamp coordinates to image boundaries
    x1 = np.clip(x1, 0, w)
    y1 = np.clip(y1, 0, h)
    x2 = np.clip(x2, 0, w)
    y2 = np.clip(y2, 0, h)

    # Ensure the box is valid
    if x1 >= x2 or y1 >= y2:
        return Image.new('RGBA', (1, 1), (0, 0, 0, 0))

    crop = image[y1:y2, x1:x2]
    mask_crop = mask[y1:y2, x1:x2]

    # Ensure mask is 0-255
    alpha = (mask_crop.astype(np.uint8)) * 255
    
    # Handle cases where crop is empty
    if crop.size == 0 or alpha.size == 0:
        return Image.new('RGBA', (1, 1), (0, 0, 0, 0))

    # Ensure alpha channel has the same dimensions as the crop
    if crop.shape[:2] != alpha.shape[:2]:
        alpha = cv2.resize(alpha, (crop.shape[1], crop.shape[0]))

    rgba = np.dstack([crop, alpha])
    return Image.fromarray(rgba)


def draw_rounded_rectangle(img, pt1, pt2, color, thickness, r):
    x1, y1 = pt1
    x2, y2 = pt2

    # Draw the main rectangle
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, thickness)

    # Draw the rounded corners
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)

def annotate_with_labels(image: np.ndarray, boxes: np.ndarray, labels: List[str], colors: Optional[List[sv.Color]] = None) -> np.ndarray:
    """
    Annotates an image with labels next to the bounding boxes.

    Args:
        image (np.ndarray): The image to annotate.
        boxes (np.ndarray): An array of bounding boxes (x1, y1, x2, y2).
        labels (List[str]): A list of labels corresponding to the boxes.
        colors (Optional[List[sv.Color]]): A list of colors for the labels.

    Returns:
        np.ndarray: The annotated image.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 1
    
    for i, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, _, _ = map(int, box)
        
        # Get text size to draw a background rectangle
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        
        # Small padding
        padding_x = 6
        padding_y = 4
        
        # Position the text box
        text_x = x1 + padding_x
        text_y = y1 + text_h + padding_y
        
        # Adjust if the text goes off-screen
        if text_y > image.shape[0]:
            text_y = y1 - padding_y
        
        # Calculate background rectangle coordinates with padding
        bg_x1 = text_x - padding_x // 2
        bg_y1 = text_y - text_h - padding_y // 2
        bg_x2 = text_x + text_w + padding_x // 2
        bg_y2 = text_y + baseline + padding_y // 2
        
        if colors:
            bg_color = colors[i].as_bgr()
            # Choose text color based on background brightness
            luminance = 0.299 * bg_color[2] + 0.587 * bg_color[1] + 0.114 * bg_color[0]
            text_color = (0, 0, 0) if luminance > 128 else (255, 255, 255)
        else:
            text_color = (50, 50, 50)  # Dark gray text
            bg_color = (200, 255, 200)  # Pastel green

        # Draw background
        draw_rounded_rectangle(image, (bg_x1, bg_y1), (bg_x2, bg_y2), bg_color, -1, 4)
        
        # Put the text
        cv2.putText(image, label, (text_x, text_y), font, font_scale, text_color, font_thickness, cv2.LINE_AA)
        
    return image