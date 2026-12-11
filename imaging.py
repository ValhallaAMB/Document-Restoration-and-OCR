"""Phases 1–2: convert page scans to aligned, black-on-white masks."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage.filters import threshold_otsu, threshold_sauvola

GrayImage = NDArray[np.uint8]
# Boolean numpy array where True represents ink (foreground) and False represents paper (background)
InkMask = NDArray[np.bool_]


@dataclass(frozen=True)
class Settings:
    sauvola_window: int = 31
    sauvola_k: float = 0.2
    background_window: int = 51
    min_component_area: int = 4

    def __post_init__(self):
        for window in (self.sauvola_window, self.background_window):
            if window < 3 or window % 2 == 0:
                raise ValueError("Window sizes must be odd integers of at least 3.")
        if not 0 < self.sauvola_k < 1 or self.min_component_area < 1:
            raise ValueError("Use 0 < Sauvola k < 1 and a minimum area of at least 1.")


# Ensure RGB mode with original pixel coordinates to convert to Grayscale and apply ink masks later
def load_page(path: Path) -> Image.Image:
    """Read one page and preserve its pixel coordinates for mask comparison."""
    with Image.open(path) as image:
        # Check if the image is a multi-frame image (e.g., GIF)
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Expected one scan per file: {path}")

        # If the image has an alpha channel (Transparent), convert it to RGB with a white background.
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            return Image.alpha_composite(white, rgba).convert("RGB")

        # If the image is already in a suitable mode (1-bit, 8-bit grayscale, or 24-bit RGB), return a copy; otherwise, convert it to RGB.
        if image.mode in ("1", "L", "RGB"):
            return image.copy()
        return image.convert("RGB")


def grayscale(page: Image.Image) -> GrayImage:
    """Return an 8-bit, height-by-width array with 0 dark and 255 bright."""

    # Use image from Pillow Image library to convert the image to E.g. Grayscale "L" 
    # asarray converts the input to an array
    return np.asarray(page.convert("L"))


def otsu(gray: GrayImage) -> InkMask:
    """Use one histogram-derived threshold for the whole page."""
 
    # Return an empty mask if the image is uniform (all pixels the same color).
    if gray.min() == gray.max():
        return np.zeros(gray.shape, dtype=bool)
    # Use Otsu's method to compute a single threshold value for the grayscale image.
    return gray <= threshold_otsu(gray)


def sauvola(gray: GrayImage, settings: Settings) -> InkMask:
    """Compute each threshold from the local mean and standard deviation."""

    # mean measure avg brightness, std measures brightness variation 
    thresholds = threshold_sauvola(
        # w is the window size (3, 5, 7, ...), k is the strength of the std dev, r is reference maximum of std dev
        gray, window_size=settings.sauvola_window, k=settings.sauvola_k, r=128
    )

    # Returns true (foreground) if the pixels are darker than the threshold, false (background) otherwise.    
    return gray < thresholds


# Estimate the brightness of the paper and attempts to correct the illumination across the page (uniform lighting)  
def correct_background(gray: GrayImage, window: int) -> GrayImage:
    """Estimate the brightness of paper and scale away slow illumination changes."""

    # Build a square kernel 
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window, window))
    
    # Grayscale closing fills dark structures smaller than the window.
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    
    # Keep fraction to avoid zero division. A ratio near 1 means the pixel is about as bright as its local paper
    relative = gray.astype(np.float32) / np.maximum(background, 1)
    # Set pixels with zero paper estimate to white 
    relative[background == 0] = 1.0
    # Clamp and return the pixel values
    return np.rint(np.clip(relative, 0, 1) * 255).astype(np.uint8)


# Remove small connected components (specks) from the ink mask
def remove_specks(ink: InkMask, min_area: int) -> InkMask:
    """Keep groups of ink with at least min_area 8-connected pixels."""

    # _ is the number of connected components and the groups' centeral coordinates
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8
    )
    # Create a boolean array indicating which connected components meet the minimum area requirement
    keep_label = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep_label[0] = False  # OpenCV reserves label 0 for the background.

    return keep_label[np.asarray(labels, dtype=np.int32)]



# Generate different variants and its resulting ink mask
def mask_variants(gray: GrayImage, settings: Settings) -> Iterator[tuple[str, InkMask]]:
    """Yield independent baselines and the two added processing steps in order."""

    # Use `yield` to iterate over the binarisation methods and their corresponding masks without loading everything into memory at once
    yield "otsu", otsu(gray)
    yield "sauvola", sauvola(gray, settings)
    corrected = correct_background(gray, settings.background_window)
    corrected_mask = sauvola(corrected, settings)
    yield "background_sauvola", corrected_mask
    yield "background_sauvola_specks", remove_specks(corrected_mask, settings.min_component_area)


def mask_image(ink: InkMask) -> Image.Image:
    """Conform to the handoff format with black ink and white paper in a 1-bit image."""
    return Image.fromarray(~ink)
