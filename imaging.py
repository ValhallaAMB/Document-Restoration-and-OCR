"""Phases 1–2: convert page scans to aligned, black-on-white masks."""

from collections.abc import Callable, Iterator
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

STROKE_NEIGHBORS = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
BACKGROUND_STROKE_SCALE = 5
MIN_BACKGROUND_WINDOW = 17
MAX_BACKGROUND_WINDOW = 121
FALLBACK_BACKGROUND_WINDOW = 51
FINAL_MASK = "faint_ink_recovery"
MIN_FAINT_OTSU_CUTOFF = 230
MAX_FAINT_SAUVOLA_COVERAGE = 0.30
MIN_RECOVERED_COMPONENT_AREA = 16
RECOVERY_CORE_MARGIN = 6


@dataclass(frozen=True)
class Settings:
    sauvola_window: int = 31
    sauvola_k: float = 0.2
    background_window: int | None = None
    min_component_area: int = 4

    def __post_init__(self):
        windows = (self.sauvola_window,)
        if self.background_window is not None:
            windows += (self.background_window,)
        for window in windows:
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



def estimate_stroke_width(provisional_ink: InkMask, min_area: int) -> float | None:
    """Estimate typical ink thickness from local peaks in a distance map."""
    ink = remove_specks(provisional_ink, min_area)
    distances = cv2.distanceTransform(
        ink.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    ridges = (distances > 0) & (distances == cv2.dilate(distances, STROKE_NEIGHBORS))

    # Ignore the outer 5% of the page to reduce the effect of dark scan edges.
    dy, dx = (max(1, length // 20) for length in ink.shape)
    interior = distances[dy:-dy, dx:-dx]
    # Convert each center-to-background distance to an approximate discrete width.
    widths = 2 * interior[ridges[dy:-dy, dx:-dx]] - 1
    if widths.size < 24:
        return None
    return float(np.median(widths))


def select_background_window(provisional_ink: InkMask, settings: Settings) -> int:
    """Use a fixed override or scale the window to the estimated stroke width."""
    if settings.background_window is not None:
        return settings.background_window

    width = estimate_stroke_width(provisional_ink, settings.min_component_area)
    if width is None:
        return FALLBACK_BACKGROUND_WINDOW

    # Keep the morphological window odd, with the kernel centered on a pixel.
    window = round(width * BACKGROUND_STROKE_SCALE) | 1
    return min(MAX_BACKGROUND_WINDOW, max(MIN_BACKGROUND_WINDOW, window))


def recover_faint_ink(
    gray: GrayImage, window: int, sauvola_ink: InkMask, min_area: int
) -> InkMask:
    """Add background-corrected Otsu strokes when Sauvola misses most candidate ink."""
    smoothed = cv2.GaussianBlur(gray, (0, 0), 0.8)
    corrected = correct_background(smoothed, window)

    # The dark scan frame can skew the threshold and coverage estimate.
    height, width = corrected.shape
    dy, dx = (length // 20 for length in corrected.shape)
    interior = np.s_[dy:height - dy, dx:width - dx]
    cutoff, _ = cv2.threshold(
        corrected[interior], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    if cutoff < MIN_FAINT_OTSU_CUTOFF:
        return sauvola_ink

    candidates = corrected <= cutoff
    candidate_area = np.count_nonzero(candidates[interior])
    overlap = np.count_nonzero(candidates[interior] & sauvola_ink[interior])
    if overlap >= MAX_FAINT_SAUVOLA_COVERAGE * candidate_area:
        return sauvola_ink

    # Add only components with a darker core and enough area to be plausible ink.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8), connectivity=8
    )
    has_core = np.zeros(count, dtype=bool)
    has_core[labels[corrected <= cutoff - RECOVERY_CORE_MARGIN]] = True
    left, top, component_width, component_height, area = stats.T
    clear_of_border = (
        (left > 0) & (top > 0)
        & (left + component_width < width) & (top + component_height < height)
    )
    keep = has_core & clear_of_border & (area >= max(min_area, MIN_RECOVERED_COMPONENT_AREA))
    keep[0] = False  # OpenCV uses label zero for the background.
    return sauvola_ink | keep[labels]


def mask_variants(
    gray: GrayImage,
    settings: Settings,
    *,
    include_baselines: bool = True,
    on_corrected: Callable[[GrayImage], None] | None = None,
) -> Iterator[tuple[str, InkMask]]:
    """Yield the guarded restoration mask and optional benchmark baselines."""
    if include_baselines:
        yield "otsu", otsu(gray)
    provisional_ink = sauvola(gray, settings)
    window = select_background_window(provisional_ink, settings)
    corrected = correct_background(gray, window)
    if on_corrected is not None:
        on_corrected(corrected)
    corrected_mask = sauvola(corrected, settings)
    clean_mask = remove_specks(corrected_mask, settings.min_component_area)
    if include_baselines:
        yield "sauvola", provisional_ink
        yield "background_sauvola", corrected_mask
        yield "background_sauvola_specks", clean_mask
    yield FINAL_MASK, recover_faint_ink(gray, window, clean_mask, settings.min_component_area)


def mask_image(ink: InkMask) -> Image.Image:
    """Conform to the handoff format with black ink and white paper in a 1-bit image."""
    return Image.fromarray(~ink)
