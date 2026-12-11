"""Phase 4: apply fixed Tesseract settings and measure recognition errors."""

import hashlib
import os
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import jiwer
import pytesseract
from PIL import Image

NORMALIZATION = "Apply NFKC and collapse whitespace. Preserve case, punctuation and hyphens."


# Returns a cleaned string
def normalize(text: str) -> str:
    # NFKC expands presentation ligatures such as "ﬁ" and "①" to "fi" and "1".
    return " ".join(unicodedata.normalize("NFKC", text).split())


def score_text(reference: str, prediction: str) -> dict:
    reference, prediction = normalize(reference), normalize(prediction)

    # Reject empty or unknown glyphs
    if not reference or "\ufffd" in reference:
        raise ValueError("Use a nonempty reference without unknown glyphs (U+FFFD).")

    # Finds the fewest character edits needed to align the strings (character error rate - CER)
    characters = jiwer.process_characters(reference, prediction)
    # Finds the fewest word edits needed to align the strings (word error rate - WER)
    words = jiwer.process_words(reference, prediction)

    return {
        "character_errors": characters.substitutions + characters.deletions + characters.insertions,
        "reference_characters": len(reference),
        "word_errors": words.substitutions + words.deletions + words.insertions,
        "reference_words": len(reference.split()),
        "cer": characters.cer,
        "wer": words.wer,
    }


def configure_tesseract(executable: str, language: str) -> dict:
    """Validate the executable and record the exact installed language model."""
    path = shutil.which(executable) or (executable if Path(executable).is_file() else None)
    if path is None:
        raise ValueError("Install Tesseract 5 or pass --tesseract with its full executable path.")
    path = str(Path(path).resolve())
    pytesseract.pytesseract.tesseract_cmd = path
    version = subprocess.check_output([path, "--version"], encoding="utf-8", errors="replace")
    version_line = version.splitlines()[0].strip()
    if not re.match(r"tesseract\s+v?5\.", version_line, re.IGNORECASE):
        raise ValueError(f"Expected Tesseract 5. Found {version_line}.")

    output = subprocess.check_output([path, "--list-langs"], encoding="utf-8", errors="replace")
    heading, *languages = output.strip().splitlines()
    requested = language.split("+")
    if not set(requested).issubset({name.strip() for name in languages}):
        raise ValueError(f"Install the requested Tesseract language data: {language}")

    # Tesseract 5 usually includes its effective tessdata directory in this heading.
    quoted_directory = re.search(r'"([^"]+)"', heading)
    directory = Path(quoted_directory[1] if quoted_directory else
                     os.environ.get("TESSDATA_PREFIX", Path(path).parent / "tessdata"))
    model_hashes = {
        name: hashlib.sha256((directory / f"{name}.traineddata").read_bytes()).hexdigest()
        for name in requested
    }
    return {"executable": path, "version": version_line, "model_sha256": model_hashes}


# Recognises text from a single image using Tesseract OCR 
def recognize(image: Image.Image, language: str, psm: int, dpi: int) -> str:
    # OEM 1 selects the LSTM recognizer. A fixed DPI keeps scale metadata consistent.
    return pytesseract.image_to_string(
        image, lang=language, config=f"--oem 1 --psm {psm} --dpi {dpi}", timeout=120
    )
