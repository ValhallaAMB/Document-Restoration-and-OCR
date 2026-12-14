"""Run one page, a binarization benchmark, or an OCR experiment from PowerShell."""

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from benchmark import (
    DIBCO_FIELDS,
    read_ground_truth,
    read_weights,
    score_official,
    score_pixels,
    score_spatial,
)
from imaging import (
    Settings,
    correct_background,
    grayscale,
    load_page,
    mask_image,
    mask_variants,
)

WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{index}" for prefix in ("COM", "LPT") for index in range(1, 10)
}


def read_manifest(path: Path, input_fields: tuple[str, ...]) -> list[dict]:
    """Resolve input paths relative to the manifest so both teammates can use it."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"id", *input_fields}.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must include these columns: id, {', '.join(input_fields)}.")
        pages = list(reader)
    if not pages:
        raise ValueError("Manifest must have at least one data row.")

    used_ids = set()
    for row in pages:
        page_id = (row["id"] or "").strip()
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", page_id)
                or page_id.upper() in WINDOWS_RESERVED_NAMES
                or page_id.casefold() in used_ids):
            raise ValueError(f"Use a unique, file-safe ID for each page: {page_id!r}")
        used_ids.add(page_id.casefold())
        row["id"] = page_id
        for field in input_fields:
            input_path = path.parent / (row[field] or "").strip()
            if not input_path.is_file():
                raise ValueError(f"Missing {field} file for {page_id}: {input_path}")
            row[field] = input_path
    return pages


def create_run(out: Path) -> None:
    if out.exists():
        raise ValueError(f"Choose a new output folder: {out}")
    out.mkdir(parents=True, exist_ok=False)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_mask(out: Path, page_id: str, variant: str, image: Image.Image) -> Path:
    folder = out / "masks" / variant
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{page_id}.png"
    image.save(path)
    return path


def quick_page(args, settings: Settings) -> None:
    page = load_page(args.image)
    create_run(args.out)
    gray = grayscale(page)
    page.save(args.out / "original.png")
    Image.fromarray(gray).save(args.out / "grayscale.png")
    corrected = correct_background(gray, settings.background_window)
    Image.fromarray(corrected).save(args.out / "background_corrected.png")
    for name, ink in mask_variants(gray, settings):
        save_mask(args.out, "page", name, mask_image(ink))


def binarization_run(args, settings: Settings) -> None:
    fields = ("image", "mask")
    if args.dibco_metrics and not args.dibco_metrics.is_file():
        raise ValueError(f"Evaluator executable not found: {args.dibco_metrics}")
    if args.dibco_weights or args.dibco_metrics:
        fields += ("recall_weights", "precision_weights")
    pages = read_manifest(args.manifest, fields)
    if args.dibco_metrics and any(page[field].suffix.lower() != ".dat"
                                  for page in pages for field in ("recall_weights", "precision_weights")):
        raise ValueError("DIBCO_metrics.exe needs .dat weight files. Use --dibco-weights for .npz weights.")
    create_run(args.out)
    rows = []
    for page in pages:
        reference = read_ground_truth(page["mask"])
        gray = grayscale(load_page(page["image"]))

        recall = np.empty([])
        precision = np.empty([])
        if args.dibco_weights:
            recall = read_weights(page["recall_weights"], reference.shape, "recall")
            precision = read_weights(page["precision_weights"], reference.shape, "precision")
        for name, ink in mask_variants(gray, settings):
            result = score_pixels(reference, ink)
            saved = save_mask(args.out, page["id"], name, mask_image(ink))
            if args.dibco_metrics:
                # Legacy DIBCO builds support BMP reliably. Keep PNG for the team's handoff.
                bmp = saved.with_suffix(".bmp")
                mask_image(ink).convert("RGB").save(bmp)
                try:
                    result.update(score_official(args.dibco_metrics, page["mask"], bmp,
                                                 page["recall_weights"], page["precision_weights"]))
                finally:
                    bmp.unlink()
            if args.dibco_weights:
                result.update(score_spatial(reference, ink, recall, precision))
            rows.append({"id": page["id"], "variant": name, **result})

    metrics = DIBCO_FIELDS if args.dibco_weights or args.dibco_metrics else ("f_measure_pct", "psnr_db")
    # Every page has equal weight in the benchmark averages.
    summary = [{"variant": name, "pages": len(group),
                **{metric: mean(row[metric] for row in group) for metric in metrics}}
               for name, group in group_variants(rows).items()]
    write_csv(args.out / "per_page.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    evaluator = {"name": "Python F-measure and PSNR"}
    if args.dibco_metrics:
        evaluator = {"name": "DIBCO_metrics.exe", "sha256": sha256(args.dibco_metrics)}
    if args.dibco_weights:
        evaluator = {"name": "Python DIBCO scoring with benchmark weights"}
    write_run_info(args, settings, evaluator=evaluator)


# Group rows by variant (ink mask type) for summary statistics.
def group_variants(rows: list[dict]) -> dict:
    groups = {}
    for row in rows:
        groups.setdefault(row["variant"], []).append(row)
    return groups


def ocr_run(args, settings: Settings) -> None:
    from recognition import (
        NORMALIZATION,
        configure_tesseract,
        normalize,
        recognize,
        score_text,
    )

    # Read the manifest and validate that each page has a nonempty reference with no unknown glyphs.
    pages = read_manifest(args.manifest, ("image", "transcript"))
    references = {}
    for page in pages:
        reference = page["transcript"].read_text(encoding="utf-8-sig")
        if not normalize(reference) or "\ufffd" in reference:
            raise ValueError(f"Page {page['id']} must have a nonempty reference with no unknown glyphs.")
        references[page["id"]] = reference

    # Configure Tesseract and record the exact installed language model.
    engine = configure_tesseract(args.tesseract, args.lang)
    create_run(args.out)
    rows = []
    for item in pages:
        page_id = item["id"]
        original = load_page(item["image"])
        images = {"original": original}

        # Generate the ink masks for each variant and save them to disk.
        for name, ink in mask_variants(grayscale(original), settings):
            images[name] = mask_image(ink)

        # Recognize text from each variant and score it against the reference transcript.
        baseline = {}
        for name, image in images.items():
            if name != "original":
                save_mask(args.out, page_id, name, image)
            text = recognize(image, args.lang, args.psm, args.dpi)
            folder = args.out / "predictions" / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{page_id}.txt").write_text(text, encoding="utf-8")
            score = score_text(references[page_id], text)

            if name == "original":
                baseline = score
            rows.append({"id": page_id, "variant": name, **score,
                         "cer_delta_pp": 100 * (score["cer"] - baseline["cer"]),
                         "wer_delta_pp": 100 * (score["wer"] - baseline["wer"])})

    # Compute summary statistics for each variant and save them to disk.
    summary = []
    original_cer, original_wer = 0.0, 0.0
    for name, group in group_variants(rows).items():
        # Sum edit counts before dividing to compute corpus-level CER and WER.
        cer = sum(row["character_errors"] for row in group) / sum(row["reference_characters"] for row in group)
        wer = sum(row["word_errors"] for row in group) / sum(row["reference_words"] for row in group)
        if name == "original":
            original_cer, original_wer = cer, wer
        summary.append({"variant": name, "pages": len(group), "cer": cer, "wer": wer,
                        "cer_delta_pp": 100 * (cer - original_cer), "wer_delta_pp": 100 * (wer - original_wer)})
    write_csv(args.out / "per_page.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    write_run_info(args, settings, tesseract=engine, language=args.lang, psm=args.psm,
                   dpi=args.dpi, oem=1, normalization=NORMALIZATION)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_run_info(args, settings: Settings, **details) -> None:
    packages = ["numpy", "Pillow", "opencv-python-headless", "scikit-image"]
    if args.command == "ocr":
        packages += ["pytesseract", "jiwer"]
    metadata = {
        "mode": args.command, "manifest": args.manifest.name, "manifest_sha256": sha256(args.manifest),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {package: version(package) for package in packages},
        "image_settings": asdict(settings), **details,
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    # Create the main command-line parser.
    parser = argparse.ArgumentParser(description=__doc__)
    # Require a subcommand.
    commands = parser.add_subparsers(dest="command", required=True)
    # Set up the single-page command.
    single = commands.add_parser("page", help="Save four masks for one scan.")
    single.add_argument("image", type=Path)
    single.set_defaults(run=quick_page)
    
    # Set up the binarization benchmark command.
    pixels = commands.add_parser("binarization", help="Score masks against pixel references.")
    pixels.add_argument("manifest", type=Path)
    # Allow at most one DIBCO scoring option.
    evaluator = pixels.add_mutually_exclusive_group()
    evaluator.add_argument("--dibco-weights", action="store_true", help="Score all four metrics in Python.")
    evaluator.add_argument("--dibco-metrics", type=Path, metavar="EXE", help="Run the DIBCO executable.")
    pixels.set_defaults(run=binarization_run)
    
    # Set up the OCR command and its Tesseract options.
    ocr = commands.add_parser("ocr", help="Score Tesseract text against transcriptions.")
    ocr.add_argument("manifest", type=Path)
    ocr.add_argument("--tesseract", default="tesseract", help="Tesseract executable or full path.")
    ocr.add_argument("--lang", default="eng")
    ocr.add_argument("--psm", type=int, default=3, choices=(3, 4, 6, 11))
    ocr.add_argument("--dpi", type=int, default=300)
    ocr.set_defaults(run=ocr_run)
    
    for command in (single, pixels, ocr):
        command.add_argument("--out", type=Path, required=True, help="New folder for output.")
        command.add_argument("--sauvola-window", type=int, default=31)
        command.add_argument("--sauvola-k", type=float, default=0.2)
        command.add_argument("--background-window", type=int, default=51)
        command.add_argument("--min-component-area", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.command == "ocr" and args.dpi < 1:
            raise ValueError("DPI must be positive.")
        settings = Settings(args.sauvola_window, args.sauvola_k,
                            args.background_window, args.min_component_area)
        args.run(args, settings)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved results in {args.out}")
    

if __name__ == "__main__":
    main()
