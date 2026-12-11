"""Create portable CSV manifests for DIBCO and FineBooks scans."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from study import write_csv

IMAGE_SUFFIXES = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".webp"}
FINEBOOKS = "finebooks/bhl-impact-gt"


# Search through folders and returns the normalised filename and path
def index_files(folder: Path, extensions: set[str], suffix: str) -> dict[str, Path]:
    """Pair by normalized filename stem because scans and masks can use different formats."""
    if not folder.is_dir():
        raise ValueError(f"Missing folder: {folder}")
    paths = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        stem = path.stem.casefold()
        if suffix and not stem.endswith(suffix):
            continue
        key = re.sub(r"[_ -]?gt$", "", stem.removesuffix(suffix)).rstrip("_ -")
        if key in paths:
            raise ValueError(f"Duplicate page name {key}: {paths[key]}, {path}")
        paths[key] = path
    if not paths:
        raise ValueError(f"No matching files in {folder}")
    return paths


# Create a CSV manifest for DIBCO or FineBooks scans and transcripts.
def prepare_dibco(args) -> None:
    sources = {
        "image": index_files(args.images, IMAGE_SUFFIXES, ""),
        "mask": index_files(args.masks, IMAGE_SUFFIXES, ""),
    }
    if args.weights:
        sources["recall_weights"] = index_files(args.weights, {".dat"}, "_rweights")
        sources["precision_weights"] = index_files(args.weights, {".dat"}, "_pweights")

    keys = set(sources["image"])
    for kind, paths in sources.items():
        if set(paths) != keys:
            raise ValueError(f"Pairing failed for {kind}. Missing {sorted(keys - paths.keys())}. "
                             f"Extra {sorted(paths.keys() - keys)}.")
    if args.expect_pages is not None and len(keys) != args.expect_pages:
        raise ValueError(f"Expected {args.expect_pages} pages. Found {len(keys)}.")

    rows = [{"id": key, **{kind: os.path.relpath(paths[key], args.out.parent)
                           for kind, paths in sources.items()}}
            for key in sorted(keys)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    print(f"Paired {len(rows)} pages in {args.out}")


# Create a new folder with selected FineBooks scans and transcripts.
def prepare_finebooks(args) -> None:
    import duckdb
    from huggingface_hub import HfApi, hf_hub_download

    if args.count < 1:
        raise ValueError("Request at least one page.")
    if args.out.exists():
        raise ValueError(f"Choose a new output folder: {args.out}")

    revision = HfApi(token=False).dataset_info(FINEBOOKS, revision=args.revision).sha
    options = {"repo_id": FINEBOOKS, "repo_type": "dataset", "revision": revision,
               "cache_dir": args.cache, "token": False}
    metadata = hf_hub_download(filename="metadata.parquet", **options)
    with duckdb.connect() as database:
        candidates = database.execute(
            "SELECT file_name, text, PageID FROM read_parquet(?) WHERE BarCode = ? ORDER BY file_name",
            [metadata, args.book],
        ).fetchall()

    # Filter against the reference before OCR and take one page from each equal-sized interval.
    eligible = [(filename, text, page_id) for filename, text, page_id in candidates
                if text and page_id is not None and "\ufffd" not in text and len(text.split()) >= 40]
    if len(eligible) < args.count:
        raise ValueError(f"Book {args.book} has {len(eligible)} eligible pages. Requested {args.count}.")
    selected = [eligible[(2 * index + 1) * len(eligible) // (2 * args.count)]
                for index in range(args.count)]
    downloads = [hf_hub_download(filename=filename, **options) for filename, _, _ in selected]

    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for (filename, text, page_id), downloaded in zip(selected, downloads):
        image = Path("images") / f"{page_id}{Path(filename).suffix}"
        transcript = Path("transcripts") / f"{page_id}.txt"
        (args.out / image).parent.mkdir(exist_ok=True)
        (args.out / transcript).parent.mkdir(exist_ok=True)
        shutil.copyfile(downloaded, args.out / image)
        (args.out / transcript).write_text(text, encoding="utf-8", newline="\n")
        rows.append({"id": page_id, "image": image.as_posix(), "transcript": transcript.as_posix(),
                     "book": args.book, "hub_path": filename, "revision": revision})

    write_csv(args.out / "manifest.csv", rows)
    (args.out / "source.json").write_text(json.dumps({
        "dataset": FINEBOOKS, "revision": revision, "book": args.book, "pages": [row["id"] for row in rows],
        "selection": "Nonempty text, no unknown glyph, at least 40 words. Midpoints in filename order.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} pages and their transcripts in {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="dataset", required=True)

    dibco = commands.add_parser("dibco", help="Pair extracted images, masks, and optional weights.")
    dibco.add_argument("--images", type=Path, required=True)
    dibco.add_argument("--masks", type=Path, required=True)
    dibco.add_argument("--weights", type=Path)
    dibco.add_argument("--expect-pages", type=int)
    dibco.add_argument("--out", type=Path, required=True, help="Path to the output CSV manifest.")
    dibco.set_defaults(run=prepare_dibco)

    finebooks = commands.add_parser("finebooks", help="Download only the selected scans and transcripts.")
    finebooks.add_argument("--book", required=True, help="FineBooks BarCode / Internet Archive book ID.")
    finebooks.add_argument("--count", type=int, required=True)
    finebooks.add_argument("--revision", default="main")
    finebooks.add_argument("--cache", type=Path, default=Path("data/hub-cache"))
    finebooks.add_argument("--out", type=Path, required=True, help="New folder for selected pages.")
    finebooks.set_defaults(run=prepare_finebooks)

    args = parser.parse_args()
    try:
        args.run(args)
    except ImportError as error:
        parser.exit(1, f"Install requirements-data.txt for FineBooks preparation. {error}\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
