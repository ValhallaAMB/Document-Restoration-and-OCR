"""Create portable CSV manifests for DIBCO and FineBooks scans."""

import argparse
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

from study import write_csv

IMAGE_SUFFIXES = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".webp"}
FINEBOOKS = "finebooks/bhl-impact-gt"
# Google Drive file ID of the archive that unifies DIBCO 2009 to DIBCO 2019 (136 pages).
DIBCO_DRIVE_FILE = "1GdwKqEIAKCtf9LOTCxXSiDi3Z4dnsnKK"
# DIBCO 2017 to DIBCO 2019 (50 pages) form the held-out test set. Earlier contests are for tuning.
TEST_FROM_YEAR = 2017
SPREADSHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELATIONSHIP_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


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
            raise ValueError(
                f"Duplicate page name {key}: {paths[key]}, {path}")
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
        sources["recall_weights"] = index_files(
            args.weights, {".dat"}, "_rweights")
        sources["precision_weights"] = index_files(
            args.weights, {".dat"}, "_pweights")

    keys = set(sources["image"])
    for kind, paths in sources.items():
        if set(paths) != keys:
            raise ValueError(f"Pairing failed for {kind}. Missing {sorted(keys - paths.keys())}. "
                             f"Extra {sorted(paths.keys() - keys)}.")
    if args.expect_pages is not None and len(keys) != args.expect_pages:
        raise ValueError(
            f"Expected {args.expect_pages} pages. Found {len(keys)}.")

    rows = [{"id": key, **{kind: os.path.relpath(paths[key], args.out.parent)
                           for kind, paths in sources.items()}}
            for key in sorted(keys)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    print(f"Paired {len(rows)} pages in {args.out}")


def read_sheet(workbook: Path, name: str) -> list[dict[str, str]]:
    """Read one worksheet of an .xlsx file as header-keyed rows, using only the standard library."""
    with zipfile.ZipFile(workbook) as book:
        sheets = ElementTree.fromstring(
            book.read("xl/workbook.xml")).iter(f"{SPREADSHEET}sheet")
        relation = next((sheet.get(RELATIONSHIP_ID)
                        for sheet in sheets if sheet.get("name") == name), None)
        if relation is None:
            raise ValueError(f"No sheet named {name!r} in {workbook}")
        targets = {item.get("Id"): item.get("Target", "")
                   for item in ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        target = targets[relation]
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            shared = ["".join(text.text or "" for text in item.iter(f"{SPREADSHEET}t"))
                      for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        table = []
        for row in ElementTree.fromstring(book.read(part)).iter(f"{SPREADSHEET}row"):
            cells = {}
            for cell in row.iter(f"{SPREADSHEET}c"):
                column = re.match(r"[A-Z]+", cell.get("r", ""))
                if column is None:
                    raise ValueError(
                        f"Cell without a reference in sheet {name!r} of {workbook}")
                if cell.get("t") == "inlineStr":
                    value = "".join(
                        text.text or "" for text in cell.iter(f"{SPREADSHEET}t"))
                else:
                    stored = cell.find(f"{SPREADSHEET}v")
                    value = stored.text or "" if stored is not None else ""
                    if cell.get("t") == "s" and value:
                        value = shared[int(value)]
                cells[column[0]] = value.strip()
            table.append(cells)
    if not table:
        raise ValueError(f"Sheet {name!r} of {workbook} is empty.")
    header = table[0]
    return [{header[column]: value for column, value in cells.items() if column in header}
            for cells in table[1:] if any(cells.values())]


def download_drive_file(file_id: str, archive: Path) -> None:
    """Fetch a publicly shared Google Drive file. A partial file never takes the final name."""
    import gdown
    from gdown.exceptions import DownloadError

    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(f"{archive.name}.part")
    try:
        gdown.download(id=file_id, output=str(partial), quiet=False)
        partial.replace(archive)
    except DownloadError as error:
        raise ValueError(
            f"Google Drive download failed. Check that the file is shared by link. {error}")
    finally:
        partial.unlink(missing_ok=True)


def extract_pages(archive: Path, pages: Path) -> None:
    """Extract the archive's top-level 'dataset/' folder into a new folder, refusing unsafe paths."""
    with zipfile.ZipFile(archive) as bundle:
        members = [member for member in bundle.infolist()
                   if not member.is_dir()]
        prefix = PurePosixPath(members[0].filename).parts[0] if members else ""
        if not members or any(PurePosixPath(member.filename).parts[0] != prefix for member in members):
            raise ValueError(f"Expected one top-level folder in {archive}")
        pages.mkdir(parents=True, exist_ok=False)
        root = pages.resolve()
        for member in members:
            relative = PurePosixPath(member.filename).relative_to(prefix)
            target = (pages / relative).resolve()
            if member.filename.startswith("/") or ".." in relative.parts or not target.is_relative_to(root):
                raise ValueError(f"Unsafe path in archive: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)


def split_dev_test(rows: list[dict]) -> dict[str, list[dict]]:
    """Tune on the contests before TEST_FROM_YEAR and keep the later contests for the final report."""
    split = {"dev": [], "test": []}
    for row in rows:
        year = re.search(r"\b(?:19|20)\d\d\b", row["contest"])
        if year is None:
            raise ValueError(f"No year in the contest name of page {row['id']}: {row['contest']!r}")
        split["test" if int(year[0]) >= TEST_FROM_YEAR else "dev"].append(row)
    return split


# Download the unified DIBCO archive from Google Drive and write one manifest per contest.
def prepare_dibco_drive(args) -> None:
    if args.out.exists():
        raise ValueError(f"Choose a new output folder: {args.out}")
    # A downloaded zip is only needed until extraction, so it is deleted afterwards even on failure.
    # A zip given with --archive belongs to the user and is left in place.
    downloaded = args.archive is None
    archive = args.out.with_name(
        f"{args.out.name}.zip") if downloaded else args.archive
    pages = args.out / "pages"
    try:
        if downloaded:
            download_drive_file(args.drive_id, archive)
        if not zipfile.is_zipfile(archive):
            raise ValueError(f"Not a zip archive: {archive}")
        with archive.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        extract_pages(archive, pages)
    finally:
        if downloaded:
            archive.unlink(missing_ok=True)

    # The spreadsheet is the authority for page IDs, file names and contests.
    sheet = read_sheet(pages / "dibco_dataset.xlsx", "Data")
    rows = []
    for entry in sheet:
        page_id = entry.get("ID", "").removesuffix(".0")
        files = {"image": pages / entry.get("Image file", ""), "mask": pages / entry.get("GT file", ""),
                 "weights": pages / "weights" / f"{page_id}_weights.npz"}
        missing = [str(path) for path in files.values() if not path.is_file()]
        if not page_id or missing:
            raise ValueError(
                f"Incomplete page {page_id or '?'} in the spreadsheet. Missing {missing}.")
        weights = os.path.relpath(files["weights"], args.out)
        rows.append({"id": page_id,
                     "image": os.path.relpath(files["image"], args.out),
                     "mask": os.path.relpath(files["mask"], args.out),
                     "recall_weights": weights, "precision_weights": weights,
                     "contest": entry["Contest"], "type": entry["Type"]})

    extracted = {path.stem for path in pages.iterdir(
    ) if path.suffix.lower() in IMAGE_SUFFIXES}
    listed = {Path(row[field]).stem for row in rows for field in (
        "image", "mask")}
    if extracted != listed:
        raise ValueError(f"Spreadsheet and files disagree. Unlisted {sorted(extracted - listed)}. "
                         f"Absent {sorted(listed - extracted)}.")
    if args.expect_pages is not None and len(rows) != args.expect_pages:
        raise ValueError(
            f"Expected {args.expect_pages} pages. Found {len(rows)}.")

    manifests = {"all": rows, **split_dev_test(rows)}
    for row in rows:
        slug = re.sub(r"[^a-z0-9]+", "-", row["contest"].casefold()).strip("-")
        manifests.setdefault(slug, []).append(row)
    for name, group in manifests.items():
        write_csv(args.out / f"{name}.csv", group)

    (args.out / "source.json").write_text(json.dumps({
        "google_drive_file": None if args.archive else args.drive_id,
        "archive": archive.name, "archive_sha256": digest,
        "manifests": {f"{name}.csv": len(group) for name, group in manifests.items()},
        "weights": "Raw BinEvalWeights recall and precision matrices in one .npz per page.",
    }, indent=2) + "\n", encoding="utf-8")
    for name, group in manifests.items():
        print(f"{len(group):4d} pages in {args.out / f'{name}.csv'}")


# Create a new folder with selected FineBooks scans and transcripts.
def prepare_finebooks(args) -> None:
    import duckdb
    from huggingface_hub import HfApi, hf_hub_download

    if args.count < 1:
        raise ValueError("Request at least one page.")
    if args.out.exists():
        raise ValueError(f"Choose a new output folder: {args.out}")

    revision = HfApi(token=False).dataset_info(
        FINEBOOKS, revision=args.revision).sha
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
        raise ValueError(
            f"Book {args.book} has {len(eligible)} eligible pages. Requested {args.count}.")
    selected = [eligible[(2 * index + 1) * len(eligible) // (2 * args.count)]
                for index in range(args.count)]
    downloads = [hf_hub_download(filename=filename, **options)
                 for filename, _, _ in selected]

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

    dibco = commands.add_parser(
        "dibco", help="Pair extracted images, masks, and optional weights.")
    dibco.add_argument("--images", type=Path, required=True)
    dibco.add_argument("--masks", type=Path, required=True)
    dibco.add_argument("--weights", type=Path)
    dibco.add_argument("--expect-pages", type=int)
    dibco.add_argument("--out", type=Path, required=True,
                       help="Path to the output CSV manifest.")
    dibco.set_defaults(run=prepare_dibco)

    drive = commands.add_parser(
        "dibco-drive", help="Download the unified DIBCO archive from Google Drive.")
    drive.add_argument("--drive-id", default=DIBCO_DRIVE_FILE,
                       help="Google Drive file ID of the zip archive.")
    drive.add_argument("--archive", type=Path,
                       help="Use a local copy of the zip instead of downloading. It is not deleted.")
    drive.add_argument("--expect-pages", type=int, default=136)
    drive.add_argument("--out", type=Path, default=Path("data/dibco-unified"),
                       help="New folder for the pages and one CSV manifest per contest.")
    drive.set_defaults(run=prepare_dibco_drive)

    finebooks = commands.add_parser(
        "finebooks", help="Download only the selected scans and transcripts.")
    finebooks.add_argument("--book", required=True,
                           help="FineBooks BarCode / Internet Archive book ID.")
    finebooks.add_argument("--count", type=int, required=True)
    finebooks.add_argument("--revision", default="main")
    finebooks.add_argument("--cache", type=Path,
                           default=Path("data/hub-cache"))
    finebooks.add_argument("--out", type=Path, required=True,
                           help="New folder for selected pages.")
    finebooks.set_defaults(run=prepare_finebooks)

    args = parser.parse_args()
    try:
        args.run(args)
    except ImportError as error:
        parser.exit(
            1, f"Install requirements-data.txt for downloads. {error}\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
