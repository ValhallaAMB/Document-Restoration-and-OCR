# Analysis of degraded and historical document images

## Project overview

This Python command-line project cleans degraded scans of printed and handwritten documents. It tests which preprocessing steps produce cleaner text masks and whether those steps help optical character recognition (OCR) read historical print.

- **Image processing** produces four black-and-white masks from each scan. The variants use Otsu thresholding, Sauvola thresholding, stroke-scaled background correction, and speck removal.
- **Mask evaluation** compares predicted pixels with DIBCO reference masks and reports F-measure, PSNR, pseudo-F-measure, and DRD. The last two are available in weighted scoring mode.
- **OCR evaluation** compares Tesseract's output from the original scan and each processed mask against FineBooks reference transcriptions. It reports character error rate (CER) and word error rate (WER).

The single-page command saves intermediate images and masks. Benchmark runs save masks, scores, and settings. OCR runs also save the raw recognized text. Input datasets and run outputs are stored locally.

### Tools and libraries

The project was developed and verified on Windows with **64-bit Python 3.14.8**. OCR verification used **Tesseract 5.5.3** with the English model from **tessdata_fast 4.1.0**. Python dependencies are pinned in [requirements.txt](requirements.txt) and [requirements-data.txt](requirements-data.txt).

| Phase | Libraries and their jobs |
|---|---|
| 1 | Pillow decodes and saves images. NumPy stores pixel arrays. scikit-image implements Otsu and Sauvola. |
| 2 | OpenCV estimates the paper background and labels connected components. The headless package is sufficient for saved images. |
| 3 | NumPy counts pixel errors and reads reference weights. OpenCV applies DRD's neighborhood weights. |
| 4 | Tesseract 5 performs OCR. `pytesseract` calls it and JiWER computes edit counts. `huggingface_hub` and DuckDB fetch the selected FineBooks pages and read the Parquet metadata. |

## Setup on Windows

### Python and the virtual environment

Install 64-bit Python 3.14 and open PowerShell in the repository root. Run these commands to create and activate `.venv`, install the project dependencies, and check the command line. [Python for Windows](https://www.python.org/downloads/windows/) · [Python virtual environments](https://docs.python.org/3.14/library/venv.html)

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python study.py --help
```

Run the activation command again when you open a new PowerShell window. In Windows **Command Prompt**, activate with this command.

```cmd
.venv\Scripts\activate.bat
```

If PowerShell blocks script activation, use `.\.venv\Scripts\python.exe` in place of `python` in the setup and workflow commands. In VS Code, you can select that executable as the project interpreter.

To download the FineBooks sample pages or the unified DIBCO archive from Google Drive with `prepare_data.py`, install the additional dependencies in the active environment.

```powershell
python -m pip install -r requirements-data.txt
python prepare_data.py --help
```

### Tesseract for OCR

Install Tesseract 5 with English enabled for OCR runs. Adjust the example path if you installed Tesseract elsewhere. Run the two checks below and look for `eng` in the language list. Use the same PowerShell window for the OCR commands in the workflow so they can reuse `$tess`. [Windows installer](https://github.com/UB-Mannheim/tesseract/wiki#tesseract-installer-for-windows) · [English model used for verification](https://github.com/tesseract-ocr/tessdata_fast/blob/4.1.0/eng.traineddata)

```powershell
$tess = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
& $tess --version
& $tess --list-langs
```

## Project workflow

See [WORKFLOW.md](WORKFLOW.md) for Phases 1–5 and the commands to prepare datasets, process a scan, and run the mask and OCR benchmarks.
