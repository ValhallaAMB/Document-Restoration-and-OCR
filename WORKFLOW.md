# Project workflow

Run the PowerShell commands from the repository root with the virtual environment active. Set `$tess` using the README before running OCR. [Windows setup](README.md#setup-on-windows) · [Tesseract setup](README.md#tesseract-for-ocr)

## Phase 1 · Read a scan and threshold it

1. **Read and convert.** In [`imaging.py`](imaging.py), `load_page()` opens the scan and `grayscale()` produces a two-dimensional NumPy array of 8-bit brightness values. The row and column of each pixel stay the same. This connects to _Image Acquisition_ and _Point Operations_ in your notes.
2. **Use one threshold for the Otsu baseline.** In `otsu()`, `threshold_otsu(gray)` chooses a threshold from the page histogram. The comparison `gray <= threshold_otsu(gray)` returns a Boolean array. `True` marks dark foreground ink. A uniform page returns an empty mask. The mask benchmark runs this baseline.
3. **Use local thresholds.** In `sauvola()`, the brightness mean and standard deviation around each pixel produce a threshold for that pixel. Start with a 31-pixel square window, `k=0.2` and `r=128` on 8-bit grayscale. The window is odd so it has a center pixel. [scikit-image example](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_niblack_sauvola.html)

Run one development scan. Use the path to your own scan, or use `P01.bmp` after preparing DIBCO 2009 in Phase 3. The command saves `original.png`, `grayscale.png`, `background_corrected.png`, and the final mask at `masks/faint_ink_recovery/page.png`. Pick a new `--out` folder for each run.

```powershell
$scan = 'data/verification/dibco09/images/DIBCO2009_Test_images-printed/P01.bmp'
python study.py page $scan --out runs/my-first-page
```

## Phase 2 · Restore the scan with the guarded hybrid

1. **Estimate stroke thickness.** `estimate_stroke_width()` starts with the grayscale Sauvola mask and filters out small components. The distance map measures how far each ink pixel is from the nearest background pixel. The function samples the local peaks in the page interior and takes the median of their estimated widths. `select_background_window()` uses roughly five times that width and keeps the window odd and between 17 and 121 pixels. If fewer than 24 width samples are available, it uses 51 pixels.
2. **Estimate the paper brightness.** `correct_background()` applies grayscale closing with the selected square window. Closing is dilation followed by erosion. For dark ink on lighter paper, it fills dark structures small enough for the kernel. Dividing the original grayscale by this estimate makes a pixel close to its local paper brightness approach white. Float arithmetic keeps the division precise, then clipping and rounding convert back to 8-bit. [OpenCV morphology](https://docs.opencv.org/4.x/d3/dbe/tutorial_opening_closing_hats.html)
3. **Build the base mask.** Run Sauvola on the corrected grayscale image. `remove_specks()` joins foreground pixels using 8-connectivity, so diagonals count as connected. It keeps components with at least four pixels by default. Filtering can erase small punctuation or dots.
4. **Check for faint ink.** `recover_faint_ink()` makes a separate candidate from the original grayscale scan. It applies light Gaussian smoothing (`sigma=0.8`), corrects the background using the same window, and computes the Otsu cutoff after excluding the outer 5% on each side. Recovery is enabled when the cutoff is at least 230 on the 8-bit scale and the clean Sauvola mask covers less than 30% of the candidate ink in that interior.
5. **Save the final mask.** If the guard opens, recover 8-connected components with at least 16 pixels (or the configured area if higher), at least one pixel six levels darker than the Otsu cutoff, and no contact with the page border. Combine them with the clean Sauvola mask using logical OR. If either condition fails, save the clean Sauvola mask as the final result.

To set the background window to 51 pixels, pass `--background-window 51` to `page` or `binarization`. In benchmark metadata, a `null` value for `image_settings.background_window` means the window was estimated per page.

```powershell
python study.py page $scan --background-window 51 --out runs/background-fixed-51
```

## Phase 3 · Score the masks

1. **Match pages.** [`prepare_data.py`](prepare_data.py) pairs each scan with a ground-truth mask by file stem. Its CSV paths are relative to the CSV location. [`study.py`](study.py) checks that files exist. [`benchmark.py`](benchmark.py) checks binary ground truth and matching dimensions.
2. **Count pixel errors.** `score_pixels()` counts true positives (correct ink), false positives (extra ink), false negatives (missing ink), and true negatives (correct paper). F-measure balances ink precision and recall. PSNR is in decibels and increases as fewer pixels differ.
3. **Use the benchmark weights.** `score_spatial()` computes pseudo-F-measure from weighted precision and recall. DRD weights the local distortion around each changed pixel and normalizes by the number of mixed 8-by-8 reference blocks. Higher F-measure, pseudo-F-measure and PSNR are better. Lower DRD is better. The Python scorer matched all four published values for the benchmark's `PR` sample at four decimal places. [DIBCO 2017 paper, Section III](https://users.iit.demokritos.gr/~bgat/08270159.pdf) · [Reference implementation](https://github.com/kzagoris/DibcoEvaluation/blob/master/Externals/DIBCO_metrics.m)
4. **Compare with the baselines.** `binarization` evaluates the guarded mask alongside plain Otsu, plain Sauvola, corrected Sauvola, and corrected Sauvola with speck removal. The last baseline shows which pixels the faint-ink guard adds to the final mask.

### Unified DIBCO archive from Google Drive

One command downloads a 304 MB zip with all 136 pages of DIBCO 2009 to DIBCO 2019, extracts it to `data/dibco-unified/pages/`, and writes `all.csv` plus one manifest per contest, such as `dibco-2009.csv` and `dibco-2017.csv`. DIBCO 2019 has two manifests, `dibco-2019-track-a.csv` and `dibco-2019-track-b.csv`. Track B holds papyri, so report the two tracks separately. `dev.csv` holds the 86 pages of DIBCO 2009 to H-DIBCO 2016 and `test.csv` the 50 pages of DIBCO 2017 to DIBCO 2019. Tune settings on `dev.csv` only, and run `test.csv` once after freezing them. Each page includes its ground truth and a `.npz` file of recall and precision weights, so `--dibco-weights` works for every contest. The zip is deleted after extraction. `source.json` records its SHA-256. To use a copy you already have, pass `--archive path/to/zip`. That file is kept. This replaces the manual downloads and 7-Zip steps below. `--dibco-metrics` still needs the organizers' `.dat` weights.

```powershell
python prepare_data.py dibco-drive
python study.py binarization data/dibco-unified/dev.csv --dibco-weights --out runs/pixel-dev
```

Each binarization run also saves `examples/best.png`, `examples/average.png` and `examples/worst.png`. They show the guarded restoration on the pages with the highest, closest-to-mean and lowest F-measure for that method. Each image shows the original, the ground truth, the mask and an error map side by side, with the page's scores below. The error map draws correct ink black, extra ink red and missed ink blue. A run with fewer than three pages saves only the distinct pages, so one page gives only `best.png`. `run.json` records the chosen page IDs.

### DIBCO 2009 development run

The development set contains ten pages. Create a downloads folder and save the four archives from the organizers there. The extraction commands use 7-Zip. Adjust `$sevenZip` if you installed it elsewhere. [DIBCO 2009 archives](https://users.iit.demokritos.gr/~bgat/DIBCO2009/benchmark/) · [7-Zip](https://7-zip.org/)

```powershell
New-Item -ItemType Directory -Force 'data/downloads' | Out-Null
```

After downloading the archives, extract the scans and reference masks, prepare the manifest, then run the benchmark.

```powershell
$sevenZip = 'C:\Program Files\7-Zip\7z.exe'
& $sevenZip x 'data/downloads/DIBCO2009_Test_images-printed.rar' '-odata/verification/dibco09/images'
& $sevenZip x 'data/downloads/DIBC02009_Test_images-handwritten.rar' '-odata/verification/dibco09/images'
& $sevenZip x 'data/downloads/DIBCO2009-GT-Test-images_printed.rar' '-odata/verification/dibco09/masks'
& $sevenZip x 'data/downloads/DIBCO2009-GT-Test-images_handwritten.rar' '-odata/verification/dibco09/masks'

python prepare_data.py dibco --images data/verification/dibco09/images --masks data/verification/dibco09/masks --expect-pages 10 --out data/verification/dibco09/development.csv
python study.py binarization data/verification/dibco09/development.csv --out runs/pixel-dev
Import-Csv runs/pixel-dev/summary.csv | Format-Table
```

`per_page.csv` keeps the confusion counts and per-page scores. `summary.csv` averages each metric across pages. Both also report precision and recall. Low precision means extra ink such as stains or bleed-through, and low recall means missed ink such as faint strokes. They explain the F-measure but are not DIBCO ranking measures. When the manifest has a `contest` column, `summary_by_contest.csv` gives the same averages for each contest.

### DIBCO 2017 test run

Save the following three archives in `data/downloads/`. DIBCO 2017 has 10 handwritten and 10 printed test pages. **Run the test command after freezing your settings with your teammate.** H-DIBCO 2018 is available as an optional handwriting test. [DIBCO 2017 archives](https://vc.ee.duth.gr/dibco2017/benchmark/) · [H-DIBCO 2018 archives](https://vc.ee.duth.gr/h-dibco2018/benchmark/) · [DIBCO 2019 evaluator](https://github.com/kzagoris/DibcoEvaluation)

```powershell
$sevenZip = 'C:\Program Files\7-Zip\7z.exe'
& $sevenZip x 'data/downloads/DIBCO2017_Dataset.7z' '-odata/dibco2017'
& $sevenZip x 'data/downloads/DIBCO2017_GT.7z' '-odata/dibco2017'
& $sevenZip x 'data/downloads/EvalWeights.7z' '-odata/dibco2017'

python prepare_data.py dibco --images data/dibco2017/Dataset --masks data/dibco2017/GT --weights data/dibco2017/EvalWeights --expect-pages 20 --out data/dibco2017/test.csv
python study.py binarization data/dibco2017/test.csv --dibco-weights --out runs/dibco2017-final
```

For an independent check with the organizers' Windows executable, extract `DIBCO_metrics.zip` and install **MATLAB Runtime R2015b (9.0), 64-bit**, as specified in that archive's installer readme. Run its included `PR` example first. Then replace `--dibco-weights` with `--dibco-metrics 'path/to/DIBCO_metrics.exe'` and choose a new output folder. The MATLAB Runtime is only needed for the legacy executable. [DIBCO metrics archive](https://vc.ee.duth.gr/dibco2017/benchmark/) · [MathWorks Runtime downloads](https://www.mathworks.com/products/compiler/matlab-runtime.html)

## Phase 4 · Run OCR and score the text

1. **Pair scans and transcriptions.** `prepare_data.py finebooks` picks pages across one book, with at least 40 transcribed words and no glyph marked unknown (`U+FFFD`). Selection uses reference text and scan order before we see OCR results. Use an English Butler volume for development and the separate English Reeve volume for the test. The public dataset uses IMPACT/BHL transcriptions. Verify the item rights before using its scans in slides. [FineBooks dataset and attribution](https://huggingface.co/datasets/finebooks/bhl-impact-gt)

   ```powershell
   $revision = 'b7bda5fac0471d6d2237360abc799c6d13559465'
   python prepare_data.py finebooks --book birdsofgreatbrit02butl --count 3 --revision $revision --out data/verification/finebooks-dev
   python study.py ocr data/verification/finebooks-dev/manifest.csv --tesseract $tess --out runs/ocr-dev
   Import-Csv runs/ocr-dev/summary.csv | Format-Table
   ```

   For your own local data, use a UTF-8 CSV with `id,image,transcript` and plain-text reference files.

2. **Read the original scan.** In [`recognition.py`](recognition.py), `recognize()` sends the decoded original scan to Tesseract. The defaults use English, automatic page layout (`--psm 3`), the LSTM engine, and a 300 DPI setting with no resampling. Tesseract performs its own preprocessing. The original scan produced the lowest word error rate on both FineBooks samples. The recognized text is saved under `predictions/original/`. [Tesseract quality and page segmentation guide](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
3. **Score consistently.** `normalize()` expands presentation ligatures such as ﬁ and maps historical long s (ſ) to s through NFKC. It collapses whitespace and keeps case, punctuation and printed hyphens. `score_text()` counts substitutions, deletions and insertions and divides by reference characters for CER and words for WER. `summary.csv` divides summed edit counts by summed reference lengths. [JiWER reference](https://jitsi.github.io/jiwer/reference/process/) · [OCR-D evaluation guide](https://ocr-d.de/en/spec/ocrd_eval)

When settings are frozen, run the experiment with `data/finebooks-test/manifest.csv`. On a fresh checkout, prepare those 40 pages first.

```powershell
$revision = 'b7bda5fac0471d6d2237360abc799c6d13559465'
# Run this preparation command if data/finebooks-test/manifest.csv is missing.
python prepare_data.py finebooks --book conchologiaiconi05reev --count 40 --revision $revision --out data/finebooks-test
python study.py ocr data/finebooks-test/manifest.csv --tesseract $tess --out runs/ocr-final
```

## Phase 5 · Merge the programs and write up the experiment

1. **Agree on the interface first.** Share the manifest and one development page. A preprocessing function receives a 2-D `uint8` grayscale array and returns a same-size Boolean mask, with `True` for ink. On disk, use a lossless 1-bit PNG with black ink and white paper. Give your teammate's function its own module and a unique name. Add one `yield` for their method in `mask_variants()` so the same runners score it. Check size, polarity, and page IDs on both machines first.
2. **Freeze settings.** Agree on which variants to report, the window and area values, Tesseract version and model hash, the manifests, and text normalization. Save the commands and Git commit. Use only development pages to make these decisions. Apply the frozen settings to both test sets and keep `per_page.csv`, `summary.csv`, `run.json`, the masks, and raw OCR predictions.
3. **Compare like with like.** Use all 20 DIBCO 2017 pages and the four official metric definitions to compare with Table I of the competition paper. Document any implementation or settings differences from the published Otsu and Sauvola baselines. Discuss historical OCR papers as context where the scans, recognizer, or scoring rules differ. A subset of 40 FineBooks pages supports your own paired comparison. The FineBooks leaderboard uses 2,165 pages and its own scoring protocol. [DIBCO 2017 Table I](https://users.iit.demokritos.gr/~bgat/08270159.pdf) · [FineBooks scoring harness](https://github.com/finebooks/bhl-ocr-eval)
4. **Show what happened.** Use an English presentation with both team members' names, the problem and why it matters, representative data, a pipeline diagram, metrics, the literature comparison, tools and settings, and implementation code at the end. Show where preprocessing helped and where it hurt or made little difference. Write one team PDF with introduction, methods, results, discussion, references and a code appendix or repository link. Use your own wording and incorporate the presentation feedback. The supplied brief gives the deadline as **8 January 2027 at 23:59**.

### Papers and code to read in order

1. **Otsu, and Sauvola and Pietikäinen** for the global and local baselines. Reproduce the scikit-image example on your first scan. [Otsu paper](https://doi.org/10.1109/TSMC.1979.4310076) · [Sauvola and Pietikäinen paper](<https://doi.org/10.1016/S0031-3203(99)00055-2>) · [Runnable example](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_niblack_sauvola.html)
2. **Ntirogiannis et al. and Pratikakis et al.** for how pixel mistakes are weighted and what a comparable DIBCO table looks like. [Evaluation methodology](https://users.iit.demokritos.gr/~bgat/IEEETrImProc_2013_BinEval.pdf) · [Competition paper](https://users.iit.demokritos.gr/~bgat/08270159.pdf)
3. **Xiong et al. and Gatos et al.** for background estimation and historical image cleanup. Their papers give examples to discuss in the report. [Enhanced binarization framework](https://link.springer.com/article/10.1186/s13640-021-00556-4) · [Adaptive binarization with OCR evaluation](https://users.iit.demokritos.gr/~bgat/DAS2004_BIN.pdf)
4. **Gupta, Jacobson and Garcia, and OCR-D** for controlled OCR comparisons and a larger open-source example of how preprocessing, layout and recognition fit together. [Historical OCR paper](https://www.mayagupta.org/publications/OCRbinarisationJacobsonGuptaGarcia.pdf) · [OCR-D workflow code](https://github.com/OCR-D/ocrd_tesserocr)
5. **Neumann and Matas** for estimate_stroke_width()'s algorithm. https://ieeexplore.ieee.org/document/7333861/
