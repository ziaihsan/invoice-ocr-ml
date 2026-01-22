# Invoice Digitization Framework

OCR + ML framework for extracting invoice fields from images. The main output is a CSV and it can stream results directly into Excel via xlwings.

## Features
- Baseline OCR using Tesseract + regex.
- ML models: BERT NER and LayoutLMv3 for invoice field extraction.
- Standardized CSV output: Nomor, Nama File, and invoice field columns.
- Excel RPA integration (xlwings) with row-by-row streaming.
- Notebooks for training, evaluation, and OCR comparison.

## Repo Structure
- `ocr_ml_pipeline.py` - OCR + ML pipeline and CSV writer.
- `excel_rpa.py` - Excel bridge (RPA Control sheet, streaming results to a sheet).
- `data/` - working dataset (images, annotations). `data/Full_invoices_dataset` is downloaded separately.
- `MachineLearning/` - training notebooks and model outputs.
- `result/` - CSV outputs, logs, and evaluation results.

## Installation
1. Ensure Python 3.13.x is available (tested: 3.13.9).
2. Install Tesseract OCR on your system.
3. Install runtime dependencies:

```bash
pip install -r requirements.txt
```

4. If you want to train or run ML notebooks:

```bash
pip install -r MachineLearning/requirements_for_ML.txt
```

## ML Models (BERT/LayoutLMv3)
Default models are expected at:
- `MachineLearning/output/models/bert_ner/final`
- `MachineLearning/output/models/layoutlmv3/final`

Follow the instructions in `download-and-delete_me.txt` in each folder to download the models.

Override model paths:
- env `BERT_MODEL_PATH`
- env `LAYOUTLM_MODEL_PATH`
Or pass via function/CLI arguments.

## Run the OCR Pipeline (CSV)
Example in Python:

```python
from pathlib import Path
from ocr_ml_pipeline import run_ocr_pipeline

run_ocr_pipeline(
    Path("data/images"),
    recursive=False,
    model_kind="baseline",  # layoutlmv3 | bert | baseline | auto
)
```

Default output: `result/ocr_results.csv`

Default output fields:
`TITLE, DATE, DUE_DATE, PO_NUMBER, SUB_TOTAL, DISCOUNT, TAX, TOTAL, RECIPIENT_NAME, RECIPIENT_ADDRESS, RECIPIENT_PHONE`

Model selection:
- env `OCR_MODEL_KIND`: layoutlmv3 | bert | baseline | baseline_raw | auto
- `auto` picks LayoutLMv3 if available, then BERT, then baseline
- env `OCR_LOCAL_FILES_ONLY=0` to allow Transformers to download models (default local only)

Supported image extensions: `.png, .jpg, .jpeg, .tif, .tiff, .bmp`

## Excel RPA (xlwings)
Requirement: Microsoft Excel and xlwings.

Control sheet named `RPA Control`:
- `B2` = images directory or file path
- `B3` = OCR language (example `eng`)
- `B4` = recursive (true/false, 1/0, yes/no)
- `B5` = column list (comma- or semicolon-separated)

Results are written to `OCR Results` (or the active cell, depending on mode).

Run via CLI:

```bash
python3 excel_rpa.py --book path/to/workbook.xlsm --target sheet --sheet-name "OCR Results" --start-cell A1 --status-updates on --model layoutlmv3
```

For xlwings macro: the `run_ocr_rpa_macro` function is provided.

## Dataset and Sampling
- `data/images` and `data/annotations` are the working set.
- The full dataset is hosted on Zenodo:
  - DOI: https://doi.org/10.5281/zenodo.8261508
  - Direct: https://zenodo.org/records/8261508
- After downloading, extract it to `data/Full_invoices_dataset/` with:
  - `data/Full_invoices_dataset/images/`
  - `data/Full_invoices_dataset/Annotations/Original_Format/`

Refresh a sample:

```bash
python3 data/dataset_refresher.py --pairs 50 --seed 42
```

This script moves old files to `data/trash`, then copies `Template1_*` JPG/JSON pairs from the full dataset.

## Notebooks
- `MachineLearning/ML.ipynb` - training and evaluation of baseline vs BERT vs LayoutLMv3.
- `MachineLearning/perbandingan-ocr.ipynb` - OCR comparison (Tesseract, EasyOCR, docTR).
- `trace.ipynb` - end-to-end trace OCR -> model -> table (no Excel/CSV).

## Output and Logs
- `result/ocr_results.csv` - main pipeline output.
- `result/excel_rpa.log` - Excel RPA run logs.
- `result/gt_comparison.csv` - sample ground truth comparison output.

## Notes
- `data/convert_json_to_csv.py` and `result/validate/validate_ocr.py` are not present in this repo. If you want to use those features, provide the scripts or update the paths in code.
