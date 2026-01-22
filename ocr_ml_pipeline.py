#!/usr/bin/env python3
"""
OCR + ML extraction pipeline aligned with MachineLearning/ML.ipynb.

Usage:
- Call run_ocr_pipeline(...) directly, or import DEFAULT_OUTPUT / OUTPUT_FIELDS.
- Set env OCR_MODEL_KIND to "layoutlmv3", "bert", "baseline", or "auto".
- Set BERT_MODEL_PATH / LAYOUTLM_MODEL_PATH to override default model dirs.
- Set OCR_LOCAL_FILES_ONLY=0 if you want Transformers to download weights.
"""

from __future__ import annotations

import csv
import os
import pathlib
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "Pillow is not installed. Install it with `pip install Pillow`."
    ) from exc

try:
    import pytesseract
    from pytesseract import Output, TesseractError
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "pytesseract is not installed. Install it with `pip install pytesseract`."
    ) from exc

try:
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        LayoutLMv3ForTokenClassification,
        LayoutLMv3Processor,
        pipeline,
    )
except ImportError:
    torch = None  # type: ignore[assignment]
    AutoModelForTokenClassification = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    LayoutLMv3ForTokenClassification = None  # type: ignore[assignment]
    LayoutLMv3Processor = None  # type: ignore[assignment]
    pipeline = None  # type: ignore[assignment]

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"transformers\..*",
)


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
RESULT_DIR = PROJECT_ROOT / "result"

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DEFAULT_OUTPUT = RESULT_DIR / "ocr_results.csv"

OUTPUT_FIELDS = [
    "TITLE",
    "DATE",
    "DUE_DATE",
    "PO_NUMBER",
    "SUB_TOTAL",
    "DISCOUNT",
    "TAX",
    "TOTAL",
    "RECIPIENT_NAME",
    "RECIPIENT_ADDRESS",
    "RECIPIENT_PHONE",
]
LABEL_FIELDS = list(OUTPUT_FIELDS)
LABEL_LIST = ["O"]
for field in LABEL_FIELDS:
    LABEL_LIST.extend([f"B-{field}", f"I-{field}"])
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}

MODEL_KIND_ENV = "OCR_MODEL_KIND"
BERT_MODEL_ENV = "BERT_MODEL_PATH"
LAYOUTLM_MODEL_ENV = "LAYOUTLM_MODEL_PATH"
DEFAULT_MODEL_KIND = "layoutlmv3"
MODEL_KINDS = {"layoutlmv3", "bert", "baseline", "baseline_raw", "auto"}
DEFAULT_BERT_MODEL_DIR = (
    PROJECT_ROOT / "MachineLearning" / "output" / "models" / "bert_ner" / "final"
)
DEFAULT_LAYOUTLM_MODEL_DIR = (
    PROJECT_ROOT / "MachineLearning" / "output" / "models" / "layoutlmv3" / "final"
)
BERT_TEXT_MAX_CHARS = 1000
TITLE_PATTERN = re.compile(
    r"\b(TAX\s+INVOICE|COMMERCIAL\s+INVOICE|INVOICE)\b",
    re.IGNORECASE,
)
DATE_LABEL_PATTERN = re.compile(
    r"\b(?:invoice\s+date|date)\b\s*[:\-]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
DUE_DATE_LABEL_PATTERN = re.compile(
    r"\bdue\s+date\b\s*[:\-]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
PO_NUMBER_LABEL_PATTERN = re.compile(
    r"\bpo\s*(?:number|no\.?|#)\b\s*[:\-]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
PO_SHORT_PATTERN = re.compile(
    r"\bpo\b\s*[:\-#]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
SUB_TOTAL_LABEL_PATTERN = re.compile(
    r"\bsub[_\s-]*total\b\s*[:\-]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
DISCOUNT_LABEL_PATTERN = re.compile(
    r"\bdiscount\b\s*[:\-]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
TAX_LABEL_PATTERN = re.compile(
    r"\b(?:tax|vat)\b\s*[:\-]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
TOTAL_LABEL_PATTERN = re.compile(
    r"\btotal\b(?!\s+in\s+words)\s*[:\-]?\s*([^\n\r]+)",
    re.IGNORECASE,
)
RECIPIENT_NAME_PREFIXES = ("bill to", "buyer", "ship to", "recipient")
RECIPIENT_ADDRESS_PREFIXES = ("address", "bill to", "buyer", "ship to", "recipient")
RECIPIENT_PHONE_PREFIXES = ("phone", "tel", "telephone", "mobile", "fax")
PHONE_PATTERN = re.compile(r"(?:\+?\d[\d\s().-]{5,}\d)")
MONTH_TOKEN_PATTERN = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\b",
    re.IGNORECASE,
)
DATE_VALUE_PATTERN = re.compile(
    r"\b\d{1,4}\s*[-/\.]\s*(?:\d{1,2}|[A-Za-z]{3,})\s*[-/\.]\s*\d{2,4}\b",
    re.IGNORECASE,
)
DATE_SPACE_PATTERN = re.compile(
    r"\b\d{1,2}\s+[A-Za-z]{3,}\s+\d{2,4}\b",
    re.IGNORECASE,
)
DATE_YEAR2_PATTERN = re.compile(
    r"(\b\d{1,4}\s*[-/\.]\s*(?:\d{1,2}|[A-Za-z]{3,})\s*[-/\.]\s*)(\d{2})\b",
    re.IGNORECASE,
)
DATE_YEAR2_SPACE_PATTERN = re.compile(
    r"(\b\d{1,2}\s+[A-Za-z]{3,}\s+)(\d{2})\b",
    re.IGNORECASE,
)
YEAR_TOKEN_PATTERN = re.compile(r"\b\d{2,4}\b")
AMOUNT_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
CURRENCY_PATTERN = re.compile(
    r"\b(?:USD|EUR|IDR|SGD|AUD|CAD|GBP|JPY|CNY|CHF|INR)\b",
    re.IGNORECASE,
)


@dataclass
class BertBundle:
    tokenizer: object
    model: object
    pipeline: object
    id2label: Dict[int, str]
    device: "torch.device"


@dataclass
class LayoutLMv3Bundle:
    processor: object
    model: object
    id2label: Dict[int, str]
    device: "torch.device"


_BERT_CACHE: Dict[str, BertBundle] = {}
_LAYOUTLM_CACHE: Dict[str, LayoutLMv3Bundle] = {}
_DEVICE_CACHE: "torch.device | None" = None


def _require_ml_dependencies() -> None:
    if (
        torch is None
        or AutoTokenizer is None
        or AutoModelForTokenClassification is None
        or LayoutLMv3Processor is None
        or LayoutLMv3ForTokenClassification is None
        or pipeline is None
    ):
        raise RuntimeError(
            "Missing ML dependencies. Install torch and transformers to use "
            "BERT/LayoutLMv3 inference."
        )


def _get_device() -> "torch.device":
    _require_ml_dependencies()
    global _DEVICE_CACHE
    if _DEVICE_CACHE is not None:
        return _DEVICE_CACHE
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    _DEVICE_CACHE = device
    return device


def _get_pipeline_device_index() -> int:
    _require_ml_dependencies()
    return 0 if torch.cuda.is_available() else -1


def _local_files_only() -> bool:
    raw = os.getenv("OCR_LOCAL_FILES_ONLY")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no"}


def _resolve_model_kind(value: str | None) -> str:
    normalized = (value or DEFAULT_MODEL_KIND).strip().lower()
    if normalized in MODEL_KINDS:
        return normalized
    return DEFAULT_MODEL_KIND


def _resolve_model_path(raw: str | pathlib.Path | None, default: pathlib.Path) -> pathlib.Path:
    if raw is None or str(raw).strip() == "":
        return default
    path = pathlib.Path(str(raw)).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _coerce_id2label(value: object) -> Dict[int, str]:
    if isinstance(value, dict):
        coerced: Dict[int, str] = {}
        for key, label in value.items():
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            coerced[idx] = str(label)
        if coerced:
            return coerced
    if isinstance(value, list):
        return {idx: str(label) for idx, label in enumerate(value)}
    return dict(ID2LABEL)


def _load_bert_bundle(model_path: pathlib.Path) -> BertBundle:
    _require_ml_dependencies()
    cache_key = str(model_path)
    cached = _BERT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if not model_path.exists():
        raise FileNotFoundError(f"BERT model not found at {model_path}")
    device = _get_device()
    device_index = _get_pipeline_device_index()
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        use_fast=True,
        local_files_only=_local_files_only(),
    )
    model = AutoModelForTokenClassification.from_pretrained(
        str(model_path),
        local_files_only=_local_files_only(),
    )
    model.to(device)
    model.eval()
    ner_pipeline = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device_index,
    )
    id2label = _coerce_id2label(getattr(model.config, "id2label", None))
    bundle = BertBundle(
        tokenizer=tokenizer,
        model=model,
        pipeline=ner_pipeline,
        id2label=id2label,
        device=device,
    )
    _BERT_CACHE[cache_key] = bundle
    return bundle


def _load_layoutlm_bundle(model_path: pathlib.Path) -> LayoutLMv3Bundle:
    _require_ml_dependencies()
    cache_key = str(model_path)
    cached = _LAYOUTLM_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if not model_path.exists():
        raise FileNotFoundError(f"LayoutLMv3 model not found at {model_path}")
    device = _get_device()
    processor = LayoutLMv3Processor.from_pretrained(
        str(model_path),
        apply_ocr=False,
        local_files_only=_local_files_only(),
    )
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        str(model_path),
        local_files_only=_local_files_only(),
    )
    model.to(device)
    model.eval()
    id2label = _coerce_id2label(getattr(model.config, "id2label", None))
    bundle = LayoutLMv3Bundle(
        processor=processor,
        model=model,
        id2label=id2label,
        device=device,
    )
    _LAYOUTLM_CACHE[cache_key] = bundle
    return bundle


def run_ocr_with_boxes(
    image_path: pathlib.Path,
    *,
    lang: str,
) -> Tuple[Image.Image, List[str], List[List[int]]]:
    image = Image.open(image_path)
    try:
        data = pytesseract.image_to_data(
            image,
            lang=lang,
            output_type=Output.DICT,
        )
    except (TesseractError, OSError) as exc:
        raise RuntimeError(f"OCR failed for {image_path}: {exc}") from exc
    words: List[str] = []
    boxes: List[List[int]] = []
    total = len(data.get("text", []))
    for idx in range(total):
        token = str(data["text"][idx]).strip()
        if not token:
            continue
        try:
            conf = float(data["conf"][idx])
        except (TypeError, ValueError):
            conf = -1
        if conf <= 0:
            continue
        left = int(data["left"][idx])
        top = int(data["top"][idx])
        width = int(data["width"][idx])
        height = int(data["height"][idx])
        words.append(token)
        boxes.append([left, top, width, height])
    return image, words, boxes


def normalize_bbox(bbox: Sequence[int], width: int, height: int) -> List[int]:
    x0, y0, w, h = bbox
    x1, y1 = x0 + w, y0 + h
    return [
        max(0, min(1000, int(1000 * x0 / width))),
        max(0, min(1000, int(1000 * y0 / height))),
        max(0, min(1000, int(1000 * x1 / width))),
        max(0, min(1000, int(1000 * y1 / height))),
    ]


def extract_entities_from_bio(words: Sequence[str], labels: Sequence[str]) -> Dict[str, str]:
    entities: Dict[str, str] = {}
    current_entity: str | None = None
    current_words: List[str] = []
    for word, label in zip(words, labels):
        if label.startswith("B-"):
            if current_entity and current_words:
                entities[current_entity] = " ".join(current_words)
            current_entity = label[2:]
            current_words = [word]
        elif label.startswith("I-") and current_entity == label[2:]:
            current_words.append(word)
        else:
            if current_entity and current_words:
                entities[current_entity] = " ".join(current_words)
            current_entity = None
            current_words = []
    if current_entity and current_words:
        entities[current_entity] = " ".join(current_words)
    return entities


def _merge_wordpieces(text: str) -> str:
    tokens = str(text).split()
    merged: List[str] = []
    for token in tokens:
        if token.startswith("##"):
            piece = token[2:]
            if merged:
                merged[-1] = f"{merged[-1]}{piece}"
            else:
                merged.append(piece)
        else:
            merged.append(token)
    return " ".join(merged).replace("##", "").strip()


def _extract_title_from_text(text: str) -> str | None:
    if not text:
        return None
    match = TITLE_PATTERN.search(text)
    if not match:
        return None
    return match.group(1).upper()


def _strip_label_prefix(value: str, label: str) -> str:
    if not value:
        return ""
    pattern = rf"^\s*{label}\s*[:\-]?\s*"
    return re.sub(pattern, "", value, flags=re.IGNORECASE).strip()


def _extract_labeled_value(text: str, pattern: re.Pattern[str]) -> str | None:
    if not text:
        return None
    match = pattern.search(text)
    if not match:
        return None
    return match.group(1).strip()


def _is_date_like(value: str) -> bool:
    if not value:
        return False
    if DATE_VALUE_PATTERN.search(value):
        return True
    if DATE_SPACE_PATTERN.search(value):
        return True
    return False


def _extract_date_value(value: str) -> str:
    if not value:
        return ""
    match = DATE_VALUE_PATTERN.search(value)
    if match:
        return match.group(0).strip()
    match = DATE_SPACE_PATTERN.search(value)
    if match:
        return match.group(0).strip()
    return value.strip()


def _clean_date_text(value: str) -> str:
    if not value:
        return ""
    text = str(value).strip()
    for dash in ("\u2010", "\u2011", "\u2013", "\u2014", "\u2212"):
        text = text.replace(dash, "-")
    text = re.sub(r"[,\.;]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _expand_two_digit_years(value: str) -> str:
    if not value:
        return ""

    def _expand(match: re.Match[str]) -> str:
        prefix = match.group(1)
        year = match.group(2)
        try:
            year_num = int(year)
        except ValueError:
            return match.group(0)
        year_full = 2000 + year_num if year_num <= 30 else 1900 + year_num
        return f"{prefix}{year_full}"

    value = DATE_YEAR2_PATTERN.sub(_expand, value)
    value = DATE_YEAR2_SPACE_PATTERN.sub(_expand, value)
    return value


def _normalize_date_value(value: str) -> str:
    cleaned = _clean_date_text(value)
    extracted = _extract_date_value(cleaned)
    return _expand_two_digit_years(extracted) if extracted else extracted


def _extract_labeled_date(text: str, pattern: re.Pattern[str]) -> str | None:
    if not text:
        return None
    match = pattern.search(text)
    if not match:
        return None
    raw = match.group(1).strip()
    candidate = _normalize_date_value(raw)
    if _is_date_like(candidate):
        return candidate
    tail = text[match.end():]
    if not tail:
        return candidate
    next_line = ""
    for line in tail.splitlines():
        if line.strip():
            next_line = line.strip()
            break
    if not next_line:
        return candidate
    year_match = YEAR_TOKEN_PATTERN.search(next_line)
    if not year_match:
        return candidate
    combined = f"{raw} {year_match.group(0)}"
    return _normalize_date_value(combined)


def _extract_po_number(value: str) -> str:
    if not value:
        return ""
    cleaned = re.sub(
        r"^\s*po\s*(?:number|no\.?|#)?\s*[:\-]?\s*",
        "",
        value,
        flags=re.IGNORECASE,
    ).strip()
    match = re.search(r"\d+", cleaned)
    if match:
        return match.group(0)
    match = re.search(r"[A-Za-z0-9][A-Za-z0-9/\\-]*", cleaned)
    return match.group(0) if match else cleaned


def _strip_prefix(value: str, prefixes: Sequence[str]) -> str:
    if not value:
        return ""
    text = str(value).strip()
    text = text.lstrip("'\"‘’“”").strip()
    for prefix in prefixes:
        pattern = rf"^\s*{re.escape(prefix)}\s*[:\-]?\s*"
        text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
    return text


def _strip_recipient_name(value: str) -> str:
    if not value:
        return ""
    text = _strip_prefix(value, RECIPIENT_NAME_PREFIXES)
    text = re.sub(r"^\s*to\b\s*[:\-]?\s*", "", text, flags=re.IGNORECASE).strip()
    return text


def _digit_count(value: str) -> int:
    return sum(1 for ch in value or "" if ch.isdigit())


def _is_phone_like(value: str) -> bool:
    if not value:
        return False
    digits = _digit_count(value)
    if digits < 7 or digits > 13:
        return False
    lower = value.lower()
    if any(prefix in lower for prefix in RECIPIENT_PHONE_PREFIXES):
        return True
    if re.search(r"[+()\\-]", value) or re.search(r"\\s", value):
        return True
    if value.isdigit() and (value.startswith("0") or value.startswith("62")):
        return True
    return False


def _has_alpha(value: str) -> bool:
    return bool(re.search(r"[A-Za-z]", value or ""))


def _normalize_phone(value: str) -> str:
    if not value:
        return ""
    cleaned = _strip_prefix(value, RECIPIENT_PHONE_PREFIXES).strip()
    if not cleaned:
        return ""
    if _digit_count(cleaned) == 0:
        return ""
    match = PHONE_PATTERN.search(cleaned)
    if not match:
        return cleaned
    candidate = match.group(0).strip()
    if re.match(r"^\+\s*\(", cleaned) and not candidate.startswith("+"):
        return f"+({candidate}"
    return candidate


def _normalize_po_number(value: str, date_years: Sequence[int]) -> str:
    candidate = _extract_po_number(value)
    if not candidate:
        return ""
    if candidate.isdigit():
        if len(candidate) <= 2:
            return candidate
        if len(candidate) == 4:
            try:
                year = int(candidate)
            except ValueError:
                return ""
            if 1900 <= year <= 2099 or year in date_years:
                return ""
            return candidate
        if len(candidate) > 4:
            return ""
    return candidate


def _extract_amount(value: str) -> str:
    if not value:
        return ""
    match = AMOUNT_PATTERN.search(value)
    if not match:
        return ""
    amount = match.group(0)
    currency = None
    if "$" in value:
        currency = "$"
    elif "€" in value:
        currency = "€"
    else:
        currency_match = CURRENCY_PATTERN.search(value)
        if currency_match:
            currency = currency_match.group(0).upper()
    return f"{amount} {currency}".strip() if currency else amount


def _extract_discount(value: str) -> str:
    if not value:
        return ""
    negative = "(-)" in value or value.strip().startswith("-")
    amount = _extract_amount(value)
    if not amount:
        return ""
    if negative and not amount.startswith("-"):
        return f"(-) {amount}"
    return amount


def _find_line_by_keyword(
    text: str,
    include_keywords: Sequence[str],
    exclude_keywords: Sequence[str] = (),
) -> str | None:
    if not text:
        return None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if exclude_keywords and any(ex in lower for ex in exclude_keywords):
            continue
        if any(keyword in lower for keyword in include_keywords):
            return line
    return None


def _extract_recipient_from_text(text: str) -> Dict[str, str]:
    if not text:
        return {}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    name = None
    address_lines: List[str] = []
    phone = None
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        match = re.match(r"(?i)^bill\\s*to\\s*:?\\s*(.*)$", line)
        if match:
            name = match.group(1).strip() or None
            start_idx = idx + 1
            break
        match = re.match(r"(?i)^(buyer|ship\\s*to|recipient)\\b\\s*:?\\s*(.*)$", line)
        if match:
            candidate = match.group(2).strip()
            name = candidate or None
            start_idx = idx + 1
            break
    if start_idx is None:
        return {}
    if name is None and start_idx < len(lines):
        if ":" not in lines[start_idx]:
            name = lines[start_idx]
            start_idx += 1
    for line in lines[start_idx:]:
        if re.match(r"(?i)^(tel|phone|mobile|fax)\\b", line):
            phone = line.split(":", 1)[1].strip() if ":" in line else line.strip()
            continue
        if re.match(r"(?i)^(email|site|web)\\b", line):
            continue
        address_lines.append(line)
    address = " ".join(address_lines).strip() if address_lines else None
    results: Dict[str, str] = {}
    if name:
        results["RECIPIENT_NAME"] = name
    if address:
        results["RECIPIENT_ADDRESS"] = address
    if phone:
        normalized = _normalize_phone(phone)
        if _is_phone_like(normalized):
            results["RECIPIENT_PHONE"] = normalized
    return results


def _find_phone_in_text(text: str) -> str:
    if not text:
        return ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if any(prefix in lower for prefix in RECIPIENT_PHONE_PREFIXES) or PHONE_PATTERN.search(line):
            candidate = _normalize_phone(line)
            if candidate and _is_phone_like(candidate):
                return candidate
    return ""


def _find_labeled_line(text: str, keywords: Sequence[str]) -> str | None:
    if not text:
        return None
    candidates: List[Tuple[int, int, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if not any(keyword in lower for keyword in keywords):
            continue
        if not re.search(r"\d", line):
            continue
        score = 0
        if "%" in line:
            score += 2
        if any(symbol in line for symbol in ("USD", "EUR", "IDR", "SGD", "AUD", "CAD", "GBP", "JPY", "CNY", "CHF", "INR", "$", "€")):
            score += 2
        if "(-" in line or "-" in line:
            score += 1
        candidates.append((score, len(line), line))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def build_output_fields(entities: Dict[str, str]) -> Dict[str, str | None]:
    ordered: Dict[str, str | None] = {}
    for key in OUTPUT_FIELDS:
        ordered[key] = entities.get(key)
    return ordered


def _bert_entities_from_words(
    words: Sequence[str], bundle: BertBundle
) -> Dict[str, str]:
    if not words:
        return {}
    encoding = bundle.tokenizer(
        list(words),
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt",
    )
    word_ids = None
    try:
        word_ids = encoding.word_ids(batch_index=0)
    except Exception:
        word_ids = None
    inputs = {key: value.to(bundle.device) for key, value in encoding.items()}
    with torch.no_grad():
        outputs = bundle.model(**inputs)
    preds = outputs.logits.argmax(-1).squeeze().cpu().tolist()
    if isinstance(preds, int):
        preds = [preds]
    pred_labels: List[str] = []
    if word_ids:
        prev_word_idx = None
        for idx, word_idx in enumerate(word_ids):
            if word_idx is None or word_idx == prev_word_idx:
                continue
            pred_labels.append(bundle.id2label.get(int(preds[idx]), "O"))
            prev_word_idx = word_idx
        entities = extract_entities_from_bio(words[: len(pred_labels)], pred_labels)
    else:
        pred_labels = [
            bundle.id2label.get(int(label_id), "O")
            for label_id in preds[: len(words)]
        ]
        entities = extract_entities_from_bio(words, pred_labels)
    return entities


def bert_inference(
    text: str,
    bundle: BertBundle,
    *,
    words: Sequence[str] | None = None,
) -> Dict[str, str | None]:
    raw_text = text or ""
    if not raw_text and not words:
        return {field: None for field in OUTPUT_FIELDS}
    if not raw_text and words:
        raw_text = " ".join(words)
    trimmed = str(raw_text)[:BERT_TEXT_MAX_CHARS]
    extracted: Dict[str, str] = {}
    if words:
        extracted.update(_bert_entities_from_words(words, bundle))
    elif trimmed:
        entities = bundle.pipeline(trimmed)
        for ent in entities:
            group = ent.get("entity_group") or ent.get("entity")
            if not group:
                continue
            cleaned = _merge_wordpieces(ent.get("word", ""))
            extracted[str(group)] = cleaned
    title_value = extracted.get("TITLE") or ""
    if title_value and "invoice" in title_value.lower():
        extracted["TITLE"] = title_value.upper()
    else:
        fallback_title = _extract_title_from_text(trimmed)
        if fallback_title:
            extracted["TITLE"] = fallback_title
    date_value = _strip_label_prefix(extracted.get("DATE", ""), "date")
    date_value = _normalize_date_value(date_value)
    if not _is_date_like(date_value):
        fallback_date = _extract_labeled_date(trimmed, DATE_LABEL_PATTERN)
        if fallback_date:
            date_value = _normalize_date_value(fallback_date)
    extracted["DATE"] = date_value or None
    due_value = _strip_label_prefix(extracted.get("DUE_DATE", ""), "due date")
    due_value = _normalize_date_value(due_value)
    if not _is_date_like(due_value):
        fallback_due = _extract_labeled_date(trimmed, DUE_DATE_LABEL_PATTERN)
        if fallback_due:
            due_value = _normalize_date_value(fallback_due)
    extracted["DUE_DATE"] = due_value or None
    date_years: List[int] = []
    for candidate in (date_value, due_value):
        match = re.search(r"\b(\d{4})\b", candidate or "")
        if match:
            try:
                date_years.append(int(match.group(1)))
            except ValueError:
                pass
    po_value = _normalize_po_number(extracted.get("PO_NUMBER", ""), date_years)
    if not po_value:
        fallback_po = _extract_labeled_value(trimmed, PO_NUMBER_LABEL_PATTERN)
        if not fallback_po:
            fallback_po = _extract_labeled_value(trimmed, PO_SHORT_PATTERN)
        if fallback_po:
            po_value = _normalize_po_number(fallback_po, date_years)
    extracted["PO_NUMBER"] = po_value or None
    subtotal_value = _extract_amount(extracted.get("SUB_TOTAL", ""))
    if not subtotal_value:
        fallback_subtotal = _extract_labeled_value(trimmed, SUB_TOTAL_LABEL_PATTERN)
        if fallback_subtotal:
            subtotal_value = _extract_amount(fallback_subtotal)
    extracted["SUB_TOTAL"] = subtotal_value or None
    discount_line = _find_labeled_line(trimmed, ("discount",))
    if discount_line:
        extracted["DISCOUNT"] = discount_line
    else:
        discount_value = _extract_discount(extracted.get("DISCOUNT", ""))
        if not discount_value:
            fallback_discount = _extract_labeled_value(trimmed, DISCOUNT_LABEL_PATTERN)
            if fallback_discount:
                discount_value = _extract_discount(fallback_discount)
        extracted["DISCOUNT"] = discount_value or None
    tax_line = _find_labeled_line(trimmed, ("tax", "vat"))
    if tax_line:
        extracted["TAX"] = tax_line
    else:
        tax_value = _extract_amount(extracted.get("TAX", ""))
        if not tax_value:
            fallback_tax = _extract_labeled_value(trimmed, TAX_LABEL_PATTERN)
            if fallback_tax:
                tax_value = _extract_amount(fallback_tax)
        extracted["TAX"] = tax_value or None
    total_value = _extract_amount(extracted.get("TOTAL", ""))
    if not total_value:
        fallback_total = _extract_labeled_value(trimmed, TOTAL_LABEL_PATTERN)
        if fallback_total:
            total_value = _extract_amount(fallback_total)
    extracted["TOTAL"] = total_value or None
    name_value = _strip_recipient_name(extracted.get("RECIPIENT_NAME", ""))
    if name_value and not _has_alpha(name_value):
        name_value = ""
    address_value = _strip_prefix(
        extracted.get("RECIPIENT_ADDRESS", ""),
        RECIPIENT_ADDRESS_PREFIXES,
    )
    if address_value and not _has_alpha(address_value):
        address_value = ""
    phone_value = _normalize_phone(extracted.get("RECIPIENT_PHONE", ""))
    if phone_value and not _is_phone_like(phone_value):
        phone_value = ""
    if not (name_value and address_value and phone_value):
        fallback_recipient = _extract_recipient_from_text(trimmed)
        if fallback_recipient:
            if not name_value:
                name_value = fallback_recipient.get("RECIPIENT_NAME", "")
            if not address_value:
                address_value = fallback_recipient.get("RECIPIENT_ADDRESS", "")
            if not phone_value:
                phone_value = _normalize_phone(
                    fallback_recipient.get("RECIPIENT_PHONE", "")
                )
                if phone_value and not _is_phone_like(phone_value):
                    phone_value = ""
    if not phone_value:
        phone_value = _find_phone_in_text(trimmed)
    extracted["RECIPIENT_NAME"] = name_value or None
    extracted["RECIPIENT_ADDRESS"] = address_value or None
    extracted["RECIPIENT_PHONE"] = phone_value or None
    return {field: extracted.get(field) for field in OUTPUT_FIELDS}


def layoutlm_inference(
    image: Image.Image,
    words: Sequence[str],
    boxes: Sequence[Sequence[int]],
    bundle: LayoutLMv3Bundle,
) -> Dict[str, str | None]:
    if not words:
        return {field: None for field in OUTPUT_FIELDS}
    encoding = bundle.processor(
        image,
        list(words),
        boxes=list(boxes),
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt",
    )
    word_ids = None
    try:
        word_ids = encoding.word_ids(batch_index=0)
    except Exception:
        word_ids = None
    inputs = {key: value.to(bundle.device) for key, value in encoding.items()}
    with torch.no_grad():
        outputs = bundle.model(**inputs)
    preds = outputs.logits.argmax(-1).squeeze().cpu().tolist()
    pred_labels: List[str] = []
    if word_ids:
        prev_word_idx = None
        for idx, word_idx in enumerate(word_ids):
            if word_idx is None or word_idx == prev_word_idx:
                continue
            pred_labels.append(bundle.id2label.get(int(preds[idx]), "O"))
            prev_word_idx = word_idx
        entities = extract_entities_from_bio(words[: len(pred_labels)], pred_labels)
    else:
        pred_labels = [
            bundle.id2label.get(int(label_id), "O")
            for label_id in preds[: len(words)]
        ]
    entities = extract_entities_from_bio(words, pred_labels)
    fields = build_output_fields(entities)
    if fields.get("DATE"):
        fields["DATE"] = _strip_prefix(fields["DATE"], ["date", "invoice date"])
    if fields.get("DUE_DATE"):
        fields["DUE_DATE"] = _strip_prefix(fields["DUE_DATE"], ["due date"])
    if fields.get("PO_NUMBER"):
        fields["PO_NUMBER"] = _strip_prefix(fields["PO_NUMBER"], ["po number", "po"])
    if fields.get("SUB_TOTAL"):
        fields["SUB_TOTAL"] = _strip_prefix(fields["SUB_TOTAL"], ["sub total", "sub_total"])
    if fields.get("TOTAL"):
        fields["TOTAL"] = _strip_prefix(fields["TOTAL"], ["total"])
    if fields.get("RECIPIENT_NAME"):
        fields["RECIPIENT_NAME"] = _strip_recipient_name(fields["RECIPIENT_NAME"])
    if fields.get("RECIPIENT_ADDRESS"):
        fields["RECIPIENT_ADDRESS"] = _strip_prefix(
            fields["RECIPIENT_ADDRESS"], RECIPIENT_ADDRESS_PREFIXES
        )
    if fields.get("RECIPIENT_PHONE"):
        normalized_phone = _normalize_phone(fields["RECIPIENT_PHONE"])
        fields["RECIPIENT_PHONE"] = (
            normalized_phone if _is_phone_like(normalized_phone) else ""
        )
    return fields


def baseline_extract(image: Image.Image, *, lang: str) -> Dict[str, str | None]:
    text = pytesseract.image_to_string(image, lang=lang)
    results: Dict[str, str | None] = {}
    title_value = _extract_title_from_text(text)
    if title_value:
        results["TITLE"] = title_value
    date_match = re.search(r"Date[:\s]*([\d\-\w]+)", text, re.IGNORECASE)
    if date_match:
        results["DATE"] = _normalize_date_value(date_match.group(1))
    due_match = re.search(r"Due Date[:\s]*([\d\-\w]+)", text, re.IGNORECASE)
    if due_match:
        results["DUE_DATE"] = _normalize_date_value(due_match.group(1))
    po_match = re.search(r"PO Number[:\s]*(\d+)", text, re.IGNORECASE)
    if po_match:
        results["PO_NUMBER"] = po_match.group(1)
    subtotal_match = re.search(
        r"SUB[_\s]?TOTAL[:\s]*([\d.,]+\s*\w{0,3})",
        text,
        re.IGNORECASE,
    )
    if subtotal_match:
        results["SUB_TOTAL"] = subtotal_match.group(1)
    discount_line = _find_labeled_line(text, ("discount",))
    if discount_line:
        results["DISCOUNT"] = discount_line
    else:
        disc_match = re.search(
            r"DISCOUNT[:\s]*[\w\s()%\-]*[:\s]*([\d.,]+)",
            text,
            re.IGNORECASE,
        )
        if disc_match:
            results["DISCOUNT"] = disc_match.group(1)
    tax_line = _find_labeled_line(text, ("tax", "vat"))
    if tax_line:
        results["TAX"] = tax_line
    else:
        tax_match = re.search(
            r"TAX[:\s]*[\w\s()%]*[:\s]*([\d.,]+\s*\w{0,3})",
            text,
            re.IGNORECASE,
        )
        if tax_match:
            results["TAX"] = tax_match.group(1)
    total_match = re.search(
        r"TOTAL[:\s]*([\d.,]+\s*\w{0,3})",
        text,
        re.IGNORECASE,
    )
    if total_match:
        results["TOTAL"] = total_match.group(1)
    recipient_fields = _extract_recipient_from_text(text)
    if recipient_fields:
        results.update(recipient_fields)
    ordered = {field: results.get(field) for field in OUTPUT_FIELDS}
    return ordered


def baseline_extract_raw(image: Image.Image, *, lang: str) -> Dict[str, str | None]:
    text = pytesseract.image_to_string(image, lang=lang)
    results: Dict[str, str | None] = {}
    results["TITLE"] = _find_line_by_keyword(
        text,
        ("tax invoice", "commercial invoice", "invoice"),
    )
    results["DATE"] = _find_line_by_keyword(
        text,
        ("date",),
        exclude_keywords=("due date",),
    )
    results["DUE_DATE"] = _find_line_by_keyword(
        text,
        ("due date",),
    )
    results["PO_NUMBER"] = _find_line_by_keyword(
        text,
        ("po number", "po no", "po #", "po#"),
    )
    results["SUB_TOTAL"] = _find_line_by_keyword(
        text,
        ("sub_total", "sub total", "subtotal"),
    )
    results["DISCOUNT"] = _find_line_by_keyword(
        text,
        ("discount",),
    )
    results["TAX"] = _find_line_by_keyword(
        text,
        ("tax", "vat"),
        exclude_keywords=("tax invoice",),
    )
    results["TOTAL"] = _find_line_by_keyword(
        text,
        ("total",),
        exclude_keywords=("sub_total", "sub total", "subtotal", "total in words"),
    )
    ordered = {field: results.get(field) for field in OUTPUT_FIELDS}
    return ordered


def build_table_row(
    index: int,
    filename: str,
    fields: Dict[str, str | None],
    column_names: Sequence[str],
) -> Dict[str, str]:
    row: Dict[str, str] = {"Nomor": str(index), "Nama File": filename}
    fields_upper = {key.upper(): value for key, value in fields.items()}
    for column in column_names:
        key = str(column).strip()
        value = fields_upper.get(key.upper())
        row[column] = "" if value is None else str(value)
    return row


def write_csv(
    rows: Iterable[Dict[str, str]],
    output_path: pathlib.Path,
    column_names: Sequence[str],
) -> None:
    fieldnames = ["Nomor", "Nama File"] + list(column_names)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _format_elapsed(seconds: float) -> str:
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def find_images(root: pathlib.Path, recursive: bool) -> List[pathlib.Path]:
    if not root.exists():
        raise FileNotFoundError(f"Image directory not found: {root}")
    iterator: Iterable[pathlib.Path]
    iterator = root.rglob("*") if recursive else root.glob("*")
    images = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not images:
        raise FileNotFoundError(
            f"No supported images were found under {root} "
            f"(extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))})."
        )
    return sorted(images)


def run_ocr_pipeline(
    images_dir: pathlib.Path,
    *,
    lang: str = "eng",
    recursive: bool = False,
    value_columns: Sequence[str] | None = None,
    output_path: pathlib.Path | None = None,
    model_kind: str | None = None,
    bert_model_path: str | pathlib.Path | None = None,
    layoutlm_model_path: str | pathlib.Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
    row_callback: Callable[[Dict[str, str], Sequence[str]], None] | None = None,
) -> pathlib.Path:
    def _notify(message: str) -> None:
        print(message)
        if progress_callback is None:
            return
        try:
            progress_callback(message)
        except Exception as exc:  # pragma: no cover - best effort notifier
            print(f"Progress callback failed: {exc}", file=sys.stderr)

    image_paths = find_images(images_dir, recursive)
    total_images = len(image_paths)
    run_started = time.perf_counter()

    column_names = value_columns or OUTPUT_FIELDS
    column_names = [str(name).strip() for name in column_names if str(name).strip()]
    if not column_names:
        column_names = OUTPUT_FIELDS

    resolved_model_kind = _resolve_model_kind(
        model_kind or os.getenv(MODEL_KIND_ENV)
    )
    bert_path = _resolve_model_path(
        bert_model_path or os.getenv(BERT_MODEL_ENV), DEFAULT_BERT_MODEL_DIR
    )
    layoutlm_path = _resolve_model_path(
        layoutlm_model_path or os.getenv(LAYOUTLM_MODEL_ENV), DEFAULT_LAYOUTLM_MODEL_DIR
    )
    if resolved_model_kind == "auto":
        if layoutlm_path.exists():
            resolved_model_kind = "layoutlmv3"
        elif bert_path.exists():
            resolved_model_kind = "bert"
        else:
            resolved_model_kind = "baseline"
    _notify(f"model:{resolved_model_kind}")

    bert_bundle: BertBundle | None = None
    layoutlm_bundle: LayoutLMv3Bundle | None = None
    if resolved_model_kind == "bert":
        bert_bundle = _load_bert_bundle(bert_path)
    elif resolved_model_kind == "layoutlmv3":
        layoutlm_bundle = _load_layoutlm_bundle(layoutlm_path)
    elif resolved_model_kind not in {"baseline", "baseline_raw"}:
        raise ValueError(
            "Unknown model kind. Use 'layoutlmv3', 'bert', 'baseline', "
            "'baseline_raw', or 'auto'."
        )

    rows: List[Dict[str, str]] = []
    output = output_path or DEFAULT_OUTPUT

    for index, image_path in enumerate(image_paths, start=1):
        elapsed_text = _format_elapsed(time.perf_counter() - run_started)
        progress_tag = f"[{index}/{total_images} | {elapsed_text}]"
        _notify(f"OCR: {image_path} {progress_tag}")
        fields: Dict[str, str | None]
        if resolved_model_kind == "layoutlmv3":
            if layoutlm_bundle is None:
                raise RuntimeError("LayoutLMv3 bundle is not loaded.")
            image, words, raw_boxes = run_ocr_with_boxes(image_path, lang=lang)
            if words:
                width, height = image.size
                normalized_boxes = [
                    normalize_bbox(bbox, width, height) for bbox in raw_boxes
                ]
                fields = layoutlm_inference(
                    image, words, normalized_boxes, layoutlm_bundle
                )
            else:
                fields = {field: None for field in OUTPUT_FIELDS}
        elif resolved_model_kind == "bert":
            if bert_bundle is None:
                raise RuntimeError("BERT bundle is not loaded.")
            image, words, _ = run_ocr_with_boxes(image_path, lang=lang)
            ocr_text = pytesseract.image_to_string(image, lang=lang)
            fields = bert_inference(ocr_text, bert_bundle, words=words)
        elif resolved_model_kind == "baseline_raw":
            image = Image.open(image_path)
            fields = baseline_extract_raw(image, lang=lang)
        else:
            image = Image.open(image_path)
            fields = baseline_extract(image, lang=lang)

        table_row = build_table_row(index, image_path.name, fields, column_names)
        rows.append(table_row)
        if row_callback is not None:
            try:
                row_callback(table_row, column_names)
            except Exception as exc:  # pragma: no cover - best effort notifier
                print(f"Row callback failed: {exc}", file=sys.stderr)

    write_csv(rows, output, column_names)
    final_elapsed = _format_elapsed(time.perf_counter() - run_started)
    _notify(
        f"Wrote {output} ({len(rows)} rows). [Total time: {final_elapsed}]"
    )
    return output


def run_validation_script(output_path: pathlib.Path) -> int:
    if not output_path.exists():
        print(
            f"Cannot find OCR output at {output_path}; skipping validation.",
            file=sys.stderr,
        )
        return 1
    validator_path = (
        pathlib.Path(__file__).resolve().parent
        / "result"
        / "validate"
        / "validate_ocr.py"
    )
    if not validator_path.exists():
        print(
            f"Validator script not found at {validator_path}; skipping validation.",
            file=sys.stderr,
        )
        return 1
    python_executable = sys.executable or "python3"
    print(f"Running validator: {validator_path}")
    try:
        result = subprocess.run(
            [python_executable, str(validator_path), "--ocr", str(output_path)],
            check=False,
        )
    except OSError as exc:
        print(f"Failed to launch validator: {exc}", file=sys.stderr)
        return 1
    if result.returncode != 0:
        print(
            f"Validator exited with status {result.returncode}. See validation logs for details.",
            file=sys.stderr,
        )
    return result.returncode
