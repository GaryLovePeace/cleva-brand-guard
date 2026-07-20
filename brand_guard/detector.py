from __future__ import annotations

import base64
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.fuzz import ratio as fuzzy_ratio


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets" / "logos"


BRAND_RULES: dict[str, dict[str, Any]] = {
    "Vacmaster": {
        "brand_terms": ["Vacmaster"],
        "forbidden_terms": [
            {"pattern": r"\bwet\s*/\s*dry\b", "message": "建议使用 ‘Wet and Dry’，不要使用 ‘Wet/Dry’。"},
            {"pattern": r"\bvac\b", "message": "建议使用 ‘Vacuum’，不要将 ‘Vac’ 作为正式产品术语。"},
            {"pattern": r"\bhoover\b", "message": "不要将 ‘Hoover’ 当作通用产品名称。"},
        ],
        "legacy_palettes": [
            {"name": "Vacmaster Professional 黄黑子品牌", "palette": ["#F2AF32", "#231815"]},
        ],
        "safe_space_ratio": 0.20,
        # Vacmaster is a combined mark: the swirl icon and the custom wordmark
        # are assessed separately after the full-logo location is found.
        "component_analysis": {
            "components": [
                {"key": "icon", "label": "旋涡图标", "x_start": 0.0, "x_end": 343 / 1578},
                {"key": "wordmark", "label": "品牌字标（Vacmaster）", "x_start": 343 / 1578, "x_end": 1530 / 1578},
            ]
        },
        "references": [
            {
                "name": "Vacmaster primary blue/black",
                "file": "vacmaster_primary_blue_black.png",
                "palette": ["#005EB8", "#000000"],
            },
            {
                "name": "Vacmaster secondary white",
                "file": "vacmaster_secondary_white.png",
                "palette": ["#FFFFFF"],
            },
        ],
    },
    "LawnMaster": {
        "brand_terms": ["LawnMaster"],
        "forbidden_terms": [],
        "legacy_palettes": [
            {"name": "LawnMaster 2018 绿色旧版", "palette": ["#B9CB05"]},
            {"name": "LawnMaster 2018 橙色旧版", "palette": ["#E37226"]},
        ],
        "safe_space_ratio": 0.22,
        "references": [
            {
                "name": "LawnMaster primary orange",
                "file": "lawnmaster_primary_orange.png",
                "palette": ["#FF6A13"],
            },
            {
                "name": "LawnMaster secondary black",
                "file": "lawnmaster_secondary_black.png",
                "palette": ["#000000"],
            },
            {
                "name": "LawnMaster secondary white",
                "file": "lawnmaster_secondary_white.png",
                "palette": ["#FFFFFF"],
            },
        ],
    },
    "Cleva": {
        "brand_terms": ["Cleva"],
        "forbidden_terms": [],
        "legacy_palettes": [
            {"name": "Cleva 2018 灰绿旧版", "palette": ["#53565A", "#78BE20"]},
            {"name": "Cleva 旧版橙灰组合", "palette": ["#E87722", "#53565A"]},
        ],
        "safe_space_ratio": 0.20,
        "references": [
            {
                "name": "Cleva primary white",
                "file": "cleva_primary_white.png",
                "palette": ["#FFFFFF"],
            },
            {
                "name": "Cleva secondary black",
                "file": "cleva_secondary_black.png",
                "palette": ["#000000"],
            },
        ],
    },
}

CHANNEL_MIN_WIDTH = {
    "不检查 Logo 最小像素尺寸（推荐）": 0,
    "网站 / 横幅（暂定工程阈值，非正式规范）": 120,
    "社交媒体（暂定工程阈值，非正式规范）": 100,
    "Amazon / 电商（暂定工程阈值，非正式规范）": 80,
    "自定义最小宽度（仅供工程测试）": 0,
}



def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_hex(rgb: Iterable[float]) -> str:
    r, g, b = [int(np.clip(round(x), 0, 255)) for x in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def load_rgb_image(data: bytes | str | Path | Image.Image) -> np.ndarray:
    if isinstance(data, Image.Image):
        pil = data.convert("RGB")
    elif isinstance(data, (str, Path)):
        pil = Image.open(data).convert("RGB")
    else:
        pil = Image.open(io.BytesIO(data)).convert("RGB")
    return np.array(pil)


def _load_reference(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rgba = np.array(Image.open(path).convert("RGBA"))
    alpha = rgba[:, :, 3]
    if not np.any(alpha > 10):
        raise ValueError(f"Reference has no foreground: {path}")
    ys, xs = np.where(alpha > 10)
    rgba = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    alpha = rgba[:, :, 3]
    mask = (alpha > 20).astype(np.uint8) * 255
    return rgba[:, :, :3], mask


def _make_feature_maps(gray: np.ndarray) -> dict[str, np.ndarray]:
    blur = cv2.GaussianBlur(gray, (0, 0), 5)
    bright_local = cv2.subtract(gray, blur)
    dark_local = cv2.subtract(blur, gray)
    return {
        "bright_global": (gray > 195).astype(np.uint8) * 255,
        "dark_global": (gray < 75).astype(np.uint8) * 255,
        "bright_local": (bright_local > 24).astype(np.uint8) * 255,
        "dark_local": (dark_local > 24).astype(np.uint8) * 255,
    }


def _top_peaks(score_map: np.ndarray, count: int = 2, radius: int = 35) -> list[tuple[float, tuple[int, int]]]:
    work = score_map.copy()
    peaks: list[tuple[float, tuple[int, int]]] = []
    for _ in range(count):
        _, max_value, _, max_loc = cv2.minMaxLoc(work)
        if not np.isfinite(max_value):
            break
        peaks.append((float(max_value), max_loc))
        x, y = max_loc
        x0, x1 = max(0, x - radius), min(work.shape[1], x + radius + 1)
        y0, y1 = max(0, y - radius), min(work.shape[0], y + radius + 1)
        work[y0:y1, x0:x1] = -1
    return peaks


def _nms(candidates: list[dict[str, Any]], iou_threshold: float = 0.30, limit: int = 8) -> list[dict[str, Any]]:
    def iou(a: dict[str, Any], b: dict[str, Any]) -> float:
        ax1, ay1, ax2, ay2 = a["bbox"]
        bx1, by1, bx2, by2 = b["bbox"]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / union if union else 0.0

    kept: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda x: x["final_score"], reverse=True):
        if all(iou(candidate, existing) < iou_threshold for existing in kept):
            kept.append(candidate)
        if len(kept) >= limit:
            break
    return kept


def _palette_quality(crop_rgb: np.ndarray, resized_mask: np.ndarray, palette: list[str]) -> tuple[float, list[str]]:
    if crop_rgb.size == 0:
        return 0.0, []
    eroded = cv2.erode((resized_mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    pixels = crop_rgb[eroded > 0]
    if len(pixels) < 10:
        pixels = crop_rgb[resized_mask > 0]
    if len(pixels) == 0:
        return 0.0, []

    expected = np.array([hex_to_rgb(c) for c in palette], dtype=np.float32)
    pix = pixels.astype(np.float32)
    distances = np.linalg.norm(pix[:, None, :] - expected[None, :, :], axis=2)
    nearest = distances.min(axis=1)
    # Smooth score; anti-aliasing and JPEG compression are tolerated.
    quality = float(np.mean(np.exp(-nearest / 65.0)))

    # Dominant colours for reporting.
    sample = pix[:: max(1, len(pix) // 2500)].astype(np.float32)
    if len(sample) >= 3:
        k = min(3, len(sample))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        compactness, labels, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.ravel(), minlength=k)
        centers = centers[np.argsort(-counts)]
        dominant = [rgb_to_hex(c) for c in centers]
    else:
        dominant = [rgb_to_hex(np.median(pix, axis=0))]
    return quality, dominant


def _safe_space_check(rgb: np.ndarray, bbox: tuple[int, int, int, int], ratio: float) -> dict[str, Any]:
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    logo_h = max(1, y2 - y1)
    required = max(4, round(logo_h * ratio))
    margins = {"left": x1, "top": y1, "right": width - x2, "bottom": height - y2}
    edge_ok = all(v >= required for v in margins.values())

    ex1, ey1 = max(0, x1 - required), max(0, y1 - required)
    ex2, ey2 = min(width, x2 + required), min(height, y2 + required)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 70, 160)
    ring = np.zeros_like(edges, dtype=bool)
    ring[ey1:ey2, ex1:ex2] = True
    ring[y1:y2, x1:x2] = False
    ring_pixels = edges[ring]
    edge_density = float(np.mean(ring_pixels > 0)) if ring_pixels.size else 0.0
    nearby_ok = edge_density < 0.17
    return {
        "required_px": required,
        "margins_px": margins,
        "edge_density_near_logo": round(edge_density, 4),
        "edge_clear": edge_ok,
        "nearby_clear": nearby_ok,
        "pass": edge_ok and nearby_ok,
    }



def _component_status(score: float) -> str:
    if score >= 0.72:
        return "PASS"
    if score >= 0.46:
        return "REVIEW"
    return "FAIL"


def _analyse_logo_components(
    rgb: np.ndarray,
    detection: dict[str, Any],
) -> list[dict[str, Any]]:
    """Score sub-parts of a detected combined logo.

    Full-logo matching can hide where a deformation occurred. For Vacmaster we
    therefore compare the swirl and the custom wordmark independently. This is
    a geometric logo comparison; the wordmark is not treated as a normal font.
    """
    rules = BRAND_RULES[detection["brand"]]
    config = rules.get("component_analysis")
    if not config:
        return []

    reference_info = next(
        (x for x in rules["references"] if x["file"] == detection["reference_file"]),
        rules["references"][0],
    )
    _, ref_mask = _load_reference(ASSET_DIR / reference_info["file"])
    ref_h, ref_w = ref_mask.shape

    x1, y1, x2, y2 = detection["bbox"]
    crop = rgb[max(0, y1):min(rgb.shape[0], y2), max(0, x1):min(rgb.shape[1], x2)]
    if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 10:
        return []
    crop = cv2.resize(crop, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
    maps = _make_feature_maps(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))

    expected_rgb = np.array([hex_to_rgb(c) for c in reference_info["palette"]], dtype=np.float32)
    # Segment by distance to the authorised logo palette. This handles the blue
    # Vacmaster swirl more reliably than a fixed grayscale threshold.
    pixel_distances = np.linalg.norm(
        crop.astype(np.float32)[:, :, None, :] - expected_rgb[None, None, :, :],
        axis=3,
    )
    observed = (pixel_distances.min(axis=2) < 92).astype(np.uint8) * 255
    foreground_ratio = float(np.mean(observed > 0))
    if foreground_ratio < 0.015 or foreground_ratio > 0.70:
        expected_luma = float(np.mean(0.2126 * expected_rgb[:, 0] + 0.7152 * expected_rgb[:, 1] + 0.0722 * expected_rgb[:, 2]))
        preferred_map = "bright_global" if expected_luma >= 175 else "dark_global"
        observed = maps[preferred_map]
    else:
        preferred_map = "palette_distance"

    actual_w = max(1, x2 - x1)
    results: list[dict[str, Any]] = []
    for part in config["components"]:
        sx1 = int(round(ref_w * float(part["x_start"])))
        sx2 = int(round(ref_w * float(part["x_end"])))
        sx1 = max(0, min(sx1, ref_w - 1))
        sx2 = max(sx1 + 2, min(sx2, ref_w))
        template_part = ref_mask[:, sx1:sx2]
        observed_part = observed[:, sx1:sx2]
        if template_part.size == 0 or observed_part.size == 0:
            continue
        score = float(cv2.matchTemplate(observed_part, template_part, cv2.TM_CCOEFF_NORMED)[0, 0])
        if not np.isfinite(score):
            score = 0.0
        score = max(-1.0, min(1.0, score))
        status = _component_status(score)
        ax1 = x1 + int(round(actual_w * float(part["x_start"])))
        ax2 = x1 + int(round(actual_w * float(part["x_end"])))
        if part["key"] == "icon":
            message = {
                "PASS": "旋涡图标轮廓与官方模板基本一致。",
                "REVIEW": "旋涡图标相似度一般，建议复核旋转方向、圈层数量和外轮廓。",
                "FAIL": "旋涡图标与官方模板差异明显，可能是 AI 重绘或使用了错误图标。",
            }[status]
        else:
            message = {
                "PASS": "Vacmaster 品牌字标轮廓与官方模板基本一致。",
                "REVIEW": "Vacmaster 品牌字标需复核字母造型、字距和笔画。",
                "FAIL": "Vacmaster 品牌字标与官方模板差异明显。",
            }[status]
        results.append(
            {
                "key": part["key"],
                "label": part["label"],
                "score": round(score, 4),
                "status": status,
                "bbox": [int(ax1), int(y1), int(ax2), int(y2)],
                "map_type": preferred_map,
                "message": message,
            }
        )
    return results


def detect_logos(
    rgb: np.ndarray,
    brands: list[str],
    min_width_px: int = 0,
    min_shape_score: float = 0.42,
) -> list[dict[str, Any]]:
    height, width = rgb.shape[:2]
    # Work on a moderate-sized copy so the detector remains practical in Streamlit.
    resize_factor = min(1.0, 900 / width)
    if resize_factor < 1.0:
        work_rgb = cv2.resize(rgb, None, fx=resize_factor, fy=resize_factor, interpolation=cv2.INTER_AREA)
    else:
        work_rgb = rgb.copy()
    work_gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    maps = _make_feature_maps(work_gray)
    wh, ww = work_rgb.shape[:2]

    all_candidates: list[dict[str, Any]] = []
    for brand in brands:
        rules = BRAND_RULES[brand]
        references = rules["references"]
        _, ref_mask = _load_reference(ASSET_DIR / references[0]["file"])
        ref_h, ref_w = ref_mask.shape

        min_search = max(36, round(ww * 0.03))
        max_search = min(round(ww * 0.42), 420)
        width_parts: list[np.ndarray] = []
        if min_search <= min(120, max_search):
            width_parts.append(np.arange(min_search, min(120, max_search) + 1, 8))
        if max_search >= 120:
            width_parts.append(np.arange(max(120, min_search), min(300, max_search) + 1, 10))
        if max_search >= 300:
            width_parts.append(np.arange(max(300, min_search), max_search + 1, 20))
        widths = np.unique(np.concatenate(width_parts).astype(int)) if width_parts else np.array([min_search])

        # Stage 1: coarse scale search at the official aspect ratio.
        coarse: list[dict[str, Any]] = []
        for map_name, feature_map in maps.items():
            for target_w in widths:
                target_h = max(7, round(target_w * ref_h / ref_w))
                if target_h >= wh or target_w >= ww:
                    continue
                interpolation = cv2.INTER_AREA if target_w < ref_w else cv2.INTER_LINEAR
                template = cv2.resize(ref_mask, (int(target_w), int(target_h)), interpolation=interpolation)
                score_map = cv2.matchTemplate(feature_map, template, cv2.TM_CCOEFF_NORMED)
                for shape_score, (x, y) in _top_peaks(score_map, count=2, radius=max(18, target_w // 4)):
                    if shape_score >= 0.34:
                        coarse.append(
                            {
                                "map_name": map_name,
                                "x": x,
                                "y": y,
                                "w": int(target_w),
                                "h": int(target_h),
                                "shape_score": float(shape_score),
                            }
                        )

        # Large, clear logos should not lose to tiny text fragments. Use a mild size
        # prior only for selecting local-refinement seeds, not for the final score.
        for item in coarse:
            item["seed_score"] = item["shape_score"] + 0.06 * min(1.0, item["w"] / max(1.0, ww * 0.18))
        coarse.sort(key=lambda c: c["seed_score"], reverse=True)

        # Stage 2: refine scale and aspect ratio only around the strongest local areas.
        refined: list[dict[str, Any]] = []
        for seed in coarse[:18]:
            map_name = seed["map_name"]
            feature_map = maps[map_name]
            pad = max(18, round(seed["w"] * 0.10))
            rx1 = max(0, seed["x"] - pad)
            ry1 = max(0, seed["y"] - pad)
            rx2 = min(ww, seed["x"] + seed["w"] + pad)
            ry2 = min(wh, seed["y"] + seed["h"] + pad)
            roi = feature_map[ry1:ry2, rx1:rx2]

            for width_factor in [0.94, 0.97, 1.00, 1.03, 1.06]:
                target_w = max(24, round(seed["w"] * width_factor))
                for aspect_factor in [0.90, 0.95, 1.00, 1.05, 1.10]:
                    target_h = max(7, round(target_w * ref_h / ref_w * aspect_factor))
                    if target_w >= roi.shape[1] or target_h >= roi.shape[0]:
                        continue
                    interpolation = cv2.INTER_AREA if target_w < ref_w else cv2.INTER_LINEAR
                    template = cv2.resize(ref_mask, (target_w, target_h), interpolation=interpolation)
                    local_scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
                    _, shape_score, _, local_loc = cv2.minMaxLoc(local_scores)
                    if shape_score < min_shape_score:
                        continue
                    x = rx1 + local_loc[0]
                    y = ry1 + local_loc[1]
                    x2, y2 = x + target_w, y + target_h
                    crop = work_rgb[y:y2, x:x2]

                    best_ref = None
                    best_colour = -1.0
                    best_dominant: list[str] = []
                    for ref_info in references:
                        colour_quality, dominant = _palette_quality(crop, template, ref_info["palette"])
                        if colour_quality > best_colour:
                            best_colour = colour_quality
                            best_ref = ref_info
                            best_dominant = dominant

                    legacy_name = None
                    legacy_score = -1.0
                    for legacy in rules.get("legacy_palettes", []):
                        legacy_quality, _ = _palette_quality(crop, template, legacy["palette"])
                        if legacy_quality > legacy_score:
                            legacy_score = legacy_quality
                            legacy_name = legacy["name"]

                    size_quality = min(1.0, target_w / max(1.0, ww * 0.20))
                    final_score = 0.74 * shape_score + 0.18 * best_colour + 0.08 * size_quality
                    min_candidate_w = max(32, ww * 0.055)
                    if target_w < min_candidate_w and not (shape_score >= 0.76 and best_colour >= 0.65):
                        continue
                    if final_score < 0.59:
                        continue
                    refined.append(
                        {
                            "brand": brand,
                            "reference": best_ref["name"],
                            "reference_file": best_ref["file"],
                            "bbox_work": (x, y, x2, y2),
                            "shape_score": float(shape_score),
                            "color_score": float(best_colour),
                            "final_score": float(final_score),
                            "map_type": map_name,
                            "aspect_factor": float(aspect_factor),
                            "dominant_colors": best_dominant,
                            "legacy_palette_match": legacy_name,
                            "legacy_palette_score": float(legacy_score),
                        }
                    )

        refined.sort(key=lambda c: c["final_score"], reverse=True)
        all_candidates.extend(refined[:22])

    for c in all_candidates:
        x1, y1, x2, y2 = c.pop("bbox_work")
        c["bbox"] = tuple(round(v / resize_factor) for v in (x1, y1, x2, y2))

    detections = _nms(all_candidates, iou_threshold=0.25, limit=6)
    output: list[dict[str, Any]] = []
    for idx, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = detection["bbox"]
        w = x2 - x1
        shape = detection["shape_score"]
        color = detection["color_score"]
        aspect_dev = abs(detection["aspect_factor"] - 1.0)
        safe = _safe_space_check(rgb, detection["bbox"], BRAND_RULES[detection["brand"]]["safe_space_ratio"])

        legacy_score = float(detection.get("legacy_palette_score", -1.0))
        legacy_name = detection.get("legacy_palette_match")
        legacy_likely = bool(legacy_name and legacy_score >= 0.68 and legacy_score > color + 0.055)

        issues: list[str] = []
        if shape < 0.58:
            issues.append("Logo 轮廓相似度较低，可能存在 AI 变形，也可能是误检。")
        elif shape < 0.75:
            issues.append("Logo 轮廓未达到自动通过阈值，建议人工复核字形、图标和间距。")
        if color < 0.52:
            issues.append("Logo 颜色与当前允许色板差异较大，或背景干扰较强。")
        if legacy_likely:
            issues.append(f"颜色更接近“{legacy_name}”，可能使用了旧版或独立子品牌配色。")
        if aspect_dev > 0.055:
            issues.append(f"疑似存在纵向拉伸或压缩，比例系数为 {detection['aspect_factor']:.2f}×。")
        if min_width_px and w < min_width_px:
            issues.append(f"Logo 宽度为 {w}px，低于所选暂定工程阈值 {min_width_px}px。")
        if not safe["edge_clear"]:
            issues.append("Logo 距离画面边缘过近，不满足当前安全空间初检规则。")
        if not safe["nearby_clear"]:
            issues.append("Logo 安全空间内可能存在文字、产品或其他视觉元素干扰。")

        if shape < 0.50 or color < 0.25:
            status = "FAIL"
        elif legacy_likely and legacy_score > 0.84 and color < 0.58:
            status = "FAIL"
        elif shape >= 0.75 and color >= 0.60 and not legacy_likely and aspect_dev <= 0.055 and safe["pass"] and (not min_width_px or w >= min_width_px):
            status = "PASS"
        else:
            status = "REVIEW"

        components = _analyse_logo_components(rgb, detection)
        for component in components:
            if component["status"] == "FAIL":
                issues.append(component["message"])
            elif component["status"] == "REVIEW":
                issues.append(component["message"])
        if any(x["status"] == "FAIL" for x in components):
            status = "FAIL"
        elif any(x["status"] == "REVIEW" for x in components) and status == "PASS":
            status = "REVIEW"

        detection.update(
            {
                "id": f"LOGO-{idx:02d}",
                "status": status,
                "bbox": [int(v) for v in detection["bbox"]],
                "width_px": int(w),
                "height_px": int(y2 - y1),
                "aspect_deviation_pct": round(aspect_dev * 100, 1),
                "shape_score": round(shape, 4),
                "color_score": round(color, 4),
                "legacy_palette_score": round(legacy_score, 4),
                "legacy_palette_likely": legacy_likely,
                "final_score": round(detection["final_score"], 4),
                "safe_space": safe,
                "issues": issues,
                "components": components,
            }
        )
        output.append(detection)
    return output


def _clean_token(text: str) -> str:
    return re.sub(r"[_\W]+", "", text, flags=re.UNICODE)


def _best_single_word_recheck(
    rgb: np.ndarray,
    bbox: list[int],
    lang: str,
) -> dict[str, Any] | None:
    """Re-run OCR locally before treating low confidence as a content problem."""
    x1, y1, x2, y2 = bbox
    h, w = rgb.shape[:2]
    pad_x = max(4, round((x2 - x1) * 0.12))
    pad_y = max(4, round((y2 - y1) * 0.35))
    crop = rgb[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
    if crop.size == 0:
        return None
    scale = 3 if max(crop.shape[:2]) < 300 else 2
    enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_RGB2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants = [enlarged, gray, otsu]

    candidates: list[dict[str, Any]] = []
    for variant in variants:
        try:
            local = pytesseract.image_to_data(
                variant,
                lang=lang,
                config="--psm 8",
                output_type=pytesseract.Output.DATAFRAME,
            )
        except pytesseract.TesseractError:
            continue
        if local is None or local.empty:
            continue
        local = local.dropna(subset=["text"]).copy()
        local["text"] = local["text"].astype(str).str.strip()
        local = local[local["text"] != ""]
        for _, row in local.iterrows():
            text = str(row["text"])
            cleaned = _clean_token(text)
            conf = float(row.get("conf", -1))
            if len(cleaned) >= 2 and conf >= 0:
                candidates.append({"text": text, "cleaned": cleaned, "confidence": conf})
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x["confidence"], len(x["cleaned"])), reverse=True)
    best = candidates[0]
    return {
        "text": best["text"],
        "cleaned": best["cleaned"],
        "confidence": round(float(best["confidence"]), 1),
    }


def run_ocr(rgb: np.ndarray, lang: str, brands: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        data = pytesseract.image_to_data(rgb, lang=lang, config="--psm 11", output_type=pytesseract.Output.DATAFRAME)
    except pytesseract.TesseractError as exc:
        return [], [{
            "type": "OCR_ERROR",
            "severity": "HIGH",
            "actionable": True,
            "text": "",
            "bbox": None,
            "message": f"OCR 执行失败。请检查所选语言包是否已安装：{lang}。错误信息：{exc}",
        }]
    if data is None or data.empty:
        return [], []
    data = data.dropna(subset=["text"]).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data = data[data["text"] != ""]

    words: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    expected_terms = [term for brand in brands for term in BRAND_RULES[brand]["brand_terms"]]

    for _, row in data.iterrows():
        raw_text = str(row["text"])
        conf = float(row.get("conf", -1))
        box = [int(row["left"]), int(row["top"]), int(row["left"] + row["width"]), int(row["top"] + row["height"])]
        cleaned_raw = _clean_token(raw_text)
        recheck = None
        # A low global OCR confidence is not automatically a typo. Recheck the
        # word in a larger, isolated crop before creating a finding.
        if conf >= 0 and conf < 60 and len(cleaned_raw) >= 4 and (box[3] - box[1]) >= 10:
            recheck = _best_single_word_recheck(rgb, box, lang)

        effective_text = raw_text
        effective_conf = conf
        locally_verified = False
        if recheck and recheck["confidence"] >= 70:
            effective_text = recheck["text"]
            effective_conf = float(recheck["confidence"])
            locally_verified = True

        word = {
            "text": raw_text,
            "effective_text": effective_text,
            "confidence": round(conf, 1),
            "effective_confidence": round(effective_conf, 1),
            "locally_verified": locally_verified,
            "bbox": box,
        }
        if recheck:
            word["local_recheck_text"] = recheck["text"]
            word["local_recheck_confidence"] = recheck["confidence"]
        words.append(word)

        cleaned = _clean_token(effective_text)
        if len(cleaned) >= 4:
            for expected in expected_terms:
                similarity = fuzzy_ratio(cleaned.lower(), expected.lower())
                if 70 <= similarity < 100:
                    findings.append(
                        {
                            "type": "BRAND_SPELLING",
                            "severity": "HIGH" if similarity >= 82 else "MEDIUM",
                            "actionable": True,
                            "text": effective_text,
                            "bbox": box,
                            "message": f"疑似将品牌名 ‘{expected}’ 写错，当前文字相似度为 {similarity}%。",
                        }
                    )

        if conf >= 0 and conf < 45 and len(cleaned_raw) >= 4 and (box[3] - box[1]) >= 10 and not locally_verified:
            findings.append(
                {
                    "type": "OCR_READABILITY_REVIEW",
                    "severity": "LOW",
                    "actionable": False,
                    "text": raw_text,
                    "bbox": box,
                    "message": "局部放大复识后仍不稳定。这是可读性提示，不等同于文字一定错误。",
                }
            )

        suspicious_target = effective_text if locally_verified else raw_text
        if re.search(r"[A-Za-z].*[|{}<>~^].*[A-Za-z]", suspicious_target):
            findings.append(
                {
                    "type": "SUSPICIOUS_GLYPHS",
                    "severity": "MEDIUM",
                    "actionable": True,
                    "text": suspicious_target,
                    "bbox": box,
                    "message": "检测到可疑混合字符，可能是 AI 生成文字发生了笔画或符号变形。",
                }
            )

    full_text = " ".join(w["effective_text"] for w in words)
    for brand in brands:
        for rule in BRAND_RULES[brand]["forbidden_terms"]:
            for match in re.finditer(rule["pattern"], full_text, flags=re.IGNORECASE):
                findings.append(
                    {
                        "type": "TERMINOLOGY",
                        "severity": "HIGH",
                        "actionable": True,
                        "text": match.group(0),
                        "bbox": None,
                        "message": rule["message"],
                    }
                )

    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for finding in findings:
        key = json.dumps(finding, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            unique.append(finding)
            seen.add(key)
    return words, unique


def _text_mask(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = 255 - bright
    # Select the sparser plausible foreground.
    bright_ratio = np.mean(bright > 0)
    dark_ratio = np.mean(dark > 0)
    candidates = [(abs(bright_ratio - 0.25), bright), (abs(dark_ratio - 0.25), dark)]
    return min(candidates, key=lambda x: x[0])[1]


def approximate_font_check(
    rgb: np.ndarray,
    words: list[dict[str, Any]],
    font_bytes: bytes | None,
) -> list[dict[str, Any]]:
    """A deliberately conservative raster similarity check.

    This does not prove a font family. It only compares OCR word silhouettes to an
    uploaded authorised font file and should be treated as a review signal.
    """
    if not font_bytes:
        return [
            {
                "status": "NOT_RUN",
                "message": "未上传公司授权的 TTF/OTF 字体，因此未执行字体家族轮廓比对；OCR 可读性检查仍已运行。",
            }
        ]

    import tempfile

    results: list[dict[str, Any]] = []
    with tempfile.NamedTemporaryFile(suffix=".ttf") as tmp:
        tmp.write(font_bytes)
        tmp.flush()
        for word in words:
            text = word["text"]
            if len(_clean_token(text)) < 3 or word["confidence"] < 35:
                continue
            x1, y1, x2, y2 = word["bbox"]
            crop = rgb[max(0, y1 - 2) : min(rgb.shape[0], y2 + 2), max(0, x1 - 2) : min(rgb.shape[1], x2 + 2)]
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                continue
            observed = _text_mask(crop)
            ys, xs = np.where(observed > 0)
            if not len(xs):
                continue
            observed = observed[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

            best = 0.0
            for size in range(max(8, crop.shape[0] - 5), crop.shape[0] + 10, 2):
                try:
                    font = ImageFont.truetype(tmp.name, size=size)
                except OSError:
                    return [{"status": "ERROR", "message": "无法打开上传的字体文件。"}]
                canvas = Image.new("L", (max(20, crop.shape[1] * 2), max(20, crop.shape[0] * 2)), 0)
                draw = ImageDraw.Draw(canvas)
                draw.text((2, 0), text, font=font, fill=255)
                arr = np.array(canvas)
                ys2, xs2 = np.where(arr > 0)
                if not len(xs2):
                    continue
                rendered = arr[ys2.min() : ys2.max() + 1, xs2.min() : xs2.max() + 1]
                rendered = cv2.resize(rendered, (observed.shape[1], observed.shape[0]), interpolation=cv2.INTER_AREA)
                score = float(cv2.matchTemplate(observed, rendered, cv2.TM_CCOEFF_NORMED)[0, 0])
                best = max(best, score)
            if best < 0.42:
                status = "REVIEW"
            else:
                status = "LIKELY_MATCH"
            results.append(
                {
                    "text": text,
                    "bbox": word["bbox"],
                    "similarity": round(best, 4),
                    "status": status,
                    "message": "这里只进行位图轮廓相似度比较，不能作为字体确权结论。",
                }
            )
    return results


def annotate_image(
    rgb: np.ndarray,
    logos: list[dict[str, Any]],
    ocr_findings: list[dict[str, Any]],
    font_findings: list[dict[str, Any]],
) -> np.ndarray:
    out = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    colour_map = {"PASS": (40, 170, 40), "REVIEW": (0, 165, 255), "FAIL": (30, 30, 220)}
    for logo in logos:
        x1, y1, x2, y2 = logo["bbox"]
        colour = colour_map[logo["status"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 3)
        label = f"{logo['id']} {logo['brand']} {logo['status']} {logo['shape_score']:.2f}"
        cv2.rectangle(out, (x1, max(0, y1 - 24)), (min(out.shape[1], x1 + 350), y1), colour, -1)
        cv2.putText(out, label, (x1 + 4, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        req = logo["safe_space"]["required_px"]
        cv2.rectangle(out, (max(0, x1 - req), max(0, y1 - req)), (min(out.shape[1] - 1, x2 + req), min(out.shape[0] - 1, y2 + req)), colour, 1)

        # Component boxes make it clear whether the icon or the wordmark is the
        # source of the problem instead of reporting only a generic logo issue.
        for component in logo.get("components", []):
            cx1, cy1, cx2, cy2 = component["bbox"]
            ccolour = colour_map[component["status"]]
            cv2.rectangle(out, (cx1, cy1), (cx2, cy2), ccolour, 2)
            short_name = "ICON" if component["key"] == "icon" else "WORDMARK"
            comp_label = f"{short_name} {component['status']} {component['score']:.2f}"
            ty = min(out.shape[0] - 5, cy2 + 17)
            cv2.putText(out, comp_label, (cx1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ccolour, 1, cv2.LINE_AA)

    for finding in ocr_findings:
        if finding.get("actionable", True) and finding.get("bbox"):
            x1, y1, x2, y2 = finding["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), (30, 30, 220), 2)
            cv2.putText(out, finding["type"], (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 220), 1, cv2.LINE_AA)

    for finding in font_findings:
        if finding.get("status") == "REVIEW" and finding.get("bbox"):
            x1, y1, x2, y2 = finding["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), (150, 50, 180), 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def build_report(
    rgb: np.ndarray,
    brands: list[str],
    channel: str,
    ocr_lang: str,
    font_bytes: bytes | None = None,
    min_width_override: int | None = None,
) -> dict[str, Any]:
    min_width = CHANNEL_MIN_WIDTH[channel] if min_width_override is None else max(0, int(min_width_override))
    logos = detect_logos(rgb, brands=brands, min_width_px=min_width)
    words, ocr_findings = run_ocr(rgb, lang=ocr_lang, brands=brands)
    font_findings = approximate_font_check(rgb, words, font_bytes)
    annotated = annotate_image(rgb, logos, ocr_findings, font_findings)

    actionable_ocr = [x for x in ocr_findings if x.get("actionable", True)]
    ocr_notices = [x for x in ocr_findings if not x.get("actionable", True)]
    all_components = [component for logo in logos for component in logo.get("components", [])]
    counts = {
        "logo_pass": sum(x["status"] == "PASS" for x in logos),
        "logo_review": sum(x["status"] == "REVIEW" for x in logos),
        "logo_fail": sum(x["status"] == "FAIL" for x in logos),
        "icon_issues": sum(x["key"] == "icon" and x["status"] != "PASS" for x in all_components),
        "wordmark_issues": sum(x["key"] == "wordmark" and x["status"] != "PASS" for x in all_components),
        "ocr_findings": len(actionable_ocr),
        "ocr_notices": len(ocr_notices),
        "font_review": sum(x.get("status") == "REVIEW" for x in font_findings),
    }
    if counts["logo_fail"] or any(x["severity"] == "HIGH" for x in actionable_ocr):
        overall = "FAIL"
    elif counts["logo_review"] or counts["ocr_findings"] or counts["font_review"]:
        overall = "REVIEW"
    elif counts["logo_pass"]:
        overall = "PASS"
    else:
        overall = "REVIEW"

    serializable = {
        "schema_version": "0.3.0",
        "overall_status": overall,
        "brands_checked": brands,
        "channel": channel,
        "engineering_min_logo_width_px": min_width,
        "ocr_language": ocr_lang,
        "image": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "summary": counts,
        "logos": logos,
        "ocr_words": words,
        "ocr_findings": ocr_findings,
        "font_findings": font_findings,
        "limitations": [
            "模板匹配对清晰、正视、尺寸较大的 Logo 最可靠；Vacmaster 已将旋涡图标与品牌字标分开评分，产品机身上的小 Logo、曲面 Logo、遮挡或强透视 Logo 仍可能需要人工复核。",
            "品牌指南中的 25 mm 属于物理尺寸。没有最终输出尺寸与 DPI 时无法严谨换算成像素；界面中的渠道像素阈值只是可选工程参考值，不是正式品牌规则。",
            "OCR 低置信度会先进行局部放大复识；低置信度本身只是识别提示，不等同于图片文字错误。",
            "字体检测仅在上传授权字体后进行位图轮廓比对，不能百分之百证明字体家族。",
            "数据库中保留旧版与待确认素材用于历史图片比对；旧素材被收录不代表其可用于 2026 新发布内容。",
        ],
    }
    return {"report": serializable, "annotated_rgb": annotated}


def image_to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def report_to_json_bytes(report: dict[str, Any]) -> bytes:
    return json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")


def report_to_html_bytes(report: dict[str, Any], original_rgb: np.ndarray, annotated_rgb: np.ndarray) -> bytes:
    def data_uri(arr: np.ndarray) -> str:
        return "data:image/png;base64," + base64.b64encode(image_to_png_bytes(arr)).decode("ascii")

    status_cn = {"PASS": "通过", "REVIEW": "需复核", "FAIL": "不通过"}
    rows = []
    component_rows = []
    for logo in report["logos"]:
        issue_text = "<br>".join(logo["issues"]) or "未发现自动问题。"
        legacy_text = ""
        if logo.get("legacy_palette_likely"):
            legacy_text = f"<br>疑似旧版：{logo.get('legacy_palette_match')}"
        rows.append(
            f"<tr><td>{logo['id']}</td><td>{logo['brand']}</td><td>{logo['reference']}</td>"
            f"<td class='{logo['status'].lower()}'>{status_cn.get(logo['status'], logo['status'])}</td><td>{logo['shape_score']:.3f}</td>"
            f"<td>{logo['color_score']:.3f}</td><td>{logo['width_px']}×{logo['height_px']}</td><td>{issue_text}{legacy_text}</td></tr>"
        )
        for component in logo.get("components", []):
            component_rows.append(
                f"<tr><td>{logo['id']}</td><td>{component['label']}</td>"
                f"<td class='{component['status'].lower()}'>{status_cn.get(component['status'], component['status'])}</td>"
                f"<td>{component['score']:.3f}</td><td>{component['message']}</td></tr>"
            )

    actionable = [x for x in report["ocr_findings"] if x.get("actionable", True)]
    notices = [x for x in report["ocr_findings"] if not x.get("actionable", True)]
    ocr_rows = [
        f"<tr><td>{item['severity']}</td><td>{item['type']}</td><td>{item['text']}</td><td>{item['message']}</td></tr>"
        for item in actionable
    ]
    notice_rows = [
        f"<tr><td>{item['type']}</td><td>{item['text']}</td><td>{item['message']}</td></tr>"
        for item in notices
    ]
    recheck_rows = []
    for word in report["ocr_words"]:
        if word.get("local_recheck_text"):
            recheck_rows.append(
                f"<tr><td>{word['text']}</td><td>{word['confidence']}</td>"
                f"<td>{word.get('local_recheck_text','')}</td><td>{word.get('local_recheck_confidence','')}</td>"
                f"<td>{word.get('effective_text',word['text'])}</td></tr>"
            )

    html = f"""<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'><title>Cleva 品牌规范检测报告</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',Arial,sans-serif;margin:28px;color:#222}} h1,h2{{margin-bottom:8px}}
.badge{{display:inline-block;padding:6px 12px;border-radius:16px;font-weight:700;background:#eee}}
.pass{{color:#157a15;font-weight:700}} .review{{color:#b36b00;font-weight:700}} .fail{{color:#bd1717;font-weight:700}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin-bottom:18px}} th,td{{border:1px solid #ddd;padding:7px;vertical-align:top}} th{{background:#f4f4f4}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} img{{max-width:100%;border:1px solid #ddd}}
.note{{background:#fff7df;border-left:4px solid #d49b00;padding:10px}}
</style></head><body>
<h1>Cleva Brand Guard v0.3 检测报告</h1>
<p>总体结论：<span class='badge {report['overall_status'].lower()}'>{status_cn.get(report['overall_status'], report['overall_status'])}</span></p>
<p>检测品牌：{', '.join(report['brands_checked'])} &nbsp; | &nbsp; 最小尺寸设置：{report['channel']} &nbsp; | &nbsp; 图片：{report['image']['width']}×{report['image']['height']}</p>
<div class='grid'><div><h2>原始图片</h2><img src='{data_uri(original_rgb)}'></div><div><h2>标注结果</h2><img src='{data_uri(annotated_rgb)}'></div></div>
<h2>完整 Logo 检测</h2><table><tr><th>ID</th><th>品牌</th><th>参考模板</th><th>状态</th><th>整体形状</th><th>颜色</th><th>尺寸</th><th>问题</th></tr>{''.join(rows) or '<tr><td colspan=8>未找到达到阈值的 Logo 候选。</td></tr>'}</table>
<h2>Logo 组件检测</h2><p>Vacmaster 的旋涡图标与品牌字标分别评分；品牌字标不是普通正文使用的字体。</p><table><tr><th>Logo ID</th><th>组件</th><th>状态</th><th>相似度</th><th>说明</th></tr>{''.join(component_rows) or '<tr><td colspan=5>所选品牌暂无可拆分组件。</td></tr>'}</table>
<h2>OCR / 术语问题</h2><p>低置信度会先进行局部放大复识，低置信度本身不等于图片文字错误。</p><table><tr><th>严重程度</th><th>类型</th><th>文字</th><th>说明</th></tr>{''.join(ocr_rows) or '<tr><td colspan=4>未发现需要处理的 OCR 或术语问题。</td></tr>'}</table>
<h2>OCR 识别提示</h2><table><tr><th>类型</th><th>文字</th><th>说明</th></tr>{''.join(notice_rows) or '<tr><td colspan=3>无提示。</td></tr>'}</table>
<h2>低置信度局部复识记录</h2><table><tr><th>全图初识</th><th>初识置信度</th><th>局部复识</th><th>局部置信度</th><th>采用结果</th></tr>{''.join(recheck_rows) or '<tr><td colspan=5>无局部复识记录。</td></tr>'}</table>
<h2>能力边界</h2><div class='note'><ul>{''.join(f'<li>{x}</li>' for x in report['limitations'])}</ul></div>
</body></html>"""
    return html.encode("utf-8")

