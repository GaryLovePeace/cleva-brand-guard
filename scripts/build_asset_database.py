from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "assets" / "source_library"
TEMPLATE_DIR = ROOT / "assets" / "logos"
DOCUMENT_DIR = ROOT / "assets" / "source_documents"
DATA_DIR = ROOT / "data"
SHEET_DIR = ROOT / "assets" / "contact_sheets"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SHEET_DIR.mkdir(parents=True, exist_ok=True)


def image_metadata(path: Path) -> dict[str, Any]:
    im0 = Image.open(path)
    im = im0.convert("RGBA")
    alpha = im.getchannel("A")
    has_transparency = alpha.getextrema()[0] < 255
    thumb = im.copy()
    thumb.thumbnail((500, 500))
    colors: Counter[tuple[int, int, int]] = Counter()
    for r, g, b, a in thumb.getdata():
        if a > 200:
            colors[(r, g, b)] += 1
    top = []
    for color, count in colors.most_common(20):
        # Keep meaningful flat colours; skip tiny anti-aliasing fragments.
        if count < max(4, int(sum(colors.values()) * 0.0005)):
            continue
        top.append(f"#{color[0]:02X}{color[1]:02X}{color[2]:02X}")
        if len(top) >= 5:
            break
    return {
        "width_px": im.width,
        "height_px": im.height,
        "image_mode": im0.mode,
        "has_transparency": has_transparency,
        "extracted_main_colors": ", ".join(top),
        "file_size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def classify_source(filename: str) -> dict[str, Any]:
    f = filename.lower()
    base: dict[str, Any] = {
        "asset_type": "主品牌 Logo",
        "variant": "",
        "source_period": "来源文件未注明",
        "approval_status": "待确认",
        "recommended_for_2026": "待确认",
        "detection_enabled": False,
        "guideline_alignment": "未在 2026 指南中逐文件确认",
        "documented_colors": "",
        "notes": "",
    }

    if filename.startswith("CLEVA") or filename.startswith("CLEVAr"):
        base["brand"] = "Cleva"
        if filename in {"CLEVA 橙.png", "CLEVA 白.png", "CLEVA 绿.png", "CLEVA 黑.png"}:
            base.update(
                asset_type="旧版主品牌 Logo",
                source_period="OLD / 2018 前后",
                approval_status="旧版归档",
                recommended_for_2026="否",
                guideline_alignment="不属于 2026 数字品牌指南当前配色体系",
                notes="原始目录位于 CLEVA/OLD。仅用于历史素材识别和旧图排查。",
            )
            color_map = {
                "CLEVA 橙.png": "旧版橙 #E87722 + 灰",
                "CLEVA 白.png": "白色",
                "CLEVA 绿.png": "旧版绿（文件像素约 #78BC27）+ 灰",
                "CLEVA 黑.png": "黑色",
            }
            base["documented_colors"] = color_map[filename]
            base["variant"] = filename.replace("CLEVA ", "").replace(".png", "")
        else:
            base["source_period"] = "CLEVA-201805"
            if filename == "CLEVAr B-T.png":
                base.update(
                    variant="黑色 / 透明背景",
                    approval_status="当前可用候选",
                    recommended_for_2026="是（形状与黑色用法符合；仍建议市场确认源文件版本）",
                    guideline_alignment="与 2026 指南黑色辅助 Logo 方向一致",
                    documented_colors="#000000",
                )
            elif filename == "CLEVAr W-T.png":
                base.update(
                    variant="白色 / 透明背景",
                    approval_status="当前可用候选",
                    recommended_for_2026="是（形状与白色用法符合；仍建议市场确认源文件版本）",
                    guideline_alignment="与 2026 指南白色主 Logo 方向一致",
                    documented_colors="#FFFFFF",
                )
            elif filename == "CLEVAr W B.png":
                base.update(
                    variant="白色 / 黑色底版",
                    approval_status="当前可用候选",
                    recommended_for_2026="是（底版示意，不建议作为检测模板）",
                    guideline_alignment="与 2026 指南白色 Logo 深色背景用法一致",
                    documented_colors="#FFFFFF / #000000",
                )
            else:
                base.update(
                    variant="2018 灰绿组合",
                    approval_status="旧版归档",
                    recommended_for_2026="否",
                    guideline_alignment="2026 指南已采用黑、白、金与灰阶体系，不再列出旧版绿色 Logo",
                    documented_colors="旧版 Cool Gray / Green",
                    notes="用于识别历史绿色 Cleva Logo；不应作为 2026 新素材的合规模板。",
                )

    elif filename.startswith("LawnMaster"):
        base["brand"] = "LawnMaster"
        if filename == "LawnMaster logo.jpg":
            base.update(
                asset_type="预览图",
                variant="橙色 Logo 预览",
                source_period="来源文件未注明",
                approval_status="仅供预览",
                recommended_for_2026="否（请使用透明 PNG 或矢量源文件）",
                guideline_alignment="视觉方向与 2026 橙色主 Logo 一致",
                documented_colors="#FF6A13（指南）；预览文件像素可能有压缩偏差",
                notes="JPG 带白底，不作为 Logo 检测模板。",
            )
        elif " O " in filename:
            base.update(
                source_period="Lawnmaster 201805",
                approval_status="当前可用候选",
                recommended_for_2026="是（橙色方向一致；文件像素 #E37226 与 2026 #FF6A13 不同，需确认是否需换最新版）",
                guideline_alignment="形状一致；颜色与 2026 指南存在明显版本差异",
                documented_colors="文件 #E37226；2026 指南 #FF6A13",
                variant="橙色 / " + ("透明背景" if " T." in filename else "黑底" if " B." in filename else "白底"),
                notes="这是需要重点补充最新版源文件的项目：旧文件橙色并非 2026 指南指定 #FF6A13。",
            )
        elif " G " in filename:
            base.update(
                source_period="Lawnmaster 201805",
                approval_status="旧版归档",
                recommended_for_2026="否",
                guideline_alignment="2026 指南仅列橙色、黑色和白色 Logo",
                documented_colors="旧版绿 #B9CB05（文件像素）",
                variant="绿色旧版",
                notes="用于识别旧图，不应作为 2026 新素材模板。",
            )

    elif filename.startswith("NoPull"):
        base.update(
            brand="LawnMaster",
            asset_type="功能 / 技术 Logo",
            variant="NoPull 蓝色",
            source_period="Lawnmaster 201805",
            approval_status="待品牌确认",
            recommended_for_2026="待确认",
            guideline_alignment="未出现在 2026 数字品牌指南",
            documented_colors="文件 #1B74AB",
            notes="文件存在，但 2026 指南未列出。需要确认是否仍在使用、适用产品和市场。",
        )

    elif filename.startswith("Vacmaster") or filename.startswith("VMP-"):
        base["brand"] = "Vacmaster"
        if filename == "Vacmaster logo.jpg":
            base.update(
                asset_type="预览图",
                variant="蓝黑主 Logo 预览",
                approval_status="仅供预览",
                recommended_for_2026="否（请使用透明 PNG 或矢量源文件）",
                guideline_alignment="视觉方向与 2026 主 Logo 一致",
                documented_colors="#005EB8 / #000000（指南）",
                notes="JPG 带白底，不作为检测模板。",
            )
        elif filename.startswith("Vacmaster B-B"):
            base.update(
                source_period="Vacmaster 201805",
                approval_status="当前可用候选",
                recommended_for_2026="是（颜色存在轻微版本差异，建议补充 2026 官方源文件）",
                guideline_alignment="主 Logo 方向一致",
                documented_colors="文件 #005CB9 / #000000；2026 指南 #005EB8 / #000000",
                variant="蓝黑主 Logo / " + ("透明背景" if " T." in filename else "白底"),
                notes="文件蓝 #005CB9 与指南 #005EB8 略有差异。检测模板已按 2026 指南颜色归一化。",
            )
        elif filename.startswith("Vacmaster W"):
            base.update(
                source_period="Vacmaster 201805",
                approval_status="当前可用候选",
                recommended_for_2026="是",
                guideline_alignment="与 2026 白色辅助 Logo 深色背景用法一致",
                documented_colors="#FFFFFF" + (" / #005CB9 底版" if " B." in filename else ""),
                variant="白色辅助 Logo / " + ("透明背景" if " T." in filename else "蓝底"),
            )
        else:
            base.update(
                asset_type="Vacmaster Professional 子品牌 Logo",
                source_period="Vacmaster Pro 201908",
                approval_status="独立子品牌 / 待确认",
                recommended_for_2026="仅在 Professional 品牌仍获授权时使用",
                guideline_alignment="未出现在 2026 数字品牌指南主章节",
                documented_colors="PANTONE 143 C；文件主色 #F2AF32；深色 #231815",
                variant="Professional 黄黑 / 黄白",
                notes="不可自动当作普通 Vacmaster 主 Logo。需确认 Professional 子品牌是否仍有效及适用市场。",
            )
    else:
        base["brand"] = "未分类"
    return base


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, path in enumerate(sorted(SOURCE_DIR.glob("*")), start=1):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        row = {
            "asset_id": f"SOURCE-{idx:03d}",
            "source_kind": "公司提供原始素材",
            "asset_present": True,
            "file_name": path.name,
            "relative_path": str(path.relative_to(ROOT)),
        }
        row.update(classify_source(path.name))
        row.update(image_metadata(path))
        rows.append(row)

    document_records = [
        {
            "file_name": "Cleva_Digital_Brand_Guidelines_2026.pdf",
            "brand": "All",
            "asset_type": "现行品牌规范",
            "variant": "2026 Digital Brand Guidelines",
            "source_period": "2026-03",
            "approval_status": "当前规范来源",
            "recommended_for_2026": "是",
            "guideline_alignment": "规则最高优先级来源",
            "documented_colors": "详见颜色数据库",
            "notes": "当前检测规则、颜色、Logo 用法、安全空间和字体要求的主要依据。",
        },
        {
            "file_name": "CLEVA_legacy_colour_plan.pdf",
            "brand": "Cleva",
            "asset_type": "旧版颜色规范",
            "variant": "CLEVA LOGO 色彩规划",
            "source_period": "旧版 / 2018 前后",
            "approval_status": "旧版归档",
            "recommended_for_2026": "否，仅用于历史比对",
            "guideline_alignment": "被 2026 指南取代",
            "documented_colors": "#53565A / #78BE20 / #E87722 / #101820",
            "notes": "已完整查看 4 页，记录旧版灰、绿、橙和近黑色。",
        },
        {
            "file_name": "cleva_TM_legacy.ai",
            "brand": "Cleva",
            "asset_type": "矢量源文件",
            "variant": "黑色 Cleva + TM",
            "source_period": "旧版",
            "approval_status": "旧版归档 / 待确认",
            "recommended_for_2026": "需品牌确认",
            "guideline_alignment": "形状接近当前，但商标标记为 TM 而非指南示例中的 ®",
            "documented_colors": "深色",
            "notes": "AI 文件为 PDF-compatible 单页文件，已渲染检查。不能因是矢量文件就自动视为 2026 当前版本。",
        },
        {
            "file_name": "Vacmaster-143C.eps",
            "brand": "Vacmaster Professional",
            "asset_type": "矢量源文件",
            "variant": "Professional 143C 单色",
            "source_period": "2019-08",
            "approval_status": "独立子品牌 / 待确认",
            "recommended_for_2026": "仅在 Professional 子品牌仍获授权时使用",
            "guideline_alignment": "未列入 2026 主指南",
            "documented_colors": "PANTONE 143 C",
            "notes": "EPS 含预览图，已检查。",
        },
        {
            "file_name": "Vacmaster_Pri-143C.eps",
            "brand": "Vacmaster Professional",
            "asset_type": "矢量源文件",
            "variant": "Professional 143C 黄黑",
            "source_period": "2019-08",
            "approval_status": "独立子品牌 / 待确认",
            "recommended_for_2026": "仅在 Professional 子品牌仍获授权时使用",
            "guideline_alignment": "未列入 2026 主指南",
            "documented_colors": "PANTONE 143 C / 深色",
            "notes": "EPS 含预览图，已检查。",
        },
        {
            "file_name": "CLEVA_email_signature_20231108.docx",
            "brand": "Cleva",
            "asset_type": "辅助使用文档",
            "variant": "邮件签名设置说明",
            "source_period": "2023-11",
            "approval_status": "历史辅助文档",
            "recommended_for_2026": "不能替代 2026 数字品牌指南",
            "guideline_alignment": "文档示例含旧版绿色 Cleva Logo 和 Calibri 邮件签名字体设置",
            "documented_colors": "旧版绿色 Cleva 示例",
            "notes": "已渲染检查全部 3 页；内容是 Outlook 邮件签名设置，不是当前数字营销图片 Logo 规范。",
        },
    ]
    for idx, info in enumerate(document_records, start=1):
        path = DOCUMENT_DIR / info["file_name"]
        row = {
            "asset_id": f"DOC-{idx:03d}",
            "source_kind": "公司提供规范/矢量/辅助文件",
            "asset_present": True,
            "relative_path": str(path.relative_to(ROOT)),
            "detection_enabled": False,
            "width_px": "",
            "height_px": "",
            "image_mode": "",
            "has_transparency": "",
            "extracted_main_colors": "",
            "file_size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        row.update(info)
        rows.append(row)

    template_map = {
        "vacmaster_primary_blue_black.png": ("Vacmaster", "主品牌 Logo", "2026 蓝黑检测模板", "#005EB8 / #000000"),
        "vacmaster_secondary_white.png": ("Vacmaster", "主品牌 Logo", "2026 白色检测模板", "#FFFFFF"),
        "lawnmaster_primary_orange.png": ("LawnMaster", "主品牌 Logo", "2026 橙色检测模板", "#FF6A13"),
        "lawnmaster_secondary_black.png": ("LawnMaster", "主品牌 Logo", "2026 黑色检测模板", "#000000"),
        "lawnmaster_secondary_white.png": ("LawnMaster", "主品牌 Logo", "2026 白色检测模板", "#FFFFFF"),
        "cleva_secondary_black.png": ("Cleva", "主品牌 Logo", "2026 黑色检测模板", "#000000"),
        "cleva_primary_white.png": ("Cleva", "主品牌 Logo", "2026 白色检测模板", "#FFFFFF"),
    }
    for idx, path in enumerate(sorted(TEMPLATE_DIR.glob("*.png")), start=1):
        brand, asset_type, variant, colors = template_map[path.name]
        row = {
            "asset_id": f"TEMPLATE-{idx:03d}",
            "source_kind": "系统归一化检测模板",
            "asset_present": True,
            "file_name": path.name,
            "relative_path": str(path.relative_to(ROOT)),
            "brand": brand,
            "asset_type": asset_type,
            "variant": variant,
            "source_period": "按 2026 指南归一化",
            "approval_status": "当前检测模板",
            "recommended_for_2026": "是（用于机器检测；正式发布仍应使用市场部官方源文件）",
            "detection_enabled": True,
            "guideline_alignment": "按 2026 指南形状方向与颜色规则整理",
            "documented_colors": colors,
            "notes": "检测模板，不替代品牌部门提供的 SVG/EPS/AI 正式源文件。",
        }
        row.update(image_metadata(path))
        rows.append(row)

    missing = [
        ("Cleva", "独立图标", "Cleva Icon - 黑色", "2026 指南第 4 页"),
        ("Cleva", "独立图标", "Cleva Icon - 白色", "2026 指南第 4 页"),
        ("Vacmaster", "独立图标", "Vacmaster Swirl Icon", "2026 指南第 12 页"),
        ("Vacmaster", "系列 Logo", "EasyClean", "2026 指南第 15 页"),
        ("Vacmaster", "功能 Logo", "HydroHeat Technology", "2026 指南第 15 页"),
        ("LawnMaster", "系列 Logo", "OcuMow - 主版本", "2026 指南第 26 页"),
        ("LawnMaster", "系列 Logo", "OcuMow - 辅助版本", "2026 指南第 26 页"),
        ("MX 24V", "共享电池系统 Logo", "MX 24V - 主版本", "2026 指南第 33 页"),
        ("MX 24V", "共享电池系统 Logo", "MX 24V - 辅助版本", "2026 指南第 33 页"),
    ]
    start = len(rows) + 1
    for i, (brand, asset_type, variant, source) in enumerate(missing, start=start):
        rows.append(
            {
                "asset_id": f"MISSING-{i:03d}",
                "source_kind": "指南要求但未收到源文件",
                "asset_present": False,
                "file_name": "",
                "relative_path": "",
                "brand": brand,
                "asset_type": asset_type,
                "variant": variant,
                "source_period": "2026",
                "approval_status": "缺少官方源文件",
                "recommended_for_2026": "需要补充后方可检测和规范使用",
                "detection_enabled": False,
                "guideline_alignment": source,
                "documented_colors": "见 2026 指南",
                "notes": "请向品牌/市场部门索取透明 PNG 与 SVG/EPS/AI 矢量版本；不要用 PDF 截图替代正式素材。",
                "width_px": "",
                "height_px": "",
                "image_mode": "",
                "has_transparency": "",
                "extracted_main_colors": "",
                "file_size_bytes": "",
                "sha256": "",
            }
        )
    return rows


COLOR_ROWS = [
    # Current 2026 core colours
    {"brand":"Cleva","group":"2026 核心网页色","name":"Black","hex":"#000000","rgb":"0, 0, 0","status":"当前规范","source":"2026 指南第 6 页","notes":""},
    {"brand":"Cleva","group":"2026 核心网页色","name":"White","hex":"#FFFFFF","rgb":"255, 255, 255","status":"当前规范","source":"2026 指南第 6 页","notes":""},
    {"brand":"Cleva","group":"2026 核心网页色","name":"Gold","hex":"#C8A768","rgb":"200, 167, 104","status":"当前规范","source":"2026 指南第 6 页","notes":"用于促销或 Add to basket 等重点提示"},
    {"brand":"Cleva","group":"2026 核心网页色","name":"Dark Grey","hex":"#7A7A7A","rgb":"122, 122, 122","status":"当前规范","source":"2026 指南第 6 页","notes":""},
    {"brand":"Cleva","group":"2026 核心网页色","name":"Mid Grey","hex":"#ABABAB","rgb":"171, 171, 171","status":"当前规范","source":"2026 指南第 6 页","notes":""},
    {"brand":"Cleva","group":"2026 核心网页色","name":"Light Grey","hex":"#F2F2F2","rgb":"242, 242, 242","status":"当前规范","source":"2026 指南第 6 页","notes":""},
    {"brand":"Vacmaster","group":"2026 主品牌色","name":"Vacmaster Blue","hex":"#005EB8","rgb":"0, 94, 184","status":"当前规范","source":"2026 指南第 14 页","notes":"公司旧文件主蓝像素常见为 #005CB9，存在版本差异"},
    {"brand":"Vacmaster","group":"2026 主品牌色","name":"Black","hex":"#000000","rgb":"0, 0, 0","status":"当前规范","source":"2026 指南第 14 页","notes":""},
    {"brand":"Vacmaster","group":"系列/功能 Logo","name":"Feature Grey","hex":"#8B9091","rgb":"139, 144, 145","status":"当前规范","source":"2026 指南第 15 页","notes":"EasyClean 辅助灰"},
    {"brand":"Vacmaster","group":"Premium Floorcare","name":"Premium Blue 1","hex":"#1A3E74","rgb":"26, 62, 116","status":"当前规范","source":"2026 指南第 19 页","notes":""},
    {"brand":"Vacmaster","group":"Premium Floorcare","name":"Premium Blue 2","hex":"#0F1B29","rgb":"15, 27, 41","status":"当前规范","source":"2026 指南第 19 页","notes":""},
    {"brand":"Vacmaster","group":"Premium Floorcare","name":"Premium Blue 3","hex":"#1F3751","rgb":"31, 55, 81","status":"当前规范","source":"2026 指南第 19 页","notes":""},
    {"brand":"Vacmaster","group":"Infographics","name":"Light Grey","hex":"#F2F2F2","rgb":"242, 242, 242","status":"当前规范（已规范化）","source":"2026 指南第 20 页","notes":"指南写成 #f2f2f2f2，疑似 8 位 HEX/排版错误；此处按 RGB 规范为 #F2F2F2"},
    {"brand":"Vacmaster","group":"Infographics","name":"Blue","hex":"#005EB8","rgb":"0, 94, 184","status":"当前规范","source":"2026 指南第 20 页","notes":""},
    {"brand":"Vacmaster","group":"Infographics","name":"Grass Green","hex":"#8BBF5F","rgb":"139, 191, 95","status":"当前规范","source":"2026 指南第 20 页","notes":""},
    {"brand":"Vacmaster","group":"Infographics","name":"Brown Overlay","hex":"#9A8479","rgb":"154, 132, 121","status":"需品牌确认","source":"2026 指南第 20 页","notes":"指南 RGB 为 154/132/121，但 HEX 误重复为 #8BBF5F；此处按 RGB 换算 #9A8479"},
    {"brand":"Vacmaster","group":"Infographics","name":"Highlight Yellow","hex":"#F2AF32","rgb":"242, 175, 50","status":"当前规范","source":"2026 指南第 20 页","notes":""},
    {"brand":"Vacmaster","group":"Infographics","name":"Black","hex":"#000000","rgb":"0, 0, 0","status":"当前规范","source":"2026 指南第 20 页","notes":""},
    {"brand":"LawnMaster","group":"2026 主品牌色","name":"LawnMaster Orange","hex":"#FF6A13","rgb":"255, 106, 19","status":"当前规范","source":"2026 指南第 25 页","notes":"公司 2018 PNG 为 #E37226，不等于 2026 指南色"},
    {"brand":"LawnMaster","group":"2026 主品牌色","name":"Black","hex":"#000000","rgb":"0, 0, 0","status":"当前规范","source":"2026 指南第 25 页","notes":""},
    {"brand":"LawnMaster","group":"Premium Garden","name":"Light Grey","hex":"#9F9F9F","rgb":"159, 159, 159","status":"当前规范","source":"2026 指南第 29 页","notes":""},
    {"brand":"LawnMaster","group":"Premium Garden","name":"Dark Grey","hex":"#424242","rgb":"65, 65, 65","status":"当前规范","source":"2026 指南第 29 页","notes":"PDF 文字 RGB 显示 65/65/65，对应 #414141；指南同时写 #424242，需品牌确认细微差异"},
    {"brand":"LawnMaster","group":"Infographics","name":"Light Grey","hex":"#F2F2F2","rgb":"242, 242, 242","status":"当前规范（已规范化）","source":"2026 指南第 30 页","notes":"指南写成 #f2f2f2f2，按 RGB 规范化"},
    {"brand":"LawnMaster","group":"Infographics","name":"Grass Green","hex":"#8BBF5F","rgb":"139, 191, 95","status":"当前规范","source":"2026 指南第 30 页","notes":""},
    {"brand":"LawnMaster","group":"Infographics","name":"Dark Grey","hex":"#4D4D4D","rgb":"77, 77, 77","status":"当前规范","source":"2026 指南第 30 页","notes":""},
    {"brand":"LawnMaster","group":"Infographics","name":"Brown","hex":"#A67C52","rgb":"156, 124, 82","status":"需品牌确认","source":"2026 指南第 30 页","notes":"RGB 156/124/82 实际换算 #9C7C52，指南写 #A67C52；存在差异"},
    {"brand":"LawnMaster","group":"Infographics","name":"Orange","hex":"#FF6A13","rgb":"255, 106, 19","status":"当前规范","source":"2026 指南第 30 页","notes":""},
    {"brand":"LawnMaster","group":"Infographics","name":"Black","hex":"#000000","rgb":"0, 0, 0","status":"当前规范","source":"2026 指南第 30 页","notes":""},
    {"brand":"MX 24V","group":"2026 主品牌色","name":"Black","hex":"#000000","rgb":"0, 0, 0","status":"当前规范","source":"2026 指南第 35 页","notes":""},
    {"brand":"MX 24V","group":"2026 主品牌色","name":"Grey","hex":"#8E8E8E","rgb":"142, 142, 142","status":"当前规范","source":"2026 指南第 35 页","notes":""},
    # Legacy Cleva 2018 colour plan
    {"brand":"Cleva","group":"旧版 CLEVA 色彩规划","name":"Cool Gray 11 C","hex":"#53565A","rgb":"83, 86, 90","status":"旧版归档","source":"CLEVA LOGO色彩规划-1030.pdf 第 1-2 页","notes":"旧版灰"},
    {"brand":"Cleva","group":"旧版 CLEVA 色彩规划","name":"PANTONE 368 C Green","hex":"#78BE20","rgb":"120, 190, 32","status":"旧版归档","source":"CLEVA LOGO色彩规划-1030.pdf 第 1 页","notes":"旧版绿；部分 PNG 像素约 #74BC1F / #78BC27"},
    {"brand":"Cleva","group":"旧版 CLEVA 色彩规划","name":"PANTONE 158 C Orange","hex":"#E87722","rgb":"232, 119, 34","status":"旧版归档","source":"CLEVA LOGO色彩规划-1030.pdf 第 2 页","notes":"旧版橙"},
    {"brand":"Cleva","group":"旧版 CLEVA 色彩规划","name":"PANTONE Black 6 C","hex":"#101820","rgb":"16, 24, 32","status":"旧版归档","source":"CLEVA LOGO色彩规划-1030.pdf 第 3 页","notes":"旧版近黑色"},
    {"brand":"LawnMaster","group":"旧源文件像素色","name":"2018 Orange","hex":"#E37226","rgb":"227, 114, 38","status":"旧版/待确认","source":"LawnMaster O T.png","notes":"与 2026 #FF6A13 不同"},
    {"brand":"LawnMaster","group":"旧源文件像素色","name":"2018 Green","hex":"#B9CB05","rgb":"185, 203, 5","status":"旧版归档","source":"LawnMaster G T.png","notes":"2026 指南未列绿色 Logo"},
    {"brand":"Vacmaster","group":"旧源文件像素色","name":"2018 Blue","hex":"#005CB9","rgb":"0, 92, 185","status":"旧版/轻微偏差","source":"Vacmaster B-B T.png","notes":"与 2026 #005EB8 接近但不相同"},
    {"brand":"Vacmaster Professional","group":"子品牌色","name":"PANTONE 143 C Yellow","hex":"#F2AF32","rgb":"242, 175, 50","status":"独立子品牌 / 待确认","source":"Vacmaster Pro 201908","notes":"需确认 Professional 品牌授权及适用范围"},
    {"brand":"Vacmaster Professional","group":"子品牌色","name":"Dark","hex":"#231815","rgb":"35, 24, 21","status":"独立子品牌 / 待确认","source":"Vacmaster_Pri-143C.png","notes":""},
    {"brand":"LawnMaster","group":"功能标识旧源文件","name":"NoPull Blue","hex":"#1B74AB","rgb":"27, 116, 171","status":"待确认","source":"NoPull B T.png","notes":"2026 指南未列 NoPull"},
]


def save_table(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def make_contact_sheet(rows: list[dict[str, Any]]) -> None:
    present = [r for r in rows if r.get("asset_present") and r.get("relative_path") and Path(str(r.get("relative_path"))).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    cols = 3
    cell_w, cell_h = 520, 390
    margin = 24
    header_h = 100
    rows_n = (len(present) + cols - 1) // cols
    canvas = Image.new("RGB", (margin * 2 + cols * cell_w, header_h + margin + rows_n * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    font_reg_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    title_font = ImageFont.truetype(font_path, 34)
    label_font = ImageFont.truetype(font_reg_path, 19)
    small_font = ImageFont.truetype(font_reg_path, 15)
    draw.text((margin, 24), "Cleva 品牌 Logo 素材数据库 - 原始素材与检测模板", font=title_font, fill="#111111")
    draw.text((margin, 66), "状态以 2026 Digital Brand Guidelines 为主；旧年份素材保留用于比对，不等于当前可发布。", font=small_font, fill="#555555")

    status_colors = {
        "当前检测模板": "#DFF3E4",
        "当前可用候选": "#E8F1FB",
        "旧版归档": "#F2F2F2",
        "独立子品牌 / 待确认": "#FFF0D9",
        "待品牌确认": "#FFF0D9",
        "仅供预览": "#F5EAFE",
    }
    for idx, row in enumerate(present):
        c = idx % cols
        rr = idx // cols
        x0 = margin + c * cell_w
        y0 = header_h + margin + rr * cell_h
        bg = status_colors.get(str(row.get("approval_status")), "#FFFFFF")
        draw.rounded_rectangle((x0 + 5, y0 + 5, x0 + cell_w - 12, y0 + cell_h - 12), radius=18, fill=bg, outline="#D0D0D0", width=2)

        # Checkerboard preview area so both black and white logos remain visible.
        px1, py1, px2, py2 = x0 + 25, y0 + 25, x0 + cell_w - 32, y0 + 245
        tile = 24
        for yy in range(py1, py2, tile):
            for xx in range(px1, px2, tile):
                color = "#F7F7F7" if ((xx - px1)//tile + (yy - py1)//tile) % 2 == 0 else "#D9D9D9"
                draw.rectangle((xx, yy, min(xx+tile, px2), min(yy+tile, py2)), fill=color)
        path = ROOT / str(row["relative_path"])
        try:
            im = Image.open(path).convert("RGBA")
            alpha = im.getchannel("A")
            bbox = alpha.getbbox()
            if bbox:
                im = im.crop(bbox)
            im.thumbnail((px2 - px1 - 30, py2 - py1 - 30))
            ix = px1 + (px2 - px1 - im.width) // 2
            iy = py1 + (py2 - py1 - im.height) // 2
            canvas.paste(im, (ix, iy), im)
        except Exception:
            draw.text((px1 + 10, py1 + 80), "无法预览", font=label_font, fill="#AA0000")

        draw.text((x0 + 28, y0 + 258), f"{row['brand']} | {row['variant']}", font=label_font, fill="#111111")
        draw.text((x0 + 28, y0 + 292), f"状态：{row['approval_status']}", font=small_font, fill="#333333")
        name = str(row["file_name"])
        if len(name) > 43:
            name = name[:40] + "..."
        draw.text((x0 + 28, y0 + 320), name, font=small_font, fill="#444444")
        colors = str(row.get("documented_colors", ""))
        if len(colors) > 52:
            colors = colors[:49] + "..."
        draw.text((x0 + 28, y0 + 346), colors, font=small_font, fill="#555555")

    path = SHEET_DIR / "brand_asset_contact_sheet.png"
    canvas.save(path, optimize=True)


def main() -> None:
    rows = build_rows()
    save_table(rows, DATA_DIR / "brand_asset_database.csv", DATA_DIR / "brand_asset_database.json")
    save_table(COLOR_ROWS, DATA_DIR / "brand_colour_database.csv", DATA_DIR / "brand_colour_database.json")
    make_contact_sheet(rows)
    summary = {
        "schema_version": "0.2.0",
        "total_records": len(rows),
        "source_assets": sum(r["source_kind"] == "公司提供原始素材" for r in rows),
        "source_supporting_files": sum(r["source_kind"] == "公司提供规范/矢量/辅助文件" for r in rows),
        "detection_templates": sum(bool(r.get("detection_enabled")) for r in rows),
        "missing_official_assets": sum(not bool(r.get("asset_present")) for r in rows),
        "current_or_candidate": sum(r.get("approval_status") in {"当前检测模板", "当前可用候选"} for r in rows),
        "legacy_or_unconfirmed": sum(r.get("approval_status") not in {"当前检测模板", "当前可用候选", "仅供预览"} for r in rows),
        "important_findings": [
            "v0.1 仅有 7 个机器检测模板，不是完整品牌素材数据库。v0.2 已纳入全部 36 个 Logo 图片，并补充 6 个规范、矢量或辅助文件。",
            "CLEVA-201805 中的绿色/灰色/橙色属于历史配色；2026 指南当前 Cleva 网页色为黑、白、金和灰阶。",
            "LawnMaster 2018 橙色文件像素为 #E37226，而 2026 指南规定 #FF6A13；需要最新版官方 Logo 文件。",
            "Vacmaster 2018 蓝色文件像素为 #005CB9，而 2026 指南规定 #005EB8；差异较小但应以最新版源文件为准。",
            "NoPull 与 Vacmaster Professional 文件存在，但未列入 2026 主指南，已标记为待确认而非直接删除。",
            "2026 指南中 Cleva Icon、Vacmaster Icon、EasyClean、HydroHeat、OcuMow 和 MX 24V 的正式源文件尚未收到。",
            "2026 指南个别颜色存在 RGB/HEX 冲突，数据库已标记需品牌确认。",
        ],
    }
    (DATA_DIR / "database_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    bundle_path = DATA_DIR / "cleva_brand_asset_database_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in [
            DATA_DIR / "brand_asset_database.csv",
            DATA_DIR / "brand_asset_database.json",
            DATA_DIR / "brand_colour_database.csv",
            DATA_DIR / "brand_colour_database.json",
            DATA_DIR / "database_summary.json",
            SHEET_DIR / "brand_asset_contact_sheet.png",
        ]:
            zf.write(file_path, file_path.relative_to(ROOT))
        xlsx_path = DATA_DIR / "Cleva品牌素材数据库_v0.2.xlsx"
        if xlsx_path.exists():
            zf.write(xlsx_path, xlsx_path.relative_to(ROOT))
        for file_path in sorted(SOURCE_DIR.glob("*")):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(ROOT))
        for file_path in sorted(TEMPLATE_DIR.glob("*.png")):
            zf.write(file_path, file_path.relative_to(ROOT))
        for file_path in sorted(DOCUMENT_DIR.glob("*")):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(ROOT))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
