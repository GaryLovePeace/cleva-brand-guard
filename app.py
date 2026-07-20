from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytesseract
import streamlit as st

from brand_guard import (
    BRAND_RULES,
    CHANNEL_MIN_WIDTH,
    build_report,
    image_to_png_bytes,
    load_rgb_image,
    report_to_html_bytes,
    report_to_json_bytes,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ASSET_DB_CSV = DATA_DIR / "brand_asset_database.csv"
ASSET_DB_JSON = DATA_DIR / "brand_asset_database.json"
COLOUR_DB_CSV = DATA_DIR / "brand_colour_database.csv"
COLOUR_DB_JSON = DATA_DIR / "brand_colour_database.json"
DB_SUMMARY_JSON = DATA_DIR / "database_summary.json"
DB_XLSX = DATA_DIR / "Cleva品牌素材数据库_v0.2.xlsx"
CONTACT_SHEET = ROOT / "assets" / "contact_sheets" / "brand_asset_contact_sheet.png"

st.set_page_config(page_title="Cleva Brand Guard", page_icon="✅", layout="wide")

STATUS_CN = {"PASS": "通过", "REVIEW": "需复核", "FAIL": "不通过"}
BRAND_LABELS = {
    "自动检查全部": "自动检查全部",
    "Vacmaster": "Vacmaster",
    "LawnMaster": "LawnMaster",
    "Cleva": "Cleva",
}

# Tesseract 语言代码保留在后台，界面只显示中文名称。
LANGUAGE_OPTIONS = {
    "英语": "eng",
    "德语": "deu",
    "法语": "fra",
    "西班牙语": "spa",
    "意大利语": "ita",
    "荷兰语": "nld",
    "葡萄牙语": "por",
    "波兰语": "pol",
    "捷克语": "ces",
    "斯洛伐克语": "slk",
    "匈牙利语": "hun",
    "罗马尼亚语": "ron",
    "瑞典语": "swe",
    "丹麦语": "dan",
    "挪威语": "nor",
    "芬兰语": "fin",
    "土耳其语": "tur",
    "俄语": "rus",
    "乌克兰语": "ukr",
    "希腊语": "ell",
    "阿拉伯语": "ara",
    "希伯来语": "heb",
    "简体中文": "chi_sim",
    "繁体中文": "chi_tra",
    "日语": "jpn",
    "韩语": "kor",
    "印度尼西亚语": "ind",
    "马来语": "msa",
    "越南语": "vie",
    "泰语": "tha",
}


@st.cache_data
def load_databases() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    asset_df = pd.read_csv(ASSET_DB_CSV, encoding="utf-8-sig").fillna("")
    colour_df = pd.read_csv(COLOUR_DB_CSV, encoding="utf-8-sig").fillna("")
    summary = json.loads(DB_SUMMARY_JSON.read_text(encoding="utf-8"))
    return asset_df, colour_df, summary


def get_installed_ocr_languages() -> set[str]:
    try:
        return set(pytesseract.get_languages(config=""))
    except Exception:
        return set()


st.title("Cleva Brand Guard — AI 图片品牌规范检测")
st.caption("公共演示版 v0.3：Vacmaster 旋涡图标与品牌字标分开检测；低置信度 OCR 会先局部复识，不调用大模型 API。")

page_detect, page_assets, page_colours, page_notes = st.tabs(
    ["图片检测", "Logo 素材数据库", "品牌颜色数据库", "数据库完整性说明"]
)

with page_detect:
    with st.sidebar:
        st.header("检测设置")
        brand_mode = st.selectbox("检测品牌", list(BRAND_LABELS.keys()), index=1)

        selected_language_names = st.multiselect(
            "图片文字识别语言",
            list(LANGUAGE_OPTIONS.keys()),
            default=["英语", "德语"],
            help="可以同时选择多种语言。界面显示中文名称，程序后台会自动组合为 Tesseract 语言代码。",
        )
        if selected_language_names:
            ocr_lang = "+".join(LANGUAGE_OPTIONS[name] for name in selected_language_names)
            st.caption("当前 OCR 组合：" + " + ".join(selected_language_names))
        else:
            ocr_lang = "eng"
            st.warning("至少选择一种语言；当前临时使用英语。")

        installed_langs = get_installed_ocr_languages()
        missing_langs = [
            name for name in selected_language_names if LANGUAGE_OPTIONS[name] not in installed_langs
        ]
        if missing_langs:
            st.error("本机尚未安装以下 OCR 语言包：" + "、".join(missing_langs))

        min_size_mode = st.selectbox(
            "Logo 最小像素尺寸检查",
            list(CHANNEL_MIN_WIDTH.keys()),
            index=0,
            help="品牌指南只给出 25 mm 物理尺寸，没有给出网站、社媒或电商的正式像素标准。除非公司确认，否则建议保持关闭。",
        )
        custom_min_width = None
        if min_size_mode == "自定义最小宽度（仅供工程测试）":
            custom_min_width = st.number_input(
                "自定义 Logo 最小宽度（像素）",
                min_value=1,
                max_value=1000,
                value=100,
                step=5,
            )
        elif CHANNEL_MIN_WIDTH[min_size_mode] > 0:
            st.warning(
                f"当前 {CHANNEL_MIN_WIDTH[min_size_mode]}px 只是暂定工程阈值，不是 2026 品牌指南正式要求。"
            )

        font_file = st.file_uploader(
            "可选：上传公司授权字体 TTF/OTF 做字体轮廓初检",
            type=["ttf", "otf"],
            help="系统不会附带或导出字体文件。字体检测仅作初筛，不能作为字体确权。",
        )
        st.divider()
        st.markdown(
            "**当前能力边界**\n\n"
            "- 清晰、正视、尺寸较大的 Logo 效果最好。\n"
            "- 产品机身上的小 Logo、弧面 Logo、强透视或遮挡 Logo 可能进入人工复核。\n"
            "- 旧版 Logo 已进入数据库用于比对，但被收录不等于可用于 2026 新素材。"
        )

    uploaded = st.file_uploader("上传待检测图片", type=["png", "jpg", "jpeg", "webp"], key="image_upload")
    use_sample = st.checkbox("使用项目内示例图片", value=uploaded is None)

    image_bytes = None
    filename = "image"
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        filename = Path(uploaded.name).stem
    elif use_sample:
        sample_path = ROOT / "sample" / "ai_generated_vacmaster_banner.jpg"
        image_bytes = sample_path.read_bytes()
        filename = sample_path.stem

    if image_bytes:
        rgb = load_rgb_image(image_bytes)
        st.image(rgb, caption=f"待检测图片：{filename}", use_container_width=True)

        detect_disabled = bool(missing_langs)
        if st.button("开始检测", type="primary", use_container_width=True, disabled=detect_disabled):
            brands = list(BRAND_RULES.keys()) if brand_mode == "自动检查全部" else [brand_mode]
            font_bytes = font_file.getvalue() if font_file else None
            with st.spinner("正在进行 Logo 模板匹配、旧版颜色比对、安全空间检测和 OCR……"):
                result = build_report(
                    rgb,
                    brands=brands,
                    channel=min_size_mode,
                    ocr_lang=ocr_lang,
                    font_bytes=font_bytes,
                    min_width_override=int(custom_min_width) if custom_min_width else None,
                )

            st.session_state["brand_guard_result"] = result
            st.session_state["brand_guard_original"] = rgb
            st.session_state["brand_guard_filename"] = filename

    if "brand_guard_result" in st.session_state:
        result = st.session_state["brand_guard_result"]
        report = result["report"]
        annotated = result["annotated_rgb"]
        original = st.session_state["brand_guard_original"]
        filename = st.session_state["brand_guard_filename"]

        status_icon = {"PASS": "✅", "REVIEW": "⚠️", "FAIL": "❌"}[report["overall_status"]]
        st.subheader(f"{status_icon} 总体结论：{STATUS_CN[report['overall_status']]}")

        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        c1.metric("Logo 通过", report["summary"]["logo_pass"])
        c2.metric("Logo 复核", report["summary"]["logo_review"])
        c3.metric("Logo 不通过", report["summary"]["logo_fail"])
        c4.metric("图标问题", report["summary"].get("icon_issues", 0))
        c5.metric("字标问题", report["summary"].get("wordmark_issues", 0))
        c6.metric("OCR 问题", report["summary"]["ocr_findings"])
        c7.metric("OCR 提示", report["summary"].get("ocr_notices", 0))

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["标注结果", "Logo / 组件检测", "OCR / 术语", "字体初检", "原始 JSON"])

        with tab1:
            st.image(
                annotated,
                caption="外层粗框为完整 Logo，细框为安全空间；Vacmaster 内部会分别标出 ICON 与 WORDMARK。",
                use_container_width=True,
            )

        with tab2:
            if report["logos"]:
                logo_rows = []
                component_rows = []
                for item in report["logos"]:
                    logo_rows.append(
                        {
                            "ID": item["id"],
                            "品牌": item["brand"],
                            "参考版本": item["reference"],
                            "完整 Logo 状态": STATUS_CN[item["status"]],
                            "整体形状相似度": item["shape_score"],
                            "颜色相似度": item["color_score"],
                            "疑似旧版配色": item.get("legacy_palette_match", "") if item.get("legacy_palette_likely") else "",
                            "尺寸": f"{item['width_px']}×{item['height_px']}",
                            "拉伸偏差": f"{item['aspect_deviation_pct']}%",
                            "安全空间": "通过" if item["safe_space"]["pass"] else "复核",
                            "问题": "；".join(item["issues"]) or "无自动问题",
                        }
                    )
                    for component in item.get("components", []):
                        component_rows.append(
                            {
                                "Logo ID": item["id"],
                                "组件": component["label"],
                                "状态": STATUS_CN[component["status"]],
                                "组件相似度": component["score"],
                                "说明": component["message"],
                            }
                        )
                st.markdown("#### 完整 Logo 结果")
                st.dataframe(pd.DataFrame(logo_rows), use_container_width=True, hide_index=True)
                if component_rows:
                    st.markdown("#### Logo 组件结果")
                    st.caption("Vacmaster 的左侧旋涡是‘图标’，右侧 Vacmaster 字样是‘品牌字标’，不是普通正文使用的字体。")
                    st.dataframe(pd.DataFrame(component_rows), use_container_width=True, hide_index=True)
            else:
                st.warning("未找到达到阈值的 Logo。图片中可能没有所选品牌，也可能是 Logo 太小、弯曲、遮挡或变形严重。")

        with tab3:
            effective_text = " ".join(x.get("effective_text", x["text"]) for x in report["ocr_words"])
            st.text_area("OCR 识别文本（已采用局部复识结果）", effective_text, height=130)
            st.caption("OCR 置信度低只表示识别器不确定，不等于原图文字错误。系统会先把该词放大并单独识别，再决定是否提示。")

            actionable = [x for x in report["ocr_findings"] if x.get("actionable", True)]
            notices = [x for x in report["ocr_findings"] if not x.get("actionable", True)]
            if actionable:
                st.markdown("#### 需要处理的问题")
                st.dataframe(pd.DataFrame(actionable), use_container_width=True, hide_index=True)
            else:
                st.success("未发现品牌拼写、禁用术语或异常字符等需处理的 OCR 问题。")
            if notices:
                st.markdown("#### 仅供参考的识别提示")
                st.dataframe(pd.DataFrame(notices), use_container_width=True, hide_index=True)

            verified_words = [
                {
                    "全图初识": x["text"],
                    "初识置信度": x["confidence"],
                    "局部复识": x.get("local_recheck_text", ""),
                    "局部置信度": x.get("local_recheck_confidence", ""),
                    "采用结果": x.get("effective_text", x["text"]),
                }
                for x in report["ocr_words"]
                if x.get("local_recheck_text")
            ]
            if verified_words:
                with st.expander("查看低置信度文字的局部复识过程"):
                    st.dataframe(pd.DataFrame(verified_words), use_container_width=True, hide_index=True)

        with tab4:
            if report["font_findings"]:
                st.dataframe(pd.DataFrame(report["font_findings"]), use_container_width=True, hide_index=True)
            st.info("字体检测只是位图轮廓初筛。最终是否为 Manrope 等指定字体，应优先从设计源文件或排版流程中确认。")

        with tab5:
            st.json(report)

        annotated_bytes = image_to_png_bytes(annotated)
        json_bytes = report_to_json_bytes(report)
        html_bytes = report_to_html_bytes(report, original, annotated)

        d1, d2, d3 = st.columns(3)
        d1.download_button("下载标注图片 PNG", annotated_bytes, file_name=f"{filename}_annotated.png", mime="image/png", use_container_width=True)
        d2.download_button("下载检测报告 JSON", json_bytes, file_name=f"{filename}_report.json", mime="application/json", use_container_width=True)
        d3.download_button("下载可视化报告 HTML", html_bytes, file_name=f"{filename}_report.html", mime="text/html", use_container_width=True)
    elif not image_bytes:
        st.info("上传图片或勾选示例图片，然后点击“开始检测”。")

with page_assets:
    asset_df, colour_df, summary = load_databases()
    st.subheader("Logo 素材数据库")
    st.caption("数据库包含公司压缩包中的全部原始图片、当前检测模板，以及 2026 指南中尚缺少的正式源文件。")

    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("数据库总记录", summary["total_records"])
    a2.metric("原始 Logo 图片", summary["source_assets"])
    a3.metric("规范/矢量/辅助文件", summary.get("source_supporting_files", 0))
    a4.metric("当前机器检测模板", summary["detection_templates"])
    a5.metric("尚缺官方源文件", summary["missing_official_assets"])

    st.image(CONTACT_SHEET, caption="全部原始素材与当前检测模板对照表", use_container_width=True)

    f1, f2, f3 = st.columns(3)
    brand_filter = f1.multiselect("筛选品牌", sorted(asset_df["brand"].unique().tolist()))
    status_filter = f2.multiselect("筛选状态", sorted(asset_df["approval_status"].unique().tolist()))
    type_filter = f3.multiselect("筛选素材类型", sorted(asset_df["asset_type"].unique().tolist()))

    filtered = asset_df.copy()
    if brand_filter:
        filtered = filtered[filtered["brand"].isin(brand_filter)]
    if status_filter:
        filtered = filtered[filtered["approval_status"].isin(status_filter)]
    if type_filter:
        filtered = filtered[filtered["asset_type"].isin(type_filter)]

    display_cols = [
        "asset_id", "brand", "asset_type", "variant", "approval_status",
        "recommended_for_2026", "documented_colors", "extracted_main_colors",
        "source_period", "file_name", "notes",
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    if not filtered.empty:
        selected_asset_id = st.selectbox("查看单个素材详情", filtered["asset_id"].tolist())
        selected_row = filtered[filtered["asset_id"] == selected_asset_id].iloc[0]
        detail_left, detail_right = st.columns([1, 2])
        rel_path = str(selected_row.get("relative_path", ""))
        asset_path = ROOT / rel_path if rel_path else None
        if asset_path and asset_path.exists() and asset_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            detail_left.image(asset_path, caption=str(selected_row.get("file_name", "")), use_container_width=True)
        elif asset_path and asset_path.exists():
            detail_left.info("该记录是规范、矢量或辅助文件，不在网页内直接预览。")
            detail_left.download_button(
                "下载该文件",
                asset_path.read_bytes(),
                file_name=asset_path.name,
                use_container_width=True,
            )
        elif str(selected_row.get("asset_type", "")) in {"规范/矢量/辅助文件", "supporting_file"}:
            detail_left.info("公共部署版仅保留该文件的数据库记录，内部源文件未上传到公共仓库。")
        else:
            detail_left.warning("该记录对应的正式源文件尚未提供，或未包含在公共部署包中。")
        detail_right.json(selected_row.to_dict())

    b1, b2, b3 = st.columns(3)
    b1.download_button(
        "下载 Excel 数据库",
        DB_XLSX.read_bytes(),
        file_name="Cleva品牌素材数据库_v0.2.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    b2.download_button(
        "下载 Logo 数据库 CSV",
        ASSET_DB_CSV.read_bytes(),
        file_name="brand_asset_database.csv",
        mime="text/csv",
        use_container_width=True,
    )
    b3.download_button(
        "下载 Logo 数据库 JSON",
        ASSET_DB_JSON.read_bytes(),
        file_name="brand_asset_database.json",
        mime="application/json",
        use_container_width=True,
    )

with page_colours:
    asset_df, colour_df, summary = load_databases()
    st.subheader("品牌颜色数据库")
    st.caption("同时保存 2026 当前规范色、旧版历史色，以及指南中存在 RGB / HEX 冲突的待确认颜色。")

    cbrand = st.multiselect("筛选品牌", sorted(colour_df["brand"].unique().tolist()), key="colour_brand_filter")
    cstatus = st.multiselect("筛选状态", sorted(colour_df["status"].unique().tolist()), key="colour_status_filter")
    cdf = colour_df.copy()
    if cbrand:
        cdf = cdf[cdf["brand"].isin(cbrand)]
    if cstatus:
        cdf = cdf[cdf["status"].isin(cstatus)]

    for _, row in cdf.iterrows():
        hex_value = str(row["hex"])
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:12px;margin:6px 0;'>"
            f"<div style='width:52px;height:28px;border:1px solid #999;background:{hex_value};'></div>"
            f"<b>{row['brand']} · {row['name']}</b>"
            f"<span>{hex_value}</span><span>RGB {row['rgb']}</span>"
            f"<span style='color:#666'>{row['status']}</span></div>",
            unsafe_allow_html=True,
        )
    st.dataframe(cdf, use_container_width=True, hide_index=True)

    cc1, cc2 = st.columns(2)
    cc1.download_button(
        "下载颜色数据库 CSV",
        COLOUR_DB_CSV.read_bytes(),
        file_name="brand_colour_database.csv",
        mime="text/csv",
        use_container_width=True,
    )
    cc2.download_button(
        "下载颜色数据库 JSON",
        COLOUR_DB_JSON.read_bytes(),
        file_name="brand_colour_database.json",
        mime="application/json",
        use_container_width=True,
    )

with page_notes:
    asset_df, colour_df, summary = load_databases()
    st.subheader("数据库完整性检查结果")
    for item in summary["important_findings"]:
        st.warning(item)

    st.markdown(
        """
### 当前判断原则

- **2026 指南优先级最高。** 老压缩包中的颜色和 Logo 会保留用于历史图片比对，但不会自动视为当前可发布版本。
- **压缩包年份不等于有效期。** 2018 文件可能与 2026 形状一致，但颜色可能已更新，因此数据库会分别记录“形状可用”和“颜色需更新”。
- **缺少正式源文件时不从 PDF 截图伪造模板。** 指南截图只能用于人工参考，正式检测模板仍应使用品牌部门提供的透明 PNG 或 SVG/EPS/AI。
- **指南本身存在少量 RGB / HEX 冲突。** 数据库已保留原始信息并标注“需品牌确认”，不会擅自把冲突值当作最终标准。
        """
    )
