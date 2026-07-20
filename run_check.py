from __future__ import annotations

import argparse
from pathlib import Path

from brand_guard import (
    BRAND_RULES,
    CHANNEL_MIN_WIDTH,
    build_report,
    image_to_png_bytes,
    load_rgb_image,
    report_to_html_bytes,
    report_to_json_bytes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cleva Brand Guard 命令行检测")
    parser.add_argument("--input", required=True, help="输入 PNG/JPG/WebP 图片")
    parser.add_argument("--brand", default="Vacmaster", choices=["ALL", *BRAND_RULES.keys()])
    parser.add_argument(
        "--channel",
        default="不检查 Logo 最小像素尺寸（推荐）",
        choices=list(CHANNEL_MIN_WIDTH.keys()),
        help="渠道像素阈值仅为工程参考，并非正式品牌规范。",
    )
    parser.add_argument("--min-width", type=int, help="可选：覆盖渠道设置，自定义 Logo 最小宽度（像素）")
    parser.add_argument("--ocr-lang", default="eng+deu", help="Tesseract 语言代码组合，例如 eng+deu 或 chi_sim+eng")
    parser.add_argument("--font", help="可选：公司授权 TTF/OTF，用于字体轮廓初检")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    brands = list(BRAND_RULES.keys()) if args.brand == "ALL" else [args.brand]
    font_bytes = Path(args.font).read_bytes() if args.font else None

    rgb = load_rgb_image(input_path)
    result = build_report(
        rgb,
        brands,
        args.channel,
        args.ocr_lang,
        font_bytes,
        min_width_override=args.min_width,
    )
    stem = input_path.stem
    (output_dir / f"{stem}_annotated.png").write_bytes(image_to_png_bytes(result["annotated_rgb"]))
    (output_dir / f"{stem}_report.json").write_bytes(report_to_json_bytes(result["report"]))
    (output_dir / f"{stem}_report.html").write_bytes(
        report_to_html_bytes(result["report"], rgb, result["annotated_rgb"])
    )
    print(f"总体结论：{result['report']['overall_status']}")
    print(f"标注图片：{output_dir / f'{stem}_annotated.png'}")
    print(f"JSON 报告：{output_dir / f'{stem}_report.json'}")
    print(f"HTML 报告：{output_dir / f'{stem}_report.html'}")


if __name__ == "__main__":
    main()
