# Cleva Brand Guard v0.3

面向 Cleva / Vacmaster / LawnMaster 营销图片的本地品牌规范检测工具。当前版本不调用大模型 API，重点完成：

- Logo 识别与官方模板相似度检测
- Vacmaster 旋涡图标与品牌字标分开评分，明确指出问题发生在哪个组件
- Logo 纵横比例、疑似拉伸/压缩检测
- 当前品牌色与旧版配色比对
- Logo 距离画面边缘及周围视觉干扰的安全空间初检
- OCR 品牌拼写、异常字符和禁用术语检测；低置信度文字先局部放大复识，避免把正常文字误报为错误
- 常用语言中文选择，支持多语言组合识别
- 可选上传公司授权 TTF/OTF，进行普通文字字体轮廓初检
- 输出带框标注图、JSON 报告和中文 HTML 报告
- 内置 Logo 素材数据库与品牌颜色数据库

## 数据库范围

v0.3 延续 v0.2 数据库，已纳入 `所有logo.rar` 中的全部 36 个图片文件，并补充检查了早期压缩包中的 6 个规范、矢量或辅助文件，包括 2026 品牌指南、旧版 Cleva 色彩 PDF、Cleva AI 矢量文件、2 个 Vacmaster Professional EPS 和邮件签名 DOCX。项目保留 7 个归一化机器检测模板，并记录 9 个指南中出现但尚未收到正式源文件的 Logo / 图标版本。

数据库文件：

- `data/Cleva品牌素材数据库_v0.2.xlsx`
- `data/brand_asset_database.csv`
- `data/brand_asset_database.json`
- `data/brand_colour_database.csv`
- `data/brand_colour_database.json`
- `data/cleva_brand_asset_database_bundle.zip`
- `assets/contact_sheets/brand_asset_contact_sheet.png`

重要说明：旧版素材被收录是为了比对历史图片，不代表可以用于 2026 新发布内容。

## 规则来源与发现

规则优先依据 2026 Digital Brand Guidelines：

- Vacmaster 当前蓝色：`#005EB8`
- LawnMaster 当前橙色：`#FF6A13`
- Cleva 当前网页色：黑、白、金和灰阶
- 数字字体：Manrope
- Logo 需要安全空间，印刷最小尺寸为 25 mm

素材库检查发现：

- Vacmaster 2018 PNG 蓝色主要像素为 `#005CB9`，与 2026 `#005EB8` 略有差异。
- LawnMaster 2018 PNG 橙色为 `#E37226`，与 2026 `#FF6A13` 差异明显。
- CLEVA-201805 的绿色、灰色与旧版橙色属于历史体系，不作为 2026 当前模板。
- NoPull 与 Vacmaster Professional 文件存在，但未列入 2026 主指南，已标记为待确认。
- Cleva Icon、Vacmaster Icon、EasyClean、HydroHeat、OcuMow、MX 24V 的正式源文件仍需补充。
- 指南个别颜色存在 RGB / HEX 冲突，数据库中已标注“需品牌确认”。

## Mac 本地运行

```bash
cd cleva_brand_guard_public_v0.3
bash start_mac.sh
```

浏览器打开：`http://localhost:8501`

Tesseract 安装：

```bash
brew install tesseract tesseract-lang
```

## Docker 运行

```bash
docker compose up --build
```

浏览器打开：`http://localhost:8501`

Docker 镜像安装 Tesseract 全语言包，体积会比仅安装英语和德语更大。

## 命令行批量检测

```bash
python run_check.py \
  --input sample/ai_generated_vacmaster_banner.jpg \
  --brand Vacmaster \
  --ocr-lang eng+deu \
  --output-dir outputs
```

自定义 Logo 最小宽度：

```bash
python run_check.py \
  --input sample/ai_generated_vacmaster_banner.jpg \
  --brand Vacmaster \
  --ocr-lang eng+deu \
  --min-width 100 \
  --output-dir outputs
```

## 当前边界

1. 清晰、正视、尺寸较大的 Logo 最可靠；Vacmaster 组合 Logo 会额外拆分为旋涡图标和品牌字标。
2. 产品机身的小 Logo、曲面 Logo、强透视、模糊、遮挡、反光 Logo 仍可能漏检。
3. 品牌规范中的 25 mm 属于物理尺寸，没有最终输出尺寸与 DPI 时不能严谨换算为像素。界面中的渠道阈值只是工程参考，默认关闭。
4. Logo 中的 Vacmaster 字样属于品牌字标，不按普通字体判断；普通正文的字体识别仍无法仅凭低分辨率位图做到完全确定。
5. 当前版本不判断产品型号、附件是否真实，也不判断使用场景是否夸大能力。

## GitHub 公共仓库与 Streamlit 上线

公共部署包已经包含：

- `requirements.txt`：Python 依赖
- `packages.txt`：Tesseract 及页面中常用 OCR 语言包
- `.streamlit/config.toml`：Streamlit 云端配置
- `publish_to_github.sh`：一键创建/更新公共 GitHub 仓库
- `PUBLIC_DEPLOYMENT_NOTICE.md`：公开发布检查说明

公共版本已排除内部辅助源文档目录和“完整原始素材包”下载文件，避免把邮件签名、AI/EPS/PDF 等支持文件直接暴露在公共仓库。Logo 图片库、检测模板、数据库元数据和运行代码仍会公开。

### 一键推送到 GitHub

默认发布到：`GaryLovePeace/cleva-brand-guard`

```bash
cd ~/Downloads/cleva_brand_guard_public_v0.3
bash publish_to_github.sh
```

需要更换仓库名时：

```bash
GITHUB_REPO=新的仓库名 bash publish_to_github.sh
```

### Streamlit Community Cloud

登录 Streamlit Community Cloud 后创建应用，填写：

- Repository：`GaryLovePeace/cleva-brand-guard`
- Branch：`main`
- Main file path：`app.py`
- Python：建议选择 3.12

当前版本不需要 API Key，也不需要填写 Secrets。
