#!/usr/bin/env bash
set -euo pipefail

OWNER="${GITHUB_OWNER:-GaryLovePeace}"
REPO="${GITHUB_REPO:-cleva-brand-guard}"
FULL_REPO="${OWNER}/${REPO}"

cd "$(dirname "$0")"

echo "准备发布到公共仓库：${FULL_REPO}"

if ! command -v gh >/dev/null 2>&1; then
  echo "未找到 GitHub CLI。请先运行：brew install gh"
  exit 1
fi

gh auth status

# Block common secret files from accidental public upload.
for secret_file in .env .env.local secrets.toml service-account.json credentials.json; do
  if [[ -e "$secret_file" ]]; then
    echo "检测到可能含敏感信息的文件：$secret_file"
    echo "请先移除或确认不含密钥，再重新运行。"
    exit 1
  fi
done

if [[ ! -d .git ]]; then
  git init
  git branch -M main
fi

git add .
if ! git diff --cached --quiet; then
  git commit -m "Public release: Cleva Brand Guard v0.3"
fi

if gh repo view "$FULL_REPO" >/dev/null 2>&1; then
  echo "GitHub 仓库已存在，将推送当前内容。"
  if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "https://github.com/${FULL_REPO}.git"
  else
    git remote add origin "https://github.com/${FULL_REPO}.git"
  fi
  gh repo edit "$FULL_REPO" --visibility public --accept-visibility-change-consequences
  git push -u origin main
else
  gh repo create "$FULL_REPO" \
    --public \
    --description "AI-generated marketing image brand compliance checker for Cleva, Vacmaster and LawnMaster" \
    --source=. \
    --remote=origin \
    --push
fi

echo
echo "GitHub 公共仓库：https://github.com/${FULL_REPO}"
echo "下一步：登录 https://share.streamlit.io，选择该仓库、main 分支和 app.py。"
