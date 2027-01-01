#!/usr/bin/env bash
# 用 ModelScope CLI (ms) 创建并配置 Tiya 创空间，然后推送 Docker 应用并部署。
# 需要在环境里提供：MODELSCOPE_API_TOKEN（兼容 MODELSCOPE_API_KEY）、TIYA_API_TOKEN。
set -euo pipefail

TOKEN="${MODELSCOPE_API_TOKEN:-${MODELSCOPE_API_KEY:-}}"
: "${TOKEN:?请提供魔搭访问令牌 MODELSCOPE_API_TOKEN（需 read+write 权限）}"
: "${TIYA_API_TOKEN:?请提供端侧调用令牌 TIYA_API_TOKEN}"
export MODELSCOPE_API_TOKEN="$TOKEN"

HERE="$(cd "$(dirname "$0")" && pwd)"
OWNER="${STUDIO_OWNER:-}"
REPO="${STUDIO_REPO:-tiya-studio}"
VISIBILITY="${STUDIO_VISIBILITY:-public}"
HARDWARE="${STUDIO_HARDWARE:-platform/2v-cpu-16g-mem}"
ENDPOINT="${MODELSCOPE_ENDPOINT:-https://www.modelscope.cn}"

echo "==> 1/9 身份确认"
ms whoami

if [ -z "$OWNER" ]; then
  OWNER="$(ms whoami 2>/dev/null | python3 -c '
import re,sys
s=sys.stdin.read()
m=re.search(r"(?:username|user_name|name|login)\s*[:=]\s*[\"\x27]?([\w.-]+)", s, re.I)
print(m.group(1) if m else "")
')"
fi
: "${OWNER:?无法从 whoami 解析 owner，请显式设置 STUDIO_OWNER}"
STUDIO_ID="$OWNER/$REPO"
echo "    创空间: $STUDIO_ID"

echo "==> 2/9 查询可用硬件档位（仅打印，便于核对）"
ms studio hardware --sdk-type docker 2>/dev/null | head -20 || true

echo "==> 3/9 创建创空间（Docker SDK）"
ms create "$STUDIO_ID" --repo-type studio --sdk-type docker \
  --visibility "$VISIBILITY" --hardware "$HARDWARE" --exist-ok \
  --chinese-name "MoonShadowAI Tiya 推理服务" \
  --description "Qwen2.5-0.5B-Instruct q4_k_m GGUF / llama.cpp，提供 OpenAI 兼容 API；MoonShadowAI V3 Tiya 端云混合推理。"

echo "==> 4/9 配置 Secret 环境变量"
ms secret add "$STUDIO_ID" TIYA_API_TOKEN "$TIYA_API_TOKEN" \
  --description "端侧调用 /v1/chat/completions 的 Bearer 令牌" || \
ms secret update "$STUDIO_ID" TIYA_API_TOKEN "$TIYA_API_TOKEN"
ms secret list "$STUDIO_ID"

echo "==> 5/9 推送应用文件（创空间走 git，ms upload 不支持 studio）"
WORK="$(mktemp -d)"
cp -a "$HERE/studio/." "$WORK/"
cd "$WORK"
git init -q -b master
git config user.name "MoonShadowAI"
git config user.email "tiya@local"
git remote add origin "https://oauth2:${TOKEN}@www.modelscope.cn/studios/${OWNER}/${REPO}.git"
git add -A
git -c commit.gpgsign=false commit -q -m "feat: Tiya studio API server (Qwen2.5-0.5B GGUF)" || true
git fetch -q origin master || true
if git rev-parse --verify origin/master >/dev/null 2>&1; then
  git merge -q --no-edit --allow-unrelated-histories origin/master || {
    git checkout --ours . && git add -A && git commit -q -m "keep local studio files"; }
fi
git push -q -u origin master
echo "    已推送 $(git ls-files | wc -l) 个文件"

echo "==> 6/9 触发部署"
ms deploy "$STUDIO_ID" --repo-type studio

echo "==> 7/9 设置确认"
ms info "$STUDIO_ID" --repo-type studio

echo "==> 8/9 构建日志（尾部）"
ms logs "$STUDIO_ID" --log-type build 2>/dev/null | tail -30 || true

echo "==> 9/9 完成"
echo "  创空间页面: https://www.modelscope.cn/studios/${OWNER}/${REPO}"
echo "  端侧配置:"
echo "    export TIYA_MODEL_BASE_URL=\"https://${OWNER}-${REPO}.ms.show/v1\""
echo "    export TIYA_MODEL_TOKEN=\"\$TIYA_API_TOKEN\""
echo "  检查: curl -H 'Authorization: Bearer \$TIYA_API_TOKEN' https://${OWNER}-${REPO}.ms.show/health"
