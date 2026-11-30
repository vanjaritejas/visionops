#!/usr/bin/env bash
# Build a Hugging Face Space folder for the Gradio app and upload it.
#
#   pip install -U huggingface_hub
#   hf auth login                      # paste a write token from huggingface.co/settings/tokens
#   bash scripts/deploy_hf_space.sh <your-hf-username>/visionops
#
# The Space runs on the free CPU tier. It needs only the app, the package, the small
# trained models and the evaluation report; data, weights and training runs stay local.
set -euo pipefail
SPACE="${1:?usage: deploy_hf_space.sh <user>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build/hf_space"

rm -rf "$OUT" && mkdir -p "$OUT/reports/active_learning"
cp -R "$ROOT/visionops" "$ROOT/app" "$ROOT/models" "$OUT/"
cp "$ROOT/app.py" "$ROOT/requirements.txt" "$ROOT/LICENSE" "$OUT/"
cp "$ROOT"/reports/*.png "$ROOT"/reports/results.md "$ROOT"/reports/metrics.json "$OUT/reports/" 2>/dev/null || true
cp "$ROOT"/reports/active_learning/results.md "$OUT/reports/active_learning/" 2>/dev/null || true
find "$OUT" -name "__pycache__" -prune -exec rm -rf {} +

cat > "$OUT/README.md" <<'EOF'
---
title: VisionOps
emoji: 📷
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: agpl-3.0
short_description: An object detector that knows when it is failing
---

# VisionOps

Add fog, glare, rain, dirt, darkness or blur to an image and watch a YOLO11n detector lose
objects while a failure monitor (camera health + detector confidence + scene drift) predicts it.
EOF

hf repo create "$SPACE" --repo-type space --space_sdk gradio --exist-ok
hf upload "$SPACE" "$OUT" . --repo-type space
echo "Deployed: https://huggingface.co/spaces/$SPACE"
