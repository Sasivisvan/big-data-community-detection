#!/usr/bin/env bash
# Render the first page of selected paper parts to PNG with Quick Look (macOS).
#   paper/preview.sh survey  ->  /tmp/bd34-preview/survey.docx.png
set -euo pipefail
OUT=${PREVIEW_DIR:-/tmp/bd34-preview}; mkdir -p "$OUT"
for part in "$@"; do
  PREVIEW=$part PREVIEW_OUT="$OUT/$part.docx" node "$(dirname "$0")/build_paper.js" >/dev/null
  qlmanage -t -s 1400 -o "$OUT" "$OUT/$part.docx" >/dev/null 2>&1
  echo "$OUT/$part.docx.png"
done
