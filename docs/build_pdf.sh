#!/usr/bin/env sh
# Rebuild docs/explanation.pdf from docs/explanation.md (needs pandoc and `pip install weasyprint`).
set -e
cd "$(dirname "$0")"
pandoc explanation.md -s --toc --toc-depth=1 --css style.css --embed-resources --metadata lang=en -o explanation.html
weasyprint explanation.html explanation.pdf
rm explanation.html
echo "wrote docs/explanation.pdf"
