#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.
#
# Build paper.pdf and si_appendix.pdf (needs pandoc with citeproc and pdflatex).
set -e
cd "$(dirname "$0")"
for f in paper si_appendix; do
  pandoc "$f.md" -o "$f.pdf" --pdf-engine=pdflatex --citeproc \
    --bibliography=references.bib --resource-path=. -V colorlinks=false
done
