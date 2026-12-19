# Research report: ResNet-18 + SAR for Khmer handwriting

This folder is a self-contained, Overleaf-ready LaTeX report based on the repository's actual ResNet-18 + SAR experiment. It describes **Khmer handwritten line recognition**, not general natural-scene STR. Measured values are taken from the saved training history and comprehensive evaluation outputs; unavailable results are not imputed. The report explicitly presents the weak test outcome and the validation-metric discrepancy.

## Compile on Overleaf

1. Upload this entire `Research_Document` folder (or upload its contents as a new Overleaf project).
2. Select `main.tex` as the main document.
3. Use **pdfLaTeX**. The bibliography uses BibTeX (`plainnat`/`natbib`).
4. Compile with the usual `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` sequence. Overleaf normally runs the required passes automatically.

All figure paths are relative to `main.tex`. The architecture illustration is TikZ source, and the remaining PNG plots are copied from the repository's existing evaluation output. No external image files are required.

## Contents

- `main.tex`: document layout, page setup, fonts, headers, cross-references, bibliography, and imports.
- `chapters/`: introduction, literature, methodology, setup, results, discussion, and conclusion.
- `sections/`: abstract, acknowledgements placeholder, and abbreviations.
- `tables/`: model configuration, recorded training history, and test evaluation.
- `figures/`: architecture source plus copied training, evaluation, and prediction plots.
- `appendix/`: reproducibility details and supplementary evaluation caveats.
- `references.bib`: verified bibliographic records for the cited ResNet, CRNN, SAR, and STR-comparison papers.

## Evidence and caveats

The test evaluation reports CER 2.3388, WER 11.4605, aligned character accuracy 10.86%, and zero exact matches across 217 lines. Error rates exceed 1 because insertion edits are included. The training-history best validation CER (0.9367 at epoch 2) differs from the later comprehensive evaluation's validation CER (1.4872); both source-specific values are retained and the discrepancy is not explained by the available artifacts. The Original SAR checkpoint is not a valid comparison because its encoder implementation is unavailable.

The report does not include the raw private dataset, source code, or model checkpoints. Only derived evaluation visualizations are copied into the report folder. Author, affiliation, and acknowledgements are left for the researcher to complete.
