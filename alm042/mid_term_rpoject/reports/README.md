# VoiceForge — LaTeX Technical Report

Complete LaTeX source of the technical report for
**VoiceForge – An Interactive Text-to-Speech Application**
(Professional Training, YN3012170034, Yunnan University).

The report is written as **one self-contained `main.tex`**: every chapter and
every diagram is inlined, so there are no `\input` dependencies that can fail
in Overleaf. Only the bibliography and two optional asset folders are
external.

## Folder contents

```
reports/
├── main.tex              # complete report (title page, abstract, TOC,
│                         # all chapters, inlined TikZ diagrams, references)
├── references.bib        # BibTeX database (17 real sources, all cited)
├── README.md             # this file
├── figures/
│   └── yunnan-university-logo.png   # optional; title page falls back to a
│                                    # neutral rule if the file is missing
└── screenshots/          # optional; framed placeholders appear if missing
    ├── studio.png
    ├── batch.png
    ├── library.png
    └── documents.png
```

There is deliberately no `chapters/` folder: all chapter text lives directly
in `main.tex`, which removes the class of “file not found” errors previously
reported by Overleaf.

## Uploading to Overleaf

1. Upload the **contents of this `reports/` folder** so that `main.tex`,
   `references.bib`, `figures/` and `screenshots/` sit at the **project
   root** (do not keep a `reports/` folder level above them).
2. Select **`main.tex`** as the main document.
3. Choose **pdfLaTeX** as the compiler.
4. Click Recompile. Overleaf runs BibTeX automatically.

If you upload only `main.tex` and `references.bib`, the document still
compiles: the logo and screenshots are optional and are replaced by neutral
fallbacks. For the complete illustrated PDF, upload the image folders too.

## Compilation

```
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

or `latexmk -pdf main.tex`.

Required packages are standard and available on Overleaf: `geometry`,
`lmodern`, `xcolor`, `titlesec`, `fancyhdr`, `graphicx`, `booktabs`,
`tabularx`, `longtable`, `enumitem`, `caption`, `listings`, `tikz`,
`natbib`, `hyperref`, `microtype`. TikZ libraries used: `arrows.meta`,
`positioning`, `shapes.geometric`, `fit`, `calc`, `backgrounds`, `matrix`,
`decorations.pathreplacing`. No shell escape and no external binaries are
required.

## Title page and numbering

- The title page is the first page, with `\thispagestyle{empty}` so it shows
  **no page number**.
- Roman numbering (`i`, `ii`, …) starts with the abstract and front matter;
  arabic numbering (`1`, `2`, …) starts with the Introduction.
- Fields shown: Yunnan University, School of Software Engineering,
  Professional Training, Course Code YN3012170034, the project title,
  student name, student ID and submission date.
- The logo is optional: the `\universitylogo` macro checks several relative
  locations and falls back to a neutral typographic rule if the PNG is
  absent. It never raises a missing-file error.

## Placeholder to fill before submission

- `\submissiondate` in `main.tex` currently contains
  `[Insert submission date]`. Replace it with the official date.

## Content accuracy

The report's figures come from executed test runs recorded in
`../PROJECT_SUMMARY.md`:

- 200 Python tests passed; 16 skipped in the standard run (the optional
  real-model tests, gated by `VOICEFORGE_TEST_KOKORO=1`).
- 16 real-model tests passed when that gate is enabled.
- 100 JavaScript tests passed.
- 24 browser checks (six pages × four viewport sizes), no horizontal overflow
  and no uncaught JavaScript exceptions.

The report deliberately contains no MOS, WER, latency or real-time-factor
numbers, because no such measurements were performed.
