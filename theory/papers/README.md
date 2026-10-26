# Published papers (standard theory)

Only **other people’s articles** live here: PDFs you download, plus an
optional short Markdown index note. Your own derivations go in
`theory/my_writing/`, not here.

## How to add a paper (Windows)

1. Download the PDF as usual (browser, email, etc.).
2. In Cursor’s file tree, right-click `theory/papers` → **Reveal in File Explorer**.
   Or open `c:\dev\summer_project\theory\papers` in Explorer yourself.
3. Copy the PDF into that folder (Ctrl+C / Ctrl+V, or drag from Downloads).
4. Rename it to something stable, for example:
   `Rudner2013_floquet-chern.pdf`
5. (Optional but useful) Add a short `.md` file with the **same stem**:
   `Rudner2013_floquet-chern.md` — what we take from the paper, equation
   numbers, what we ignore. Template below.
6. Add one row to the index table at the bottom of this file.
7. In chat, attach it with `@theory/papers/Rudner2013_floquet-chern.pdf`
   (and the `.md` note if you wrote one).

That is the whole mechanism: **the file must sit in this folder**. Cursor
does not fetch papers from the internet unless you paste a link and ask.

## Optional note next to a PDF

```markdown
# Author, Year — short title

- PDF: AuthorYear_short-title.pdf
- Why it matters for this project:
- Equations we use (paper number → symbol in my_writing/MODEL.md):
- What we do *not* take from this paper:
```

## Index

| PDF | Optional note | Use in this project |
|-----|---------------|---------------------|
| `Observing light-induced Floquet band gaps in the.pdf` | | Light-induced Floquet gaps (experiment/observation) |
| `Hierarchy_winding_gaps.pdf` | | Perez-Piskunow et al., PRA 91, 043625 (2015); Fig. 4 winding vs \((z,\Omega)\) |
| `distrebution_flquet_gaps.pdf` | | Floquet gap distribution |
| `calculating_chern_num.pdf` | | How Chern numbers are computed |
---
