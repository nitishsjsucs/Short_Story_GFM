# Slide Deck — build & export instructions

The deck (`slides.md`) is written in **Marp** (Markdown Presentation Ecosystem). One source — exports cleanly to PDF, PPTX, and HTML.

## 1. One-time install

You only need one of the two options.

### Option A — VS Code / Cursor / Windsurf extension (easiest)
1. Install the extension **"Marp for VS Code"** (publisher: `marp-team`).
2. Open `slides.md`.
3. Click the *Open preview* icon — you'll see the live deck.
4. Use the extension's command palette: `Marp: Export slide deck...` → choose **PDF**, **PPTX**, or **HTML**.

### Option B — Marp CLI (for scripting / CI)
```bash
npm install -g @marp-team/marp-cli
```

## 2. Export the deck

From `Short_Story_GFM/slides/`:

```bash
# PDF
marp slides.md --pdf --allow-local-files -o slides.pdf

# PPTX (editable in PowerPoint / Google Slides / Keynote)
marp slides.md --pptx --allow-local-files -o slides.pptx

# HTML (single self-contained file, good for slideshare upload preview)
marp slides.md --html --allow-local-files -o slides.html
```

`--allow-local-files` is required because the deck references images in `../figures/`.

## 3. Upload targets

- **SlideShare** — upload `slides.pdf` *or* `slides.pptx`. Both work; PPTX preserves animations if you add any.
- **Speakerdeck** (alternative to SlideShare) — upload `slides.pdf`.
- **GitHub** — commit `slides.md`, `slides.pdf`, `slides.pptx` so the repo is fully self-contained.

## 4. Notes

- The header / footer / pagination are configured via the YAML front-matter at the top of `slides.md` — edit there, not per-slide.
- Each `---` line is a slide break.
- `![bg right:35% w:90%](path)` syntax embeds a background image on the right 35 % of the slide — adjust as needed.
