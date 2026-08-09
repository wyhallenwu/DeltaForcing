# Delta Forcing — Research Demo Website

A production-ready static demo website for the **Delta Forcing** paper.
Compares 4 methods across 9 trials (6 prompts × 60 s each) on GitHub Pages — no backend required.

Built with **Vite** (vanilla HTML/CSS/JS, no framework). The `public/` directory is served at the site root, so `public/videos/...` is accessible at `/videos/...` both in dev and production.

---

## Quick Start

```bash
npm install
npm run dev       # → http://localhost:5173
```

No configuration needed for local development. The site auto-reloads on source changes.

---

## Project Structure

```
delta-forcing-demo/
│
├── index.html              ← HTML shell (rarely edited)
├── config.json             ← ALL content lives here ← edit this
├── vite.config.js          ← Vite config (base URL for GitHub Pages)
├── package.json
│
├── css/
│   └── main.css            ← Full stylesheet (light + dark mode, responsive)
│
├── src/
│   ├── main.js             ← Entry point: imports config.json, adapts schema
│   ├── app.js              ← Router, nav, dark mode
│   ├── utils.js            ← Shared helpers
│   ├── pages/
│   │   ├── home.js         ← Hero + contributions + trial gallery
│   │   └── trial.js        ← Trial viewer with prompt banner
│   └── components/
│       └── syncPlayer.js   ← Synchronized 4-up video player
│
└── public/
    └── videos/             ← Drop your mp4 files here
        ├── longlive/       longlive-1.mp4, longlive-3.mp4, …
        ├── memflow/        memflow-1.mp4, …
        ├── rf/             rf-1.mp4, …
        └── ours/           ours-1.mp4, …
```

---

## Configuration

**Everything** is configured in `config.json`. The schema has four top-level keys:

### `site`

```jsonc
"site": {
  "title":    "Delta Forcing",
  "description": "…",
  "baseUrl":  "/delta-forcing-demo"   // informational only; Vite uses VITE_BASE env var
}
```

### `paper`

```jsonc
"paper": {
  "title":    "Delta Forcing: …",
  "subtitle": "ECCV 2026",
  "venue":    "European Conference on Computer Vision 2026",
  "authors":  [{ "name": "…", "affiliation": "…", "url": null }],
  "abstract": "…",
  "contributions": [{ "icon": "⚡", "title": "…", "description": "…" }],
  "teaserImage":   null,   // "teaser.png" → place in public/teaser.png
  "teaserCaption": null,
  "links": {
    "arxiv":       null,   // fill in your URLs
    "github":      null,
    "checkpoints": null,
    "paper":       null,
    "poster":      null,
    "video":       null
  }
}
```

### `methods`

Defines the 4 comparison columns. **Order here = left-to-right display order.**

```jsonc
"methods": [
  { "id": "longlive",      "name": "LongLive",       "badge": "Baseline", "color": "#dc2626" },
  { "id": "memflow",       "name": "MemFlow",         "badge": "Baseline", "color": "#d97706" },
  { "id": "rf",            "name": "Reward Forcing",  "badge": "Baseline", "color": "#059669" },
  { "id": "ours",          "name": "Delta Forcing",   "badge": "Ours",     "color": "#2563eb" }
]
```

### `trials`

```jsonc
"trials": [
  {
    "trial_id": "trial_01",          // used as display ID (extracts "1")
    "prompts": [                     // exactly 6 prompts, one per 10-second segment
      "Prompt at 0–10s",
      "Prompt at 10–20s",
      "Prompt at 20–30s",
      "Prompt at 30–40s",
      "Prompt at 40–50s",
      "Prompt at 50–60s"
    ],
    "videos": [
      { "model_id": "longlive", "video_path": "/videos/longlive/longlive-1.mp4" },
      { "model_id": "memflow",  "video_path": "/videos/memflow/memflow-1.mp4"  },
      { "model_id": "rf",       "video_path": "/videos/rf/rf-1.mp4"            },
      { "model_id": "ours",     "video_path": "/videos/ours/ours-1.mp4"        }
    ]
  }
]
```

`video_path` uses paths relative to the `public/` root (which Vite serves at `/`).

---

## Adding / Replacing Videos

1. Drop your `.mp4` files into the correct `public/videos/{method}/` folder.
2. File names must match the `video_path` values in `config.json`.
3. (Optional) Generate poster thumbnails with ffmpeg:
   ```bash
   ffmpeg -i public/videos/ours/ours-1.mp4 -ss 5 -vframes 1 public/videos/ours/ours-1.jpg
   ```
   Then set `"poster": "/videos/ours/ours-1.jpg"` in `config.json`.

**Recommended encoding:**
- H.264 MP4, ~720p–1080p, 30 fps
- Keep files under ~80 MB for comfortable web streaming

---

## Deploying to GitHub Pages

### Option A — GitHub Actions (recommended, fully automatic)

1. Push the repo to GitHub.
2. Open `.github/workflows/deploy.yml` and update the `VITE_BASE` line to your repo name:
   ```yaml
   VITE_BASE: /your-repo-name/
   ```
3. Go to **Settings → Pages → Source** and select the **`gh-pages` branch**.
4. Push to `main` — the workflow builds and deploys automatically.

Live URL: `https://yourname.github.io/your-repo-name/`

### Option B — Manual deploy

```bash
VITE_BASE=/your-repo-name/ npm run build
# Then push the dist/ folder to the gh-pages branch manually,
# or use gh-pages npm package:
npx gh-pages -d dist
```

### Custom domain

Add a `CNAME` file inside `public/` containing your domain:
```
your-domain.com
```
Then set `VITE_BASE=/` (or empty) in the workflow.

---

## Local Development Commands

| Command | Description |
|---------|-------------|
| `npm run dev` | Start dev server at http://localhost:5173 |
| `npm run build` | Build production bundle into `dist/` |
| `npm run preview` | Preview the production build locally |
| `VITE_BASE=/repo/ npm run build` | Build with a sub-path base URL |

---

## Customization

| Goal | Where |
|------|-------|
| Colors / dark mode | `css/main.css` — edit CSS custom properties in `:root` / `html.dark` |
| Add paper link | `config.json → paper.links` |
| Change methods or order | `config.json → methods` |
| Adjust sync tolerance | `src/components/syncPlayer.js → SYNC_THRESHOLD` |
| Video grid layout | `css/main.css → .videos-grid` |
