/**
 * Entry point.
 *
 * Imports config.json as a static JSON module (Vite resolves this at build time).
 * Adapts the raw schema to the internal shape expected by all page components,
 * then hands off to app.js for routing/rendering.
 *
 * Video path rule
 * ───────────────
 * config.json stores paths as "/videos/ours/ours-1.mp4"
 * Vite serves public/ at the site root, so the correct runtime URL is:
 *   import.meta.env.BASE_URL + "videos/ours/ours-1.mp4"
 *
 * import.meta.env.BASE_URL is:
 *   "/"                      during `npm run dev`
 *   "/delta-forcing-demo/"   during `npm run build` (set via VITE_BASE env var)
 */

import rawConfig from '../config.json';
import { initApp }  from './app.js';

const BASE = import.meta.env.BASE_URL; // always ends with "/"

// ── Schema adapter ───────────────────────────────────────────
function adaptConfig(raw) {
  const methods = raw.methods ?? [];

  const trials = (raw.trials ?? []).map((t, index) => {
    // Sequential display id: 1, 2, 3 … regardless of trial_id string
    const seqId = index + 1;

    // Build method lookup map, then reorder to match methods array order
    const byModel = Object.fromEntries(t.videos.map(v => [v.model_id, v]));
    const ordered = methods
      .filter(m => byModel[m.id])
      .map(m => {
        const v   = byModel[m.id];
        const rel = v.video_path.replace(/^\//, ''); // strip leading "/"
        return {
          methodId: v.model_id,
          src:      BASE + rel,
          poster:   v.poster ? BASE + v.poster.replace(/^\//, '') : null,
        };
      });

    return {
      id:             seqId,
      trialId:        t.trial_id,                  // original string, e.g. "trial_01"
      // Use explicit title from config if provided, otherwise fall back to sequential label
      title:          t.title       ?? `Trial ${seqId}`,
      description:    t.description ?? '',
      promptInterval: t.promptInterval ?? 10,
      prompts:        t.prompts ?? [],
      videos:         ordered,
    };
  });

  return {
    site:    raw.site    ?? {},
    paper:   raw.paper   ?? {},
    methods,
    trials,
  };
}

initApp(adaptConfig(rawConfig));
