/**
 * Home page renderer.
 * Produces the hero, contributions, and trial gallery sections.
 */

import { escapeHtml, assetUrl } from '../utils.js';

/**
 * Render the home page into the given container.
 *
 * @param {HTMLElement} container
 * @param {Object}      config     Full site config
 */
export function renderHome(container, config) {
  const { paper, site, methods, trials } = config;
  const base = site.baseUrl || '';

  container.innerHTML = '';

  // ── Hero ─────────────────────────────────────────────────
  const hero = document.createElement('section');
  hero.className = 'hero animate-up';
  hero.innerHTML = `
    <div class="container">
      ${paper.venue ? `<div class="hero-venue">${escapeHtml(paper.venue)}</div>` : ''}
      <h1 class="hero-title">${escapeHtml(paper.title)}</h1>
      <p class="hero-subtitle">${escapeHtml(paper.subtitle || '')}</p>

      ${_renderAuthors(paper)}

      ${_renderLinks(paper.links, base)}

      ${paper.abstract ? `
        <div class="hero-abstract">
          <h3>Abstract</h3>
          <p>${escapeHtml(paper.abstract)}</p>
        </div>
      ` : ''}

      ${paper.teaserImage ? `
        <figure class="teaser-figure">
          <img src="${assetUrl(base, paper.teaserImage)}" alt="Teaser figure" loading="lazy" />
          ${paper.teaserCaption ? `<figcaption>${escapeHtml(paper.teaserCaption)}</figcaption>` : ''}
        </figure>
      ` : ''}
    </div>
  `;
  container.appendChild(hero);

  // ── Contributions ────────────────────────────────────────
  if (paper.contributions?.length) {
    const section = document.createElement('section');
    section.className = 'section-contributions';
    section.innerHTML = `
      <div class="container">
        <div class="section-header">
          <p class="section-label">Contributions</p>
          <h2 class="section-title">What Makes Delta Forcing Different</h2>
          <p class="section-desc">Our method addresses key limitations of existing interactive video generation approaches.</p>
        </div>
        <div class="contributions-grid stagger-children">
          ${paper.contributions.map(c => `
            <div class="contribution-card">
              ${c.icon ? `<span class="contribution-icon">${c.icon}</span>` : ''}
              <h3>${escapeHtml(c.title)}</h3>
              <p>${escapeHtml(c.description)}</p>
            </div>
          `).join('')}
        </div>
      </div>
    `;
    container.appendChild(section);
  }

  // ── Trial Gallery ────────────────────────────────────────
  const trialsSection = document.createElement('section');
  trialsSection.className = 'section-trials';
  trialsSection.id = 'trials';
  trialsSection.innerHTML = `
    <div class="container">
      <div class="section-header">
        <p class="section-label">Evaluation</p>
        <h2 class="section-title">Video Comparison Results</h2>
        <p class="section-desc">
          ${trials.length} trials comparing Delta Forcing against ${methods.length - 1} baselines.
          Each trial runs for 60 seconds with 6 evolving text prompts.
        </p>
      </div>

      <div class="trial-gallery stagger-children" id="trial-gallery">
        ${trials.map(trial => _renderTrialCard(trial, methods, base)).join('')}
      </div>
    </div>
  `;
  container.appendChild(trialsSection);

  // ── Wire up trial card click navigation ─────────────────
  trialsSection.querySelectorAll('[data-trial-id]').forEach(el => {
    el.addEventListener('click', (e) => {
      e.preventDefault();
      window.location.hash = `trial/${el.dataset.trialId}`;
    });
  });
}

// ── Private helpers ──────────────────────────────────────────

function _renderAuthors(paper) {
  const authors     = paper.authors     ?? [];
  const affilList   = paper.affiliationList ?? [];
  const authorNotes = paper.authorNotes     ?? [];
  if (!authors.length) return '';

  const authorRow = authors.map((a, i) => {
    const supParts = [
      ...(a.affiliations ?? []).map(String),
      ...(a.notes        ?? []),
    ];
    const sup  = supParts.length ? `<sup class="author-sup">${supParts.map(escapeHtml).join(',')}</sup>` : '';
    const name = a.url
      ? `<a href="${escapeHtml(a.url)}" target="_blank" rel="noopener">${escapeHtml(a.name)}</a>`
      : escapeHtml(a.name);
    return `<span>${name}${sup}</span>${i < authors.length - 1 ? '<span class="author-sep">·</span>' : ''}`;
  }).join('');

  const affilRow = affilList.length ? `
    <div class="author-affiliations">
      ${affilList.map(af => `<span><sup>${escapeHtml(String(af.id))}</sup>${escapeHtml(af.name)}</span>`).join('<span class="affil-sep">·</span>')}
    </div>` : '';

  const notesRow = authorNotes.length ? `
    <div class="author-notes">
      ${authorNotes.map(n => `<span><sup>${escapeHtml(n.symbol)}</sup>${escapeHtml(n.label)}</span>`).join('<span class="affil-sep">·</span>')}
    </div>` : '';

  return `
    <div class="hero-authors">
      <div class="author-names">${authorRow}</div>
      ${affilRow}
      ${notesRow}
    </div>`;
}

// SVG icon definitions for paper links
const LINK_ICONS = {
  arxiv: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
    <polyline points="14 2 14 8 20 8"/>
    <line x1="16" y1="13" x2="8" y2="13"/>
    <line x1="16" y1="17" x2="8" y2="17"/>
    <polyline points="10 9 9 9 8 9"/>
  </svg>`,

  github: `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" stroke="none">
    <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483
      0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466
      -.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832
      .092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688
      -.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0
      0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028
      1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012
      2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0 0 22 12.017C22 6.484 17.522 2 12 2z"/>
  </svg>`,

  checkpoints: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
    <polyline points="7 10 12 15 17 10"/>
    <line x1="12" y1="15" x2="12" y2="3"/>
  </svg>`,

  paper: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
    <polyline points="14 2 14 8 20 8"/>
  </svg>`,

  video: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <polygon points="5 3 19 12 5 21 5 3"/>
  </svg>`,

  poster: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
    <rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>
    <polyline points="21 15 16 10 5 21"/>
  </svg>`,
};

function _renderLinks(links, base) {
  if (!links) return '';
  const items = [
    links.arxiv        && { href: links.arxiv,        icon: LINK_ICONS.arxiv,        label: 'arXiv'        },
    links.paper        && { href: links.paper,         icon: LINK_ICONS.paper,        label: 'Paper'        },
    links.github       && { href: links.github,        icon: LINK_ICONS.github,       label: 'Code'         },
    links.checkpoints  && { href: links.checkpoints,   icon: LINK_ICONS.checkpoints,  label: 'Checkpoints'  },
    links.poster       && { href: links.poster,        icon: LINK_ICONS.poster,       label: 'Poster'       },
    links.video        && { href: links.video,         icon: LINK_ICONS.video,        label: 'Video'        },
  ].filter(Boolean);

  // Always show the "View Comparisons" button even if no external links
  return `
    <div class="hero-links">
      ${items.map(item => `
        <a href="${escapeHtml(item.href)}" class="btn btn-outline" target="_blank" rel="noopener">
          ${item.icon} ${escapeHtml(item.label)}
        </a>
      `).join('')}
      <a href="#trials" class="btn btn-primary">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="6 9 12 15 18 9"/></svg>
        View Comparisons
      </a>
    </div>
  `;
}

function _renderTrialCard(trial, methods, base) {
  const methodDots = methods.map(m =>
    `<span class="method-dot" style="background:${escapeHtml(m.color)}" title="${escapeHtml(m.name)}"></span>`
  ).join('');

  const promptPreviews = trial.prompts.slice(0, 3).map((p, i) =>
    `<div class="prompt-preview" title="${escapeHtml(p)}">
      ${i === 0 ? '▶ ' : ''}${escapeHtml(p)}
    </div>`
  ).join('');

  return `
    <a class="trial-card" href="#trial/${trial.id}" data-trial-id="${trial.id}" role="button" aria-label="Open Trial ${trial.id}: ${escapeHtml(trial.title)}">
      <div class="trial-card-header">
        <div class="trial-number" aria-hidden="true">${trial.id}</div>
        <div class="trial-card-info">
          <div class="trial-card-title">${escapeHtml(trial.title)}</div>
          ${trial.description ? `<div class="trial-card-desc">${escapeHtml(trial.description)}</div>` : ''}
        </div>
      </div>
      <div class="trial-card-prompts">
        ${promptPreviews}
        ${trial.prompts.length > 3 ? `<div class="prompt-preview" style="color:var(--text-muted)">+${trial.prompts.length - 3} more prompts…</div>` : ''}
      </div>
      <div class="trial-card-footer">
        <div class="method-dots">${methodDots}</div>
        <span class="view-link">View comparison →</span>
      </div>
    </a>
  `;
}
