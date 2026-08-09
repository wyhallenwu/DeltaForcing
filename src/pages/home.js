/**
 * Home page — hero, contributions, trial gallery.
 */

import { escapeHtml, resolveAsset } from '../utils.js';

export function renderHome(container, config) {
  const { paper, methods, trials } = config;

  container.innerHTML = '';
  container.appendChild(renderHero(paper));
  if (paper.contributions?.length) container.appendChild(renderContributions(paper));
  container.appendChild(renderDemoGallery(trials, methods));
  container.appendChild(renderCitation());

  // Navigate on click / Enter
  container.querySelectorAll('[data-trial-id]').forEach(card => {
    const go = () => { window.location.hash = `trial/${card.dataset.trialId}`; };
    card.addEventListener('click', go);
    card.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
  });

  // Autoplay videos when they enter the viewport, pause when they leave
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(
      entries => entries.forEach(entry => {
        const video = entry.target.querySelector('video');
        if (!video) return;
        if (entry.isIntersecting) video.play().catch(() => {});
        else                       video.pause();
      }),
      { threshold: 0.2 }
    );
    container.querySelectorAll('.video-card').forEach(card => io.observe(card));
  }
}

// ── Hero ─────────────────────────────────────────────────────

function renderHero(paper) {
  const sec = document.createElement('section');
  sec.className = 'hero animate-up';
  sec.innerHTML = `
    <div class="container">
      ${paper.venue ? `<div class="hero-venue">${escapeHtml(paper.venue)}</div>` : ''}

      <h1 class="hero-title">${escapeHtml(paper.title ?? '')}</h1>
      ${paper.subtitle ? `<p class="hero-subtitle">${escapeHtml(paper.subtitle)}</p>` : ''}

      ${renderAuthors(paper)}
      ${renderIconLinks(paper.links)}

      ${paper.abstract ? `
        <div class="hero-abstract">
          <h3>Abstract</h3>
          <p>${escapeHtml(paper.abstract)}</p>
        </div>` : ''}

      ${paper.teaserImage ? `
        <figure class="teaser-figure">
          <img src="${resolveAsset(paper.teaserImage)}" alt="Teaser figure" loading="lazy" />
          ${paper.teaserCaption
            ? `<figcaption>${escapeHtml(paper.teaserCaption)}</figcaption>`
            : ''}
        </figure>` : ''}

      <div class="hero-view-btn">
        <a href="#trials" class="btn btn-primary">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="6 9 12 15 18 9"/></svg>
          Explore Demos
        </a>
      </div>
    </div>
  `;
  return sec;
}

function renderAuthors(paper) {
  const authors = paper.authors;
  if (!authors?.length) return '';

  const affilList   = paper.affiliationList ?? [];
  const authorNotes = paper.authorNotes    ?? [];

  const authorRow = authors.map((a, i) => {
    const supParts = [
      ...(a.affiliations ?? []).map(String),
      ...(a.notes        ?? []),
    ];
    const sup = supParts.length ? `<sup class="author-sup">${supParts.map(escapeHtml).join(',')}</sup>` : '';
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

/**
 * Prominent 3-icon link row shown directly below the author list.
 * Only renders arxiv, github, and checkpoints (HuggingFace).
 * Hidden entirely if none of the three are set.
 */
function renderIconLinks(links) {
  // Always render all three buttons. When a URL is null the button is shown
  // as disabled so visitors can see it exists (you can fill in the URL later).
  const l = links ?? {};

  const items = [
    { href: l.arxiv,        label: 'arXiv',       sublabel: 'Paper',       icon: ICON_ARXIV,   color: '#b31b1b'           },
    { href: l.github,       label: 'GitHub',      sublabel: 'Code',        icon: ICON_GITHUB,  color: 'var(--text-primary)'},
    { href: l.checkpoints,  label: 'HuggingFace', sublabel: 'Checkpoints', icon: ICON_HF,      color: '#ff9d00'            },
  ];

  return `
    <div class="paper-links">
      ${items.map(it => {
        const hasLink = it.href && it.href !== 'null';
        return `
        <a ${hasLink
              ? `href="${escapeHtml(it.href)}" target="_blank" rel="noopener"`
              : `href="#" onclick="return false;" aria-disabled="true"`}
           class="paper-link-btn${hasLink ? '' : ' paper-link-disabled'}"
           style="--link-color:${it.color}"
           title="${hasLink ? escapeHtml(it.label) : 'Available after review'}">
          <span class="paper-link-icon">${it.icon}</span>
          <span class="paper-link-text">
            <span class="paper-link-label">${escapeHtml(it.label)}</span>
            <span class="paper-link-sub">${hasLink ? escapeHtml(it.sublabel) : 'Available after review'}</span>
          </span>
        </a>`;
      }).join('')}
    </div>`;
}

// ── Brand logos — resolved via Vite BASE_URL ──────────────────
// Files live in public/assets/logos/ and are served at /assets/logos/
const BASE = import.meta.env.BASE_URL;
const ICON_ARXIV  = `<img src="${BASE}assets/logos/arxiv.svg"       alt="arXiv"       width="28" height="28" style="object-fit:contain" />`;
const ICON_GITHUB = `<img src="${BASE}assets/logos/github.svg"      alt="GitHub"      width="28" height="28" style="object-fit:contain" />`;
const ICON_HF     = `<img src="${BASE}assets/logos/huggingface.svg" alt="HuggingFace" width="28" height="28" style="object-fit:contain" />`;

// ── Contributions ────────────────────────────────────────────

function renderContributions(paper) {
  const sec = document.createElement('section');
  sec.className = 'section-contributions';
  sec.innerHTML = `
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
          </div>`).join('')}
      </div>
    </div>`;
  return sec;
}

// ── Demo gallery — our method only, prompt overlay on hover ──

function renderDemoGallery(trials, methods) {
  const ourMethod = methods.find(m => m.id === 'ours') ?? methods[methods.length - 1];

  const sec = document.createElement('section');
  sec.className = 'section-demos';
  sec.id = 'trials';
  sec.innerHTML = `
    <div class="container">
      <div class="demo-gallery-header">
        <p class="section-label">Results</p>
        <h2 class="section-title">Demo Gallery</h2>
        <p class="section-desc">
          ${trials.length} multi-event scenarios &mdash; hover to read the prompts,
          click to compare with baselines.
        </p>
      </div>
      <div class="demo-gallery stagger-children">
        ${trials.map(trial => renderDemoCard(trial, ourMethod)).join('')}
      </div>
    </div>`;
  return sec;
}

// ── Citation ─────────────────────────────────────────────────

const BIBTEX = `@article{wu2026delta,
  title={Delta Forcing: Trust Region Steering for Interactive Autoregressive Video Generation},
  author={Wu, Yuheng and Gao, Xiangbo and Chen, Tianhao and Chen, Xinghao and Yin, Qing and Tu, Zhengzhong and Lee, Dongman},
  journal={arXiv preprint arXiv:2605.14382},
  year={2026}
}`;

function renderCitation() {
  const sec = document.createElement('section');
  sec.className = 'section-citation';
  sec.innerHTML = `
    <div class="container">
      <div class="section-header">
        <p class="section-label">Citation</p>
        <h2 class="section-title">Cite This Work</h2>
      </div>
      <div class="citation-block">
        <pre class="citation-pre"><code>${escapeHtml(BIBTEX)}</code></pre>
        <button class="citation-copy-btn" type="button" aria-label="Copy BibTeX">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
          Copy
        </button>
      </div>
    </div>`;

  sec.querySelector('.citation-copy-btn').addEventListener('click', () => {
    navigator.clipboard.writeText(BIBTEX).then(() => {
      const btn = sec.querySelector('.citation-copy-btn');
      btn.textContent = '✓ Copied';
      setTimeout(() => {
        btn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> Copy`;
      }, 2000);
    });
  });

  return sec;
}

function renderDemoCard(trial, ourMethod) {
  const vid = trial.videos.find(v => v.methodId === ourMethod.id);
  if (!vid) return '';

  const promptsHtml = trial.prompts.map((p, i) => `
    <p class="demo-prompt-item">
      <span class="demo-prompt-num">${i + 1}</span>${escapeHtml(p)}
    </p>`).join('');

  return `
    <div class="video-card" data-trial-id="${trial.id}" tabindex="0"
         role="button" aria-label="${escapeHtml(trial.title)} — click to compare with baselines">
      <div class="video-frame">
        <video src="${escapeHtml(vid.src)}"
               muted loop playsinline preload="none"
               aria-hidden="true"></video>
        <div class="prompt-overlay" aria-hidden="true">
          <span class="prompt-eyebrow">Prompts &middot; ${trial.prompts.length} segments</span>
          <div class="demo-prompt-list">${promptsHtml}</div>
        </div>
        <span class="compare-btn" aria-hidden="true">Compare baselines →</span>
      </div>
      <p class="video-caption">${escapeHtml(trial.title)}</p>
    </div>`;
}
