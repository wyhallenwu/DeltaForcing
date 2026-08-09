/**
 * App shell — dark mode, navigation, footer, hash router.
 * Called once by main.js with the fully-adapted config object.
 *
 * Routing:
 *   #           → Home
 *   #trials     → Home, scrolled to trial gallery
 *   #trial/N    → Trial page (N = numeric trial id)
 */

import { renderHome  } from './pages/home.js';
import { renderTrial } from './pages/trial.js';
import { applyDarkMode, systemPrefersDark } from './utils.js';

export function initApp(config) {
  // Initialise dark mode before first render to avoid flash
  initDarkMode();

  // Wait for DOM
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => boot(config));
  } else {
    boot(config);
  }
}

function boot(config) {
  initMeta(config);
  initNav(config);
  initFooter(config);

  // Remove the static loading placeholder baked into index.html
  document.getElementById('initial-loader')?.remove();

  route(config);
  window.addEventListener('hashchange', () => route(config));
}

// ── Meta ─────────────────────────────────────────────────────
function initMeta({ site, paper }) {
  document.title = `${site.title ?? 'Delta Forcing'} — ${paper.subtitle ?? 'Research Demo'}`;
  setMeta('description', paper.abstract?.slice(0, 160) ?? site.description ?? '');
  setMeta('og:title',    paper.title ?? site.title ?? '');
  setMeta('og:description', paper.abstract?.slice(0, 160) ?? '');
}

function setMeta(name, content) {
  if (!content) return;
  document.querySelector(`meta[name="${name}"], meta[property="${name}"]`)
    ?.setAttribute('content', content);
}

// ── Dark mode ────────────────────────────────────────────────
function initDarkMode() {
  const stored = localStorage.getItem('df-dark-mode');
  // Default to dark — the cinematic design requires it
  applyDarkMode(stored !== null ? stored === 'true' : true);

  document.getElementById('dark-mode-toggle')?.addEventListener('click', () => {
    const isDark = document.documentElement.classList.contains('dark');
    applyDarkMode(!isDark);
    localStorage.setItem('df-dark-mode', String(!isDark));
  });
}

// ── Navigation ───────────────────────────────────────────────
function initNav(config) {
  document.getElementById('nav-logo-link')?.addEventListener('click', e => {
    e.preventDefault();
    window.location.hash = '';
  });

  const navLinks = document.getElementById('nav-trial-links');
  if (!navLinks) return;

  // Home
  navLinks.appendChild(makeNavLink('Home', '#', () => { window.location.hash = ''; }));

  // All Trials
  navLinks.appendChild(makeNavLink('All Trials', '#trials', () => {
    const h = window.location.hash.replace('#', '');
    if (!h || h === 'trials') {
      document.getElementById('trials')?.scrollIntoView({ behavior: 'smooth' });
    } else {
      window.location.hash = 'trials';
    }
  }));

  // Individual trial links
  config.trials.forEach(trial => {
    navLinks.appendChild(makeNavLink(`T${trial.id}`, `#trial/${trial.id}`, () => {
      window.location.hash = `trial/${trial.id}`;
    }, trial.title));
  });

  window.addEventListener('hashchange', () => updateNavActive(config));
  updateNavActive(config);
}

function makeNavLink(text, href, onClick, title = '') {
  const a = document.createElement('a');
  a.className = 'nav-link';
  a.href = href;
  a.textContent = text;
  if (title) a.title = title;
  a.addEventListener('click', e => { e.preventDefault(); onClick(); });
  return a;
}

function updateNavActive(config) {
  const hash   = window.location.hash.replace('#', '');
  const isHome = !hash || hash === 'trials';

  document.querySelectorAll('.nav-link').forEach(a => {
    const href = (a.getAttribute('href') ?? '').replace('#', '');
    const active =
      (isHome  && (href === '' || href === 'trials')) ||
      (!isHome && href === hash);
    a.classList.toggle('active', active);
  });
}

// ── Footer ───────────────────────────────────────────────────
function initFooter({ paper }) {
  const el = document.getElementById('footer-text');
  if (el) {
    el.innerHTML = `${paper.title ?? 'Delta Forcing'} &mdash; Research Demo &bull; ${new Date().getFullYear()}`;
  }
  const ghLink = document.getElementById('footer-gh-link');
  if (ghLink && paper.links?.github) {
    ghLink.href = paper.links.github;
    ghLink.style.display = '';
  }
}

// ── Router ───────────────────────────────────────────────────
function route(config) {
  const hash  = window.location.hash.replace('#', '').trim();
  const appEl = document.getElementById('app');
  if (!appEl) return;

  const m = hash.match(/^trial\/(\d+)$/);
  if (m) {
    renderTrial(appEl, config, parseInt(m[1], 10));
  } else {
    renderHome(appEl, config);
    if (hash === 'trials') {
      requestAnimationFrame(() =>
        document.getElementById('trials')?.scrollIntoView({ behavior: 'smooth' })
      );
    }
  }

  updateNavActive(config);
}
