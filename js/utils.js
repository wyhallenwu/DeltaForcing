/**
 * Utility helpers used across the application.
 */

/**
 * Format seconds as M:SS string.
 * @param {number} secs
 * @returns {string}
 */
export function formatTime(secs) {
  if (!isFinite(secs) || isNaN(secs)) return '0:00';
  const m = Math.floor(secs / 60);
  const s = Math.floor(secs % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

/**
 * Given a currentTime and a promptInterval, return the 0-based prompt index.
 * @param {number} currentTime   seconds
 * @param {number} promptInterval  seconds per prompt segment
 * @returns {number}
 */
export function promptIndexAt(currentTime, promptInterval) {
  return Math.min(Math.floor(currentTime / promptInterval), Infinity);
}

/**
 * Show a brief toast message.
 * @param {string} message
 * @param {number} [durationMs=2000]
 */
export function showToast(message, durationMs = 2000) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toast.classList.remove('show'), durationMs);
}

/**
 * Create an SVG icon element from a path string.
 * @param {string} pathData  SVG path d attribute
 * @param {number} [size=16]
 * @returns {SVGSVGElement}
 */
export function svgIcon(pathData, size = 16) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('width', size);
  svg.setAttribute('height', size);
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', pathData);
  svg.appendChild(path);
  return svg;
}

/**
 * Escape HTML special characters.
 * @param {string} str
 * @returns {string}
 */
export function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

/**
 * Debounce a function call.
 * @param {Function} fn
 * @param {number} delay  ms
 * @returns {Function}
 */
export function debounce(fn, delay) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), delay);
  };
}

/**
 * Check if the user prefers dark mode (system preference).
 * @returns {boolean}
 */
export function systemPrefersDark() {
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
}

/**
 * Apply or remove dark mode on <html>.
 * @param {boolean} dark
 */
export function applyDarkMode(dark) {
  document.documentElement.classList.toggle('dark', dark);
  const sun  = document.getElementById('icon-sun');
  const moon = document.getElementById('icon-moon');
  if (sun)  sun.style.display  = dark ? 'none'  : '';
  if (moon) moon.style.display = dark ? '' : 'none';
}

/**
 * Resolve an asset path relative to the site's base URL.
 * Prevents double-slashes.
 * @param {string} baseUrl  e.g. "/delta-forcing-demo" or ""
 * @param {string} path     e.g. "videos/trial01/delta_forcing.mp4"
 * @returns {string}
 */
export function assetUrl(baseUrl, path) {
  if (!path) return '';
  if (path.startsWith('http') || path.startsWith('//')) return path;
  const base = baseUrl.replace(/\/$/, '');
  const rel  = path.startsWith('/') ? path : `/${path}`;
  return `${base}${rel}`;
}
