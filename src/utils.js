/**
 * Shared utility helpers.
 */

/** Format seconds → "M:SS" */
export function formatTime(secs) {
  if (!isFinite(secs) || isNaN(secs)) return '0:00';
  const m = Math.floor(secs / 60);
  const s = Math.floor(secs % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

/** Escape HTML special characters. */
export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

/** Show a brief toast message. */
export function showToast(message, durationMs = 2200) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toast.classList.remove('show'), durationMs);
}

/** Apply or remove dark mode on <html>. */
export function applyDarkMode(dark) {
  document.documentElement.classList.toggle('dark', dark);
  const sun  = document.getElementById('icon-sun');
  const moon = document.getElementById('icon-moon');
  if (sun)  sun.style.display  = dark ? 'none' : '';
  if (moon) moon.style.display = dark ? ''     : 'none';
}

/** Returns true if the OS prefers dark mode. */
export function systemPrefersDark() {
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
}

/**
 * Resolve an asset path that may be a relative path from public/.
 * Strips leading "/" and prepends the Vite BASE URL.
 * @param {string} path  e.g. "/assets/teaser.png" or "assets/teaser.png"
 * @returns {string}
 */
export function resolveAsset(path) {
  if (!path) return '';
  if (path.startsWith('http') || path.startsWith('//')) return path;
  const base = import.meta.env.BASE_URL; // always ends with "/"
  return base + path.replace(/^\//, '');
}
