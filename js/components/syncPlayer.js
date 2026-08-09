/**
 * SyncPlayer — Synchronized 4-up video comparison player.
 *
 * Manages playback of N videos in lock-step. Video[0] is the "master";
 * on timeupdate it nudges the other videos back into sync if they drift
 * more than SYNC_THRESHOLD seconds.
 *
 * Also drives the prompt banner update via an onPromptChange callback.
 */

import { formatTime, promptIndexAt, assetUrl } from '../utils.js';

const SYNC_THRESHOLD = 0.3; // seconds; resync if drift exceeds this

export class SyncPlayer {
  /**
   * @param {Object} opts
   * @param {HTMLElement}  opts.container       Where to render
   * @param {Object}       opts.trial           Trial config object
   * @param {Object[]}     opts.methods         Global methods array
   * @param {string}       opts.baseUrl         Site base URL for asset resolution
   * @param {Function}     opts.onPromptChange  (promptIndex: number, currentTime: number) => void
   */
  constructor({ container, trial, methods, baseUrl, onPromptChange }) {
    this.container       = container;
    this.trial           = trial;
    this.methods         = methods;
    this.baseUrl         = baseUrl;
    this.onPromptChange  = onPromptChange || (() => {});
    this.promptInterval  = trial.promptInterval || 10;

    this.videos     = [];   // HTMLVideoElement[]
    this.isPlaying  = false;
    this.isMuted    = true;
    this.playbackRate    = 1;
    this.lastPromptIndex = -1;

    this._animFrame = null;  // requestAnimationFrame handle
    this._seekBar   = null;
    this._timeLabel = null;

    this._render();
    this._attachControls();
  }

  // ── Private: Build DOM ──────────────────────────────────────

  _render() {
    // Build method map for quick lookup
    const methodMap = Object.fromEntries(this.methods.map(m => [m.id, m]));

    // Videos grid
    const grid = document.createElement('div');
    grid.className = 'videos-grid';

    this.trial.videos.forEach((vidCfg, idx) => {
      const method = methodMap[vidCfg.methodId] || { name: vidCfg.methodId, badge: '', color: '#888', id: vidCfg.methodId };
      const isOurs = method.badge?.toLowerCase() === 'ours';

      const slot = document.createElement('div');
      slot.className = 'video-slot' + (isOurs ? ' is-ours' : '');
      slot.style.setProperty('--method-color', method.color);

      // Header
      slot.innerHTML = `
        <div class="video-slot-header">
          <span class="method-name">${escHtml(method.name)}</span>
          ${method.badge ? `<span class="method-badge" style="background:${method.color}">${escHtml(method.badge)}</span>` : ''}
        </div>
        <div class="video-wrapper">
          <video
            preload="metadata"
            muted
            playsinline
            ${vidCfg.poster ? `poster="${assetUrl(this.baseUrl, vidCfg.poster)}"` : ''}
          ></video>
          <div class="video-loading" id="vload-${this.trial.id}-${idx}">
            <div class="loader-spinner"></div>
            <span>Loading…</span>
          </div>
          <div class="video-error hidden" id="verr-${this.trial.id}-${idx}">
            <span class="video-error-icon">⚠</span>
            <span>Video not available</span>
            <span class="video-error-path">${escHtml(vidCfg.src)}</span>
          </div>
        </div>
      `;

      grid.appendChild(slot);

      const videoEl = slot.querySelector('video');
      const loadEl  = slot.querySelector(`#vload-${this.trial.id}-${idx}`);
      const errEl   = slot.querySelector(`#verr-${this.trial.id}-${idx}`);

      // Set src via JS so we can prepend baseUrl
      videoEl.src = assetUrl(this.baseUrl, vidCfg.src);

      // Loading state management
      videoEl.addEventListener('canplay', () => loadEl.classList.add('hidden'), { once: true });
      videoEl.addEventListener('waiting', () => loadEl.classList.remove('hidden'));
      videoEl.addEventListener('playing', () => loadEl.classList.add('hidden'));
      videoEl.addEventListener('error',   () => {
        loadEl.classList.add('hidden');
        errEl.classList.remove('hidden');
      });

      // Master video (index 0) drives sync + controls
      if (idx === 0) {
        videoEl.addEventListener('timeupdate', () => this._onMasterTimeUpdate());
        videoEl.addEventListener('ended',      () => this._onEnded());
        videoEl.addEventListener('play',       () => this._onMasterPlay());
        videoEl.addEventListener('pause',      () => this._onMasterPause());
      }

      this.videos.push(videoEl);
    });

    // Controls row
    const controls = this._buildControls();

    // Prompt timeline (click to seek)
    const timeline = this._buildTimeline();

    this.container.appendChild(grid);
    this.container.appendChild(controls);
    this.container.appendChild(timeline);

    this._seekBar   = controls.querySelector('.seek-bar');
    this._timeLabel = controls.querySelector('.seek-time');
    this._durationLabel = controls.querySelector('.seek-duration');
  }

  _buildControls() {
    const wrap = document.createElement('div');
    wrap.className = 'player-controls';

    wrap.innerHTML = `
      <div class="control-group">
        <button class="ctrl-btn primary" id="ctrl-play" title="Play all (Space)">
          ${iconPlay()} Play All
        </button>
        <button class="ctrl-btn" id="ctrl-restart" title="Restart all">
          ${iconRestart()} Restart
        </button>
        <button class="ctrl-btn" id="ctrl-mute" title="Toggle mute">
          ${iconMute()} Muted
        </button>
      </div>
      <div class="control-group speed-group" role="group" aria-label="Playback speed">
        <span class="speed-label">Speed</span>
        <button class="ctrl-btn speed-btn active" data-rate="1"  title="Normal speed">1×</button>
        <button class="ctrl-btn speed-btn"         data-rate="2"  title="2× speed">2×</button>
        <button class="ctrl-btn speed-btn"         data-rate="4"  title="4× speed">4×</button>
      </div>
      <div class="seek-container">
        <span class="seek-time">0:00</span>
        <input type="range" class="seek-bar" min="0" max="60" step="0.1" value="0" aria-label="Seek" />
        <span class="seek-duration">1:00</span>
      </div>
    `;

    // Wire up buttons
    wrap.querySelector('#ctrl-play').addEventListener('click',    () => this.togglePlay());
    wrap.querySelector('#ctrl-restart').addEventListener('click', () => this.restart());
    wrap.querySelector('#ctrl-mute').addEventListener('click',    () => this.toggleMute());

    // Speed buttons
    wrap.querySelectorAll('.speed-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const rate = parseFloat(btn.dataset.rate);
        this.setSpeed(rate);
        wrap.querySelectorAll('.speed-btn').forEach(b => b.classList.toggle('active', b === btn));
      });
    });

    // Seek bar
    const seekBar = wrap.querySelector('.seek-bar');
    seekBar.addEventListener('input', () => {
      this.seekAll(parseFloat(seekBar.value));
      this._updatePromptDisplay(parseFloat(seekBar.value));
    });
    // Pause while scrubbing, resume after
    seekBar.addEventListener('mousedown', () => { if (this.isPlaying) { this._pauseAll(); this._wasPaused = true; } });
    seekBar.addEventListener('touchstart', () => { if (this.isPlaying) { this._pauseAll(); this._wasPaused = true; } }, { passive: true });
    seekBar.addEventListener('mouseup',   () => { if (this._wasPaused) { this._playAll(); this._wasPaused = false; } });
    seekBar.addEventListener('touchend',  () => { if (this._wasPaused) { this._playAll(); this._wasPaused = false; } });

    // Keyboard shortcut: Space = play/pause (when focus inside player)
    this.container.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && e.target.tagName !== 'BUTTON') {
        e.preventDefault();
        this.togglePlay();
      }
    });
    this.container.setAttribute('tabindex', '0');

    this._controlsEl = wrap;
    return wrap;
  }

  _buildTimeline() {
    const wrap = document.createElement('div');
    wrap.className = 'prompt-timeline';

    const title = document.createElement('div');
    title.className = 'prompt-timeline-title';
    title.textContent = 'Prompt Timeline — click any row to seek';
    wrap.appendChild(title);

    const rows = document.createElement('div');
    rows.className = 'timeline-rows';

    this.trial.prompts.forEach((prompt, i) => {
      const startSec = i * this.promptInterval;
      const row = document.createElement('div');
      row.className = 'timeline-row';
      row.dataset.promptIndex = i;
      row.innerHTML = `
        <span class="timeline-time">${formatTime(startSec)}</span>
        <span class="timeline-prompt">${escHtml(prompt)}</span>
      `;
      row.addEventListener('click', () => {
        this.seekAll(startSec);
        if (!this.isPlaying) this.play();
      });
      rows.appendChild(row);
    });

    wrap.appendChild(rows);
    this._timelineEl = rows;
    return wrap;
  }

  // ── Private: Sync Logic ─────────────────────────────────────

  _onMasterTimeUpdate() {
    const master = this.videos[0];
    const t = master.currentTime;

    // Sync followers
    this.videos.forEach((v, i) => {
      if (i === 0) return;
      if (Math.abs(v.currentTime - t) > SYNC_THRESHOLD) {
        v.currentTime = t;
      }
    });

    // Update seek bar + time label
    if (this._seekBar) this._seekBar.value = t;
    if (this._timeLabel) this._timeLabel.textContent = formatTime(t);

    this._updatePromptDisplay(t);
  }

  _updatePromptDisplay(t) {
    const idx = Math.min(
      Math.floor(t / this.promptInterval),
      this.trial.prompts.length - 1
    );

    if (idx !== this.lastPromptIndex) {
      this.lastPromptIndex = idx;
      this.onPromptChange(idx, t);

      // Update timeline rows
      if (this._timelineEl) {
        this._timelineEl.querySelectorAll('.timeline-row').forEach((row) => {
          const ri = parseInt(row.dataset.promptIndex, 10);
          row.classList.toggle('active', ri === idx);
        });
      }
    }
  }

  _onMasterPlay() {
    this.isPlaying = true;
    this._updatePlayButton();
  }

  _onMasterPause() {
    this.isPlaying = false;
    this._updatePlayButton();
  }

  _onEnded() {
    this.isPlaying = false;
    this._updatePlayButton();
  }

  _updatePlayButton() {
    const btn = this._controlsEl?.querySelector('#ctrl-play');
    if (!btn) return;
    if (this.isPlaying) {
      btn.innerHTML = `${iconPause()} Pause All`;
      btn.classList.add('primary');
    } else {
      btn.innerHTML = `${iconPlay()} Play All`;
      btn.classList.add('primary');
    }
  }

  // ── Private: Playback ───────────────────────────────────────

  _playAll() {
    const promises = this.videos.map(v => v.play().catch(() => {}));
    return Promise.all(promises);
  }

  _pauseAll() {
    this.videos.forEach(v => v.pause());
  }

  // ── Private: Controls wiring ────────────────────────────────

  _attachControls() {
    // Update duration once master metadata loaded
    if (this.videos[0]) {
      this.videos[0].addEventListener('loadedmetadata', () => {
        const dur = this.videos[0].duration;
        if (this._seekBar) this._seekBar.max = dur || 60;
        if (this._durationLabel) this._durationLabel.textContent = formatTime(dur || 60);
      });
    }
  }

  // ── Public API ──────────────────────────────────────────────

  /** Toggle between play and pause. */
  togglePlay() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  /** Play all videos. */
  play() {
    this._playAll();
  }

  /** Pause all videos. */
  pause() {
    this._pauseAll();
  }

  /** Restart all videos from t=0. */
  restart() {
    this.seekAll(0);
    this._playAll();
  }

  /** Seek all videos to a given time. */
  seekAll(t) {
    this.videos.forEach(v => {
      v.currentTime = t;
    });
    if (this._seekBar)  this._seekBar.value = t;
    if (this._timeLabel) this._timeLabel.textContent = formatTime(t);
    this._updatePromptDisplay(t);
  }

  /**
   * Set playback rate on all videos.
   * @param {number} rate  e.g. 1, 2, 4
   */
  setSpeed(rate) {
    this.playbackRate = rate;
    this.videos.forEach(v => { v.playbackRate = rate; });
  }

  /** Toggle mute on all videos. */
  toggleMute() {
    this.isMuted = !this.isMuted;
    this.videos.forEach(v => { v.muted = this.isMuted; });
    const btn = this._controlsEl?.querySelector('#ctrl-mute');
    if (btn) {
      btn.innerHTML = this.isMuted
        ? `${iconMute()} Muted`
        : `${iconUnmute()} Audio`;
    }
  }

  /** Clean up — pause and remove event listeners. */
  destroy() {
    this._pauseAll();
    cancelAnimationFrame(this._animFrame);
  }
}

// ── SVG icon helpers ─────────────────────────────────────────

function iconPlay() {
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" stroke="none"><polygon points="5 3 19 12 5 21 5 3"/></svg>`;
}
function iconPause() {
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`;
}
function iconRestart() {
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 .49-3.5"/></svg>`;
}
function iconMute() {
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>`;
}
function iconUnmute() {
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>`;
}

function escHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
