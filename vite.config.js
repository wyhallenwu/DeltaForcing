import { defineConfig } from 'vite';

/**
 * Base URL:
 *  - Local dev:       '/'                    (npm run dev)
 *  - GitHub Actions:  '/delta-forcing-demo/' (set via env var)
 *
 * To override for a different repo name, set the VITE_BASE env variable
 * in your GitHub Actions workflow or .env file:
 *   VITE_BASE=/my-repo-name/
 */
export default defineConfig({
  base: process.env.VITE_BASE ?? '/',

  build: {
    outDir:    'dist',
    emptyOutDir: true,
  },
});
