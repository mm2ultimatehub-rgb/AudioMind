import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => ({
  // GitHub Pages is hosted below /AudioMind/; Render serves the app at its domain root.
  base: mode === 'github-pages' ? '/AudioMind/' : '/',
  plugins: [react()],
}));
