/// <reference types="vitest/config" />
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development the API runs separately on port 8102; in production FastAPI serves this build.
const api = 'http://127.0.0.1:8102'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5182,
    strictPort: true,
    proxy: { '/api': api, '/health': api },
  },
  test: {
    include: ['src/**/*.test.ts'],
  },
})
