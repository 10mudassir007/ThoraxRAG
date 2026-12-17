import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const root = fileURLToPath(new URL(".", import.meta.url));
const apiTarget = process.env.THORAXRAG_API ?? "http://127.0.0.1:7860";

/**
 * The production build is written into `app/static/` so the FastAPI service
 * serves it in place:
 *   /            -> app/static/index.html
 *   /test/       -> app/static/test/index.html   (test-only diagnostics)
 *   /assets/*    -> app/static/assets/*
 *
 * In development (`npm run dev`) Vite serves both pages and proxies /api and
 * /test/health to the FastAPI service on port 7860.
 */
export default defineConfig({
  appType: "mpa",
  plugins: [react()],
  build: {
    outDir: resolve(root, "../app/static"),
    emptyOutDir: true,
    target: "es2022",
    rollupOptions: {
      input: {
        main: resolve(root, "index.html"),
        test: resolve(root, "test/index.html"),
      },
    },
  },
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
      "/test/health": { target: apiTarget, changeOrigin: true },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
      "/test/health": { target: apiTarget, changeOrigin: true },
    },
  },
});
