import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api is served by FastAPI (uvicorn braintumour.api:app --port 8000). In production the same
// FastAPI process also serves frontend/dist, so the site and API share one origin.
const api = { "/api": { target: "http://127.0.0.1:8000", changeOrigin: true } };

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: api },
  preview: { port: 4173, proxy: api },
});
