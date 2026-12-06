// Vite configuration: the React plugin compiles JSX and enables fast refresh.
// Files in public/ (our images) are served from "/", e.g. /images/uodd/...
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
});
