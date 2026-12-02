import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

import { PART_B, PART_B_FILES } from "./src/config/partb";
import { DOWNLOADS, SITE } from "./src/config/site";

// Cross-origin isolation lets onnxruntime-web use several CPU threads (SharedArrayBuffer).
// Everything the page loads is same-origin (fonts are bundled), so these strict headers break nothing.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

/**
 * The page is rendered by JavaScript, so a crawler that only reads HTML would find no links. This plugin copies the
 * project links from src/config/site.ts into a hidden plain-HTML list in index.html and into /project.json.
 */
function projectLinks(): Plugin {
  const links: [string, string][] = [
    ["GitHub repository", SITE.githubUrl],
    ["Dataset (ZIP)", DOWNLOADS.dataset],
    ["Model weights (ONNX)", DOWNLOADS.model],
    ["Model details (JSON)", DOWNLOADS.modelMeta],
    ["All models in the demo (JSON)", DOWNLOADS.modelList],
    ["Project report", SITE.reportUrl],
    ["Presentation", SITE.presentationUrl],
    ["Presentation video (MP4)", DOWNLOADS.video],
    ["YouTube video", SITE.youtubeUrl],
    ["LinkedIn", SITE.linkedinUrl],
    ["Part B: Simple RNN vs LSTM (page)", PART_B.path],
  ];
  const partBLinks: [string, string][] = [
    ["Part A: FabricScan AI (page)", "/"],
    ["Part B source code (GitHub)", PART_B.githubUrl],
    ["Part B dataset splits (CSV)", PART_B.dataFolderUrl],
    ["Part B original dataset (Kaggle)", PART_B.datasetUrl],
    ["LSTM weights (ONNX)", PART_B_FILES.lstm],
    ["Simple RNN weights (ONNX)", PART_B_FILES.rnn],
    ["Vocabulary (JSON)", PART_B_FILES.vocab],
    ["Part B metrics (JSON)", PART_B_FILES.metrics],
    ["Part B report", PART_B.reportUrl],
    ["Part B presentation", PART_B.presentationUrl],
    ["Part B presentation video (MP4)", PART_B.videoFile],
    ["Part B YouTube video", PART_B.youtubeUrl],
    ["Part B LinkedIn post", PART_B.linkedinPostUrl],
  ];
  const escape = (s: string) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
  const nav = (items: [string, string][]) =>
    [
      '<nav id="project-links" aria-label="Project links" hidden>',
      "  <ul>",
      ...items.filter(([, url]) => url).map(([label, url]) => `    <li><a href="${escape(url)}">${escape(label)}</a></li>`),
      "  </ul>",
      "</nav>",
    ].join("\n    ");
  const html = nav(links);
  const partBHtml = nav(partBLinks);
  const json = JSON.stringify(
    {
      name: SITE.name,
      description: SITE.tagline,
      author: SITE.author,
      github: SITE.githubUrl,
      dataset: DOWNLOADS.dataset,
      model: { onnx: DOWNLOADS.model, meta: DOWNLOADS.modelMeta, list: DOWNLOADS.modelList },
      report: SITE.reportUrl,
      presentation: SITE.presentationUrl,
      video: DOWNLOADS.video,
      youtube: SITE.youtubeUrl,
      linkedin: SITE.linkedinUrl,
      part_b: {
        title: "Simple RNN vs LSTM: 3-class review sentiment (Positive, Neutral, Negative)",
        page: PART_B.path,
        github: PART_B.githubUrl,
        dataset: { splits: PART_B.dataFolderUrl, original: PART_B.datasetUrl },
        models: { lstm: PART_B_FILES.lstm, rnn: PART_B_FILES.rnn, vocab: PART_B_FILES.vocab },
        metrics: PART_B_FILES.metrics,
        report: PART_B.reportUrl,
        presentation: PART_B.presentationUrl,
        video: PART_B.videoFile,
        youtube: PART_B.youtubeUrl,
        linkedin_post: PART_B.linkedinPostUrl,
      },
    },
    null,
    2,
  );
  return {
    name: "project-links",
    transformIndexHtml: (page, ctx) => page.replace("</body>", `  ${ctx.path.includes("part-b") ? partBHtml : html}\n  </body>`),
    configureServer(server) {
      server.middlewares.use("/project.json", (_req, res) => {
        res.setHeader("Content-Type", "application/json");
        res.end(json);
      });
    },
    generateBundle() {
      this.emitFile({ type: "asset", fileName: "project.json", source: json });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), projectLinks()],
  server: { port: 5173, headers: isolation },
  preview: { port: 4173, headers: isolation },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 1200,
    // two pages: Part A (/) and Part B (/part-b/)
    rolldownOptions: { input: { main: "index.html", partb: "part-b/index.html" } },
  },
});
