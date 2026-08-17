import fs from "node:fs";
import { createRequire } from "node:module";

const [inputPath, outputPath, pageCountText] = process.argv.slice(2);
if (!inputPath || !outputPath || !pageCountText) {
  throw new Error(
    "Usage: node trim_blank_final_page.mjs <input.pdf> <output.pdf> <pages-to-keep>",
  );
}

const require = createRequire(import.meta.url);
const { PDFDocument } = require(
  "C:\\Users\\Lenovo\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\node\\node_modules\\pdf-lib",
);

const source = await PDFDocument.load(fs.readFileSync(inputPath));
const keep = Number(pageCountText);
if (!Number.isInteger(keep) || keep < 1 || keep >= source.getPageCount()) {
  throw new Error("The requested page count must remove at least one page.");
}

const trimmed = await PDFDocument.create();
const pages = await trimmed.copyPages(
  source,
  Array.from({ length: keep }, (_, index) => index),
);
for (const page of pages) trimmed.addPage(page);
trimmed.setTitle("PFAS Rejection Model: What Works and What Still Fails");
trimmed.setSubject(
  "External validation, failure analysis, methodology, and recommended model improvements.",
);
trimmed.setCreator("OpenAI Codex");
trimmed.setProducer("pdf-lib");

fs.writeFileSync(outputPath, await trimmed.save());
