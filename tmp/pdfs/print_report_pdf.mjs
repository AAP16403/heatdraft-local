import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const [url, outputPath, executablePath] = process.argv.slice(2);
if (!url || !outputPath || !executablePath) {
  throw new Error("Usage: node print_report_pdf.mjs <url> <output.pdf> <chrome.exe>");
}

const browser = await chromium.launch({
  executablePath,
  headless: true,
});

try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
  });
  await page.goto(url, { waitUntil: "networkidle" });
  await page.waitForFunction(
    () => document.body.innerText.includes("HeatDraft Simulation Validation Report"),
    null,
    { timeout: 15000 },
  );
  await page.emulateMedia({ media: "print" });
  await page.pdf({
    path: outputPath,
    format: "A4",
    landscape: true,
    printBackground: true,
    displayHeaderFooter: false,
    preferCSSPageSize: false,
    margin: {
      top: "12mm",
      right: "12mm",
      bottom: "12mm",
      left: "12mm",
    },
  });
} finally {
  await browser.close();
}
