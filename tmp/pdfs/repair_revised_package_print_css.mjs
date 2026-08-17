import fs from "node:fs";

const sourcePath = process.argv[2];
if (!sourcePath) {
  throw new Error(
    "Usage: node repair_revised_package_print_css.mjs <report-index.html>",
  );
}

const marker = "data-codex-revised-pdf-print";
let html = fs.readFileSync(sourcePath, "utf8");
html = html.replace(
  /<style data-codex-revised-pdf-print>[\s\S]*?<\/style>/g,
  "",
);

const printCss = `
<style ${marker}>
@media print {
  @page {
    size: A4 landscape;
    margin: 12mm;
  }

  html,
  body {
    width: auto !important;
    min-width: 0 !important;
    overflow: visible !important;
  }

  [data-image-export-exclude="true"],
  .viz-card-actions,
  .table-scroll-edge {
    display: none !important;
  }

  .table-scroll-shell,
  .table-wrap,
  .table-scroll-content {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    overflow: visible !important;
    padding-bottom: 0 !important;
  }

  .table-scroll-content table {
    width: 100% !important;
    min-width: 0 !important;
    table-layout: fixed !important;
    font-size: 10px !important;
  }

  .table-scroll-content col {
    width: auto !important;
  }

  .table-scroll-content th,
  .table-scroll-content td {
    max-width: none !important;
    overflow: visible !important;
    overflow-wrap: anywhere !important;
    text-overflow: clip !important;
    white-space: normal !important;
  }

  .report-stack-item-chart,
  .report-stack-item-table,
  .chart-card,
  .table-card {
    break-inside: avoid-page !important;
    page-break-inside: avoid !important;
  }

  #model_heading,
  #studies_heading {
    break-after: avoid-page !important;
    page-break-after: avoid !important;
  }
}
</style>`;

const headClose = html.lastIndexOf("</head>");
if (headClose < 0) throw new Error("Static report is missing </head>");
html = `${html.slice(0, headClose)}${printCss}\n${html.slice(headClose)}`;
fs.writeFileSync(sourcePath, html, "utf8");
