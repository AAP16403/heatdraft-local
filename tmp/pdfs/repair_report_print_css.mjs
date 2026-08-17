import fs from "node:fs";

const sourcePath = process.argv[2];
if (!sourcePath) {
  throw new Error("Usage: node repair_report_print_css.mjs <report.html>");
}

const marker = "data-codex-pdf-print-repair";
let html = fs.readFileSync(sourcePath, "utf8");

html = html.replace(
  /<style data-codex-pdf-print-repair>[\s\S]*?<\/style>/g,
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

  .pdf-source-notes {
    break-inside: avoid-page;
    page-break-inside: avoid;
  }
}

.pdf-source-notes {
  box-sizing: border-box;
  width: min(100% - 48px, 1030px);
  margin: 36px auto 52px;
  color: #202124;
  font: 14px/1.55 Arial, sans-serif;
}

.pdf-source-notes h2 {
  margin: 0 0 12px;
  font-size: 24px;
}

.pdf-source-notes ul {
  margin: 0;
  padding-left: 22px;
}

.pdf-source-notes li {
  margin: 7px 0;
}
</style>`;

const sourceNotes = `
<section class="pdf-source-notes" aria-label="Sources">
  <h2>Sources</h2>
  <ul>
    <li><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC13173650/">Tomsovic et al. (2026), PFAS rejection in nanofiltration and reverse osmosis</a>; supplementary workbook <code>es6c02287_si_002.xlsx</code>, DOI 10.1021/acs.est.6c02287, CC-BY 4.0.</li>
    <li>Molecule-held-out and WATRES evaluation outputs: <code>hybrid_training_results.json</code> and <code>radjenovic_2008_watres.csv</code>.</li>
    <li>Row-level PFAS predictions: <code>pfas_external_predictions.csv</code>; reproducible aggregations: <code>report_queries.sql</code>.</li>
    <li>Report generated from the validated artifact state dated July 28, 2026 at 12:30 UTC.</li>
  </ul>
</section>`;

html = html.replace(
  /<section class="pdf-source-notes"[\s\S]*?<\/section>/g,
  "",
);

const headClose = html.lastIndexOf("</head>");
if (headClose < 0) throw new Error("Static report is missing </head>");
html = `${html.slice(0, headClose)}${printCss}\n${html.slice(headClose)}`;

const bodyClose = html.lastIndexOf("</body>");
if (bodyClose < 0) throw new Error("Static report is missing </body>");
html = `${html.slice(0, bodyClose)}${sourceNotes}\n${html.slice(bodyClose)}`;

fs.writeFileSync(sourcePath, html, "utf8");
