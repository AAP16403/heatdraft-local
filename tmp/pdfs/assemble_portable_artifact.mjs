import fs from "node:fs";
import path from "node:path";

const [packageDir, outputPath] = process.argv.slice(2);
if (!packageDir || !outputPath) {
  throw new Error(
    "Usage: node assemble_portable_artifact.mjs <package-dir> <artifact.json>",
  );
}

const dataDir = path.join(packageDir, "dist", "client", "data");
const manifest = JSON.parse(
  fs.readFileSync(path.join(dataDir, "manifest.json"), "utf8"),
);
const snapshot = JSON.parse(
  fs.readFileSync(path.join(dataDir, "snapshot.json"), "utf8"),
);

const artifact = {
  surface: "report",
  manifest,
  snapshot,
  sources: manifest.sources ?? [],
};

fs.writeFileSync(outputPath, `${JSON.stringify(artifact, null, 2)}\n`, "utf8");
