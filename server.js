const http = require("http");
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const ROOT = __dirname;
const PUBLIC_DIR = path.join(ROOT, "public");
const ARTIFACT_DIR = path.join(ROOT, "artifacts");
const FIGURE_DIR = path.join(ARTIFACT_DIR, "figures");
const PORT = Number(process.env.PORT || 3001);
const PYTHON = process.env.PYTHON || "python";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};

function send(res, status, body, contentType = "text/plain; charset=utf-8") {
  res.writeHead(status, { "Content-Type": contentType });
  res.end(body);
}

function sendJson(res, status, payload) {
  send(res, status, JSON.stringify(payload), "application/json; charset=utf-8");
}

function serveFile(res, filePath) {
  fs.readFile(filePath, (err, data) => {
    if (err) {
      send(
        res,
        err.code === "ENOENT" ? 404 : 500,
        err.code === "ENOENT" ? "Not found" : "Server error",
      );
      return;
    }

    const type =
      MIME[path.extname(filePath).toLowerCase()] || "application/octet-stream";
    res.writeHead(200, { "Content-Type": type });
    res.end(data);
  });
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];

  const headers = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const values = line.split(",");
    const row = {};
    headers.forEach((header, index) => {
      const key = header || "model";
      const raw = values[index] ?? "";
      const numeric = Number(raw);
      row[key] = raw !== "" && Number.isFinite(numeric) ? numeric : raw;
    });
    return row;
  });
}

function readJson(filePath, fallback = {}) {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    return fallback;
  }
}

function readCsv(filePath) {
  try {
    return parseCsv(fs.readFileSync(filePath, "utf8"));
  } catch {
    return [];
  }
}

function getFigureList() {
  try {
    return fs
      .readdirSync(FIGURE_DIR)
      .filter((name) => /\.(png|jpe?g|svg)$/i.test(name))
      .sort()
      .map((name) => ({
        name,
        title: name
          .replace(/^\d+_/, "")
          .replace(/\.[^.]+$/, "")
          .replace(/_/g, " "),
        url: `/artifacts/figures/${encodeURIComponent(name)}`,
      }));
  } catch {
    return [];
  }
}

function collectRequestBody(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
      if (body.length > 1_000_000) {
        reject(new Error("Request body terlalu besar."));
        req.destroy();
      }
    });
    req.on("end", () => resolve(body));
    req.on("error", reject);
  });
}

function runPrediction(payload) {
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON, [path.join(ROOT, "predict.py")], {
      cwd: ROOT,
      stdio: ["pipe", "pipe", "pipe"],
    });

    let stdout = "";
    let stderr = "";
    const timeout = setTimeout(() => {
      child.kill("SIGKILL");
      reject(
        new Error(
          "Prediksi timeout. Cek dependency Python dan model artifacts.",
        ),
      );
    }, 90000);

    child.stdout.on("data", (data) => {
      stdout += data.toString();
    });
    child.stderr.on("data", (data) => {
      stderr += data.toString();
    });
    child.on("error", (err) => {
      clearTimeout(timeout);
      reject(err);
    });
    child.on("close", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        reject(new Error(stderr || `Python exited with code ${code}`));
        return;
      }

      try {
        resolve(JSON.parse(stdout));
      } catch {
        reject(new Error(stderr || stdout || "Output prediksi tidak valid."));
      }
    });

    child.stdin.write(JSON.stringify(payload));
    child.stdin.end();
  });
}

async function handleApi(req, res, url) {
  if (req.method === "GET" && url.pathname === "/api/metadata") {
    const metadata = readJson(
      path.join(ARTIFACT_DIR, "ico_final_model_metadata.json"),
    );
    const evaluation = readCsv(
      path.join(ARTIFACT_DIR, "final_test_evaluation.csv"),
    );
    const validation = readCsv(
      path.join(ARTIFACT_DIR, "validation_model_comparison.csv"),
    );
    const featureImportance = readCsv(
      path.join(ARTIFACT_DIR, "feature_importance.csv"),
    ).slice(0, 12);
    const featureAudit = readCsv(
      path.join(ARTIFACT_DIR, "feature_audit.csv"),
    );
    const featureLineage = readCsv(
      path.join(ARTIFACT_DIR, "dashboard_feature_mapping.csv"),
    );
    const interestInsights = readCsv(
      path.join(ARTIFACT_DIR, "interest_insights.csv"),
    );
    const scenarioCheck = readCsv(
      path.join(ARTIFACT_DIR, "scenario_probability_check.csv"),
    );
    const dataQuality = readJson(
      path.join(ARTIFACT_DIR, "data_quality_report.json"),
    );
    sendJson(res, 200, {
      ok: true,
      metadata,
      evaluation,
      validation,
      featureImportance,
      featureAudit,
      featureLineage,
      interestInsights,
      scenarioCheck,
      dataQuality,
      figures: getFigureList(),
    });
    return;
  }

  if (req.method === "GET" && url.pathname === "/api/health") {
    const metadataExists = fs.existsSync(
      path.join(ARTIFACT_DIR, "ico_final_model_metadata.json"),
    );
    const modelExists = fs.existsSync(
      path.join(ARTIFACT_DIR, "ico_final_model_pipeline.pkl"),
    );
    sendJson(res, 200, {
      ok: metadataExists && modelExists,
      python: PYTHON,
      metadataExists,
      modelExists,
      figures: getFigureList().length,
    });
    return;
  }

  if (req.method === "POST" && url.pathname === "/api/predict") {
    try {
      const raw = await collectRequestBody(req);
      const payload = JSON.parse(raw || "{}");
      const result = await runPrediction(payload);
      sendJson(res, result.ok === false ? 500 : 200, result);
    } catch (err) {
      sendJson(res, 500, {
        ok: false,
        error: err.message,
        hint: "Pastikan dependency Python sudah terpasang: pip install -r requirements.txt",
      });
    }
    return;
  }

  sendJson(res, 404, { ok: false, error: "API route not found" });
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);

  if (url.pathname.startsWith("/api/")) {
    handleApi(req, res, url);
    return;
  }

  if (url.pathname.startsWith("/artifacts/figures/")) {
    const fileName = path.basename(decodeURIComponent(url.pathname));
    serveFile(res, path.join(FIGURE_DIR, fileName));
    return;
  }

  const publicPath = url.pathname === "/" ? "/index.html" : url.pathname;
  const normalized = path.normalize(publicPath).replace(/^(\.\.[/\\])+/, "");
  const filePath = path.join(PUBLIC_DIR, normalized);

  if (!filePath.startsWith(PUBLIC_DIR)) {
    send(res, 403, "Forbidden");
    return;
  }

  serveFile(res, filePath);
});

server.listen(PORT, () => {
  console.log(`ICO dashboard running at http://localhost:${PORT}`);
});
