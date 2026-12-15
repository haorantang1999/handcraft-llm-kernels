#!/usr/bin/env node
/**
 * Headless-Chrome screenshot / smoke driver for the web whiteboard.
 *
 * Uses the Chrome DevTools Protocol over the built-in WebSocket (Node >= 22),
 * so it needs no npm dependencies. Typical use:
 *
 *   node tools/capture_ui.js --url "http://127.0.0.1:8765/?problem=T1-03" \
 *        --code problems/T1-03_causal_gqa_attention/reference.py \
 *        --submit --out data/ui_passed.png
 *
 * Options:
 *   --url <url>        page to open (required)
 *   --out <path>       screenshot path (default data/ui_capture.png)
 *   --code <file>      load this python file into the Monaco editor
 *   --submit           click the "提交核验" button after loading the code
 *   --dismiss-modal    close the post-pass defense modal before screenshotting
 *   --wait-ms <n>      extra wait after judge finishes (default 1200)
 *   --timeout-ms <n>   overall CDP timeout (default 90000)
 *   --port <n>         remote debugging port (default 9222)
 */
const fs = require("fs");
const http = require("http");
const path = require("path");

function parseArgs(argv) {
  const args = { out: "data/ui_capture.png", waitMs: 1200, timeoutMs: 90000, port: 9222 };
  for (let i = 2; i < argv.length; i += 1) {
    const token = argv[i];
    if (token === "--url") args.url = argv[++i];
    else if (token === "--out") args.out = argv[++i];
    else if (token === "--code") args.codeFile = argv[++i];
    else if (token === "--submit") args.submit = true;
    else if (token === "--dismiss-modal") args.dismissModal = true;
    else if (token === "--wait-ms") args.waitMs = Number(argv[++i]);
    else if (token === "--timeout-ms") args.timeoutMs = Number(argv[++i]);
    else if (token === "--port") args.port = Number(argv[++i]);
  }
  if (!args.url) throw new Error("--url is required");
  return args;
}

function getJson(pathname, port) {
  return new Promise((resolve, reject) => {
    const request = http.get({ host: "127.0.0.1", port, path: pathname }, (response) => {
      let body = "";
      response.on("data", (chunk) => { body += chunk; });
      response.on("end", () => {
        try { resolve(JSON.parse(body)); } catch (err) { reject(err); }
      });
    });
    request.on("error", reject);
    request.setTimeout(5000, () => request.destroy(new Error("CDP http timeout")));
  });
}

async function waitForTarget(port, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const targets = await getJson("/json", port);
      const page = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
      if (page) return page;
    } catch (err) { /* chrome not ready yet */ }
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  throw new Error("no CDP page target became available");
}

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    ws.onmessage = (event) => {
      let message;
      try { message = JSON.parse(event.data); } catch (err) { return; }
      if (message.id && this.pending.has(message.id)) {
        const { resolve, reject } = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) reject(new Error(JSON.stringify(message.error)));
        else resolve(message.result);
      }
    };
  }
  send(method, params) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params: params || {} }));
    });
  }
  async evaluate(expression, awaitPromise = false) {
    const result = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise,
      returnByValue: true,
      userGesture: true,
    });
    if (result.exceptionDetails) {
      throw new Error(result.exceptionDetails.text + " :: " + expression.slice(0, 120));
    }
    return result.result ? result.result.value : undefined;
  }
}

async function main() {
  const args = parseArgs(process.argv);
  const target = await waitForTarget(args.port, args.timeoutMs);
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = () => reject(new Error("websocket failed"));
  });
  const cdp = new Cdp(ws);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1680, height: 1050, deviceScaleFactor: 1, mobile: false,
  });

  await cdp.send("Page.navigate", { url: args.url });
  const deadline = Date.now() + args.timeoutMs;
  // wait until app + editor + problem are ready
  for (;;) {
    if (Date.now() > deadline) throw new Error("app did not become ready");
    const ready = await cdp.evaluate(
      "Boolean(window.__hclkApp && window.__hclkApp.state && window.__hclkApp.state.problem && window.__hclkEditor)"
    );
    if (ready) break;
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  await new Promise((resolve) => setTimeout(resolve, 800));

  if (args.codeFile) {
    const source = fs.readFileSync(args.codeFile, "utf8");
    await cdp.evaluate(
      `window.__hclkEditor.setValue(${JSON.stringify(source)}); window.__hclkEditor.pushUndoStop();`
    );
    await new Promise((resolve) => setTimeout(resolve, 500));
  }

  if (args.submit) {
    await cdp.evaluate("window.__hclkApp.submit()");
    for (;;) {
      if (Date.now() > deadline) throw new Error("judge did not finish");
      const judging = await cdp.evaluate("Boolean(window.__hclkApp.state.judging)");
      const hasVerdict = await cdp.evaluate(
        "Boolean(document.querySelector('.verdict, .gate-terminal .gate-row, .terminal-body'))"
      );
      if (!judging && hasVerdict) break;
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
    await new Promise((resolve) => setTimeout(resolve, args.waitMs));
  }

  if (args.dismissModal) {
    const closed = await cdp.evaluate(
      "(() => { const b = document.querySelector('[data-modal-close]'); if (!b) return false; b.click(); return true; })()"
    );
    if (closed) await new Promise((resolve) => setTimeout(resolve, 700));
  }

  const shot = await cdp.send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
  const outPath = path.resolve(args.out);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, Buffer.from(shot.data, "base64"));
  console.log("screenshot written:", outPath, fs.statSync(outPath).size, "bytes");
  ws.close();
}

main().catch((err) => {
  console.error("capture_ui failed:", err.message);
  process.exit(1);
});
