// The page of vertsix.com in a window of its own. Everything is in the app: it
// never asks the network for anything.
const { app, BrowserWindow, Menu, clipboard, dialog, net, protocol, session, shell } =
  require("electron");
const fs = require("fs"), path = require("path"), { pathToFileURL } = require("url");
const engine = require("./engine.js");

const HOME = "https://www.vertsix.com/";
const NEWS = "https://github.com/jaideepsaipadhi/vertsix/releases";
const PAGE = path.join(__dirname, "page"), START = "vertsix-app://page/";

// Nor does the browser underneath.
for (const no of ["disable-component-update", "disable-background-networking",
                  "disable-domain-reliability"])
  app.commandLine.appendSwitch(no);
app.commandLine.appendSwitch("dns-prefetch-disable");
// Whatever else it may think of asking for, it finds no address in the world.
app.commandLine.appendSwitch("host-resolver-rules", "MAP * ~NOTFOUND");
app.commandLine.appendSwitch("no-proxy-server");

// Pages of this scheme count as secure, which shared memory and the clipboard need.
protocol.registerSchemesAsPrivileged([{ scheme: "vertsix-app", privileges: {
  standard: true, secure: true, supportFetchAPI: true, codeCache: true } }]);

async function serve(request) {
  const name = decodeURIComponent(new URL(request.url).pathname).slice(1) || "index.html";
  if (name === "engine") return engine.answer(request);
  const file = path.normalize(path.join(PAGE, name));
  if (!file.startsWith(PAGE + path.sep) || !fs.existsSync(file) ||
      !fs.statSync(file).isFile())
    return new Response("not here", { status: 404 });
  const got = await net.fetch(pathToFileURL(file).toString());
  const headers = new Headers({
    "Content-Type": { ".html": "text/html; charset=utf-8", ".js": "text/javascript",
      ".css": "text/css", ".wasm": "application/wasm", ".svg": "image/svg+xml",
      ".png": "image/png", ".ico": "image/x-icon" }[path.extname(file)]
      || "application/octet-stream",
    "Cross-Origin-Opener-Policy": "same-origin",       // threads share memory
    "Cross-Origin-Embedder-Policy": "require-corp" });
  if (name !== "index.html") return new Response(got.body, { headers });
  // copied links lead to the site, where others can open them
  const text = (await got.text()).replace("</head>",
    `<script>window.VERTSIX_HOME = "${HOME}"; ` +
    `window.VERTSIX_ENGINE = ${await engine.file !== null};</script>\n</head>`);
  return new Response(text, { headers });
}

// "#v=2&model=..." of an address of the site, or null
function pictureOf(text) {
  const at = (text || "").trim().match(/#(v=\d+&[\w=&.,\/%+\-]*)$/) ||
             (text || "").trim().match(/#([\w=&.,\/%+\-]*\bv=\d+[\w=&.,\/%+\-]*)$/);
  return at ? "#" + at[1] : null;
}

const stateFile = () => path.join(app.getPath("userData"), "window.json");
function lastSize() {
  try {
    const { width, height, maximized } = JSON.parse(fs.readFileSync(stateFile(), "utf8"));
    if (width >= 400 && height >= 300) return { width, height, maximized };
  } catch (e) { /* the first time */ }
  return { width: 1360, height: 900, maximized: false };
}

function open(picture) {
  const size = lastSize();
  const win = new BrowserWindow({
    width: size.width, height: size.height, minWidth: 640, minHeight: 480,
    show: false, backgroundColor: "#050607", title: "vertsix",
    webPreferences: { preload: path.join(__dirname, "preload.js"),
                      sandbox: true, contextIsolation: true, nodeIntegration: false,
                      spellcheck: false } });         // it would fetch a dictionary
  if (size.maximized) win.maximize();
  if (!process.argv.includes("--self-test"))
    win.once("ready-to-show", () => win.show());
  win.on("close", () => {
    const { width, height } = win.getNormalBounds();
    try {
      fs.writeFileSync(stateFile(), JSON.stringify(
        { width, height, maximized: win.isMaximized() }));
    } catch (e) { /* it opens as large as the first time, then */ }
  });
  const outside = (url) => {
    if (/^https?:/.test(url)) shell.openExternal(url);
  };
  win.webContents.setWindowOpenHandler(({ url }) => {
    outside(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (event, url) => {
    if (url.startsWith(START)) return;
    event.preventDefault();
    outside(url);
  });
  win.loadURL(START + (picture || ""));
  return win;
}

const front = () => BrowserWindow.getFocusedWindow() || BrowserWindow.getAllWindows()[0];
function show(picture) {
  const win = front();
  if (!win) return open(picture);
  if (win.isMinimized()) win.restore();
  win.focus();
  if (picture) win.webContents.send("picture", picture);
}
function openCopied() {
  const picture = pictureOf(clipboard.readText());
  if (picture) return show(picture);
  dialog.showMessageBox(front(), { type: "info", message: "No link has been copied.",
    detail: "Copy a link to a picture of vertsix.com first, then choose this again." });
}
const press = (id) => () => front() && front().webContents.send("press", id);

function menu() {
  const mac = process.platform === "darwin";
  const item = (label, id, accelerator) => ({ label, accelerator, click: press(id) });
  return Menu.buildFromTemplate([
    ...(mac ? [{ role: "appMenu" }] : []),
    { label: "File", submenu: [
      { label: "New Window", accelerator: "CmdOrCtrl+N", click: () => open() },
      { label: "Open Copied Link", accelerator: "CmdOrCtrl+L", click: openCopied },
      { type: "separator" },
      item("Save Every Vertex (PNG)...", "btn-save-full", "CmdOrCtrl+S"),
      item("Save View (PNG)...", "btn-save"),
      item("Save as SVG...", "btn-save-svg", "CmdOrCtrl+Shift+S"),
      item("Save Heights...", "btn-save-heights"),
      item("Save Vertex Types...", "btn-save-types"),
      { type: "separator" },
      item("Copy Link to This Picture", "btn-link", "CmdOrCtrl+Shift+C"),
      item("Copy Python That Draws It", "btn-code", "CmdOrCtrl+Shift+P"),
      { type: "separator" },
      mac ? { role: "close" } : { role: "quit" }] },
    { role: "editMenu" },
    { label: "Sample", submenu: [
      item("Exact Sample", "btn-exact", "CmdOrCtrl+E"),
      item("Fast Approximate Sample", "btn-grow", "CmdOrCtrl+G"),
      item("Average Over Samples", "btn-average", "CmdOrCtrl+Shift+A"),
      { type: "separator" },
      item("Stop", "btn-stop", "CmdOrCtrl+.")] },
    { label: "View", submenu: [
      { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" },
      { type: "separator" }, { role: "togglefullscreen" }, { role: "reload" },
      { role: "toggleDevTools" }] },
    { role: "windowMenu" },
    { role: "help", submenu: [
      { label: "vertsix.com", click: () => shell.openExternal(HOME) },
      { label: "Newer Versions...", click: () => shell.openExternal(NEWS) },
      ...(mac ? [] : [{ label: "About vertsix", click: () => dialog.showMessageBox(front(), {
        type: "info", message: `vertsix ${app.getVersion()}`,
        detail: "Exact samples of the six-vertex model.\nBuilt by Jaideep Sai Padhi; " +
                "the project was proposed by Vadim Gorin.\nMIT License." }) }])] }]);
}

// vertsix://... from elsewhere: "vertsix:" in place of the site's address
const asked = (args) => args.map(a => (/^vertsix:/.test(a) ? pictureOf(a) : null))
  .find(Boolean);

if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on("second-instance", (event, args) => {
    const picture = asked(args);
    if (picture) show(picture); else open();
  });
  let early = asked(process.argv);
  app.on("open-url", (event, url) => {                 // macOS
    event.preventDefault();
    if (app.isReady()) show(pictureOf(url)); else early = pictureOf(url);
  });
  app.whenReady().then(() => {
    session.defaultSession.setSpellCheckerEnabled(false);   // it fetches a dictionary
    protocol.handle("vertsix-app", serve);
    if (app.isPackaged) app.setAsDefaultProtocolClient("vertsix");
    Menu.setApplicationMenu(menu());
    if (process.argv.includes("--self-test"))
      return require("./self-test.js")(open, () => app.exit(1), () => app.exit(0));
    open(early);
    app.on("activate", () => { if (!BrowserWindow.getAllWindows().length) open(); });
  });
  app.on("window-all-closed", () => { if (process.platform !== "darwin") app.quit(); });
}
