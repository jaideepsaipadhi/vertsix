// The page of the site, as it is, into the app; the list is that of the package.
const fs = require("fs"), path = require("path");
const root = path.join(__dirname, ".."), to = path.join(__dirname, "page");
const hook = fs.readFileSync(path.join(root, "tools", "wheel_hook.py"), "utf8");
const names = hook.match(/PAGE = \(([\s\S]*?)\)/)[1].match(/"[^"]+"/g).map(s => s.slice(1, -1));
const version = require("./package.json").version;
if (!fs.readFileSync(path.join(root, "pyproject.toml"), "utf8")
      .includes(`version = "${version}"`))
  throw new Error("package.json and pyproject.toml have different versions");
fs.rmSync(to, { recursive: true, force: true });
for (const name of names) {
  fs.mkdirSync(path.dirname(path.join(to, name)), { recursive: true });
  fs.copyFileSync(path.join(root, "static", name), path.join(to, name));
}
