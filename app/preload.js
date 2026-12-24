// The menus press the page's own buttons, and a link goes where the page looks
// for one: in its address.
const { ipcRenderer } = require("electron");
ipcRenderer.on("press", (event, id) => {
  const button = document.getElementById(id);
  if (button && !button.disabled && button.offsetParent) button.click();
});
ipcRenderer.on("picture", (event, hash) => {
  if (location.hash === hash) location.reload(); else location.hash = hash;
});
