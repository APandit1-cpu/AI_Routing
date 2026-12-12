"use strict";
const el = id => document.getElementById(id);
let specs = {}, configured = {}, source = "gateway", keys = {}, history = [];
let pending = "", best = "", reason = "", busy = false;
const status = message => { el("status").textContent = message; };

// Move legacy credentials into memory once, then remove persistent copies.
try {
  const legacy = JSON.parse(localStorage.getItem("providerSettings") || "{}");
  for (const [name, setting] of Object.entries(legacy)) {
    if (setting?.key) keys[name] = setting.key;
  }
  keys.opencode = localStorage.getItem("opencodeKey") || "";
  localStorage.removeItem("providerSettings");
  localStorage.removeItem("opencodeKey");
} catch { /* Storage may be disabled. */ }

function options(select, values) {
  select.replaceChildren(...values.map(([value, label]) => new Option(label, value)));
}
function models(name) {
  const spec = specs[name];
  if (source === "gateway") return spec.gateway.map(id => [id, id]);
  const entry = source === "regular" ? spec : spec.opencode;
  return (entry?.submodels || []).map(m => [m.id, m.label]);
}
function keyFor(name) { return source === "regular" ? name : source; }
function ready(name) { return Boolean(keys[keyFor(name)] || configured[name]?.[source]); }
function candidates() {
  const families = Object.keys(specs).filter(name => models(name).length);
  const connected = families.filter(ready);
  return connected.length ? connected : families;
}
function clearPreview() {
  pending = "";
  el("selection").hidden = true;
  el("route-heading").textContent = "Awaiting a prompt";
  el("why").textContent = "Your recommended model and the reason it fits will appear here.";
}
function showModel() {
  const name = el("family").value;
  options(el("model"), models(name));
  if (source !== "gateway") {
    const entry = source === "regular" ? specs[name] : specs[name].opencode;
    el("model").value = entry.default_submodel;
  } else if (el("mode").value === "economy" && ["Gemini", "Claude", "ChatGPT", "GLM"].includes(name)) {
    el("model").selectedIndex = el("model").options.length - 1;
  }
  el("route-heading").textContent = name;
  el("why").textContent = name === best ? reason : "You chose this family for the next message.";
  el("send").textContent = ready(name) ? "Send to model ↗" : "Connect to chat";
}
async function api(url, data) {
  const response = await fetch(url, data ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)} : {});
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || "The request failed.");
  return response;
}
function lock(value) {
  busy = value;
  for (const id of ["route","prompt","family","model","mode","send","settings","reset"]) el(id).disabled = value;
  document.querySelectorAll("[data-example]").forEach(button => button.disabled = value);
}
async function preview() {
  if (busy) return;
  const prompt = el("prompt").value.trim();
  if (!prompt) return;
  lock(true);
  status("Finding a route…");
  try {
    const eligible = candidates();
    const result = await (await api("/predict", {prompt, eligible, mode:el("mode").value})).json();
    best = result.best_model;
    reason = result.reason;
    pending = prompt;
    options(el("family"), eligible.map(name => [name, name]));
    el("family").value = best;
    showModel();
    el("selection").hidden = false;
    status("Recommended " + best + ". Review your route before sending.");
    el("selection").scrollIntoView({block:"nearest"});
  } catch (error) { status(error.message); } finally { lock(false); }
}
function message(label, text) {
  const block = document.createElement("div"), heading = document.createElement("strong");
  block.className = "message";
  heading.textContent = label;
  const content = document.createTextNode(text);
  block.append(heading, content);
  el("thread").append(block);
  return content;
}
async function readReply(response, node) {
  if (!response.headers.get("Content-Type")?.includes("ndjson")) {
    node.data = (await response.json()).reply;
    return;
  }
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = "", finished = false;
  try {
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream:!done});
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.text) node.appendData(event.text);
        if (event.done) finished = true;
      }
      if (done) break;
    }
    if (!finished || !node.data) throw new Error("No complete reply received.");
  } finally { reader.releaseLock(); }
}
function editConnection() {
  el("source").value = source;
  if (el("family").value) el("native").value = el("family").value;
  loadKey();
  el("dialog").showModal();
}
function loadKey() {
  const method = el("source").value;
  el("native-row").hidden = method !== "regular";
  el("key").value = keys[method === "regular" ? el("native").value : method] || "";
}
el("settings").onclick = editConnection;
el("source").onchange = el("native").onchange = loadKey;
el("save").onclick = () => {
  source = el("source").value;
  keys[keyFor(el("native").value)] = el("key").value.trim();
  el("dialog").close();
  el("key").value = "";
  el("connection").textContent = el("source").selectedOptions[0].text;
  clearPreview();
  if (el("prompt").value.trim()) preview();
};
el("family").onchange = showModel;
el("prompt").oninput = el("mode").onchange = () => {clearPreview(); status("");};
el("composer").onsubmit = event => {event.preventDefault(); preview();};
document.querySelectorAll("[data-example]").forEach(button => button.onclick = () => {
  el("prompt").value = button.dataset.example;
  clearPreview();
  preview();
});
el("send").onclick = async () => {
  const name = el("family").value;
  if (!pending || busy) return;
  if (!ready(name)) return editConnection();
  lock(true);
  status("Waiting for " + name + "…");
  const model = el("model").value;
  el("chat").hidden = false;
  const user = message("You", pending);
  const reply = message(model, "");
  try {
    const recent = history.slice(-16);
    while (new Blob([JSON.stringify(recent)]).size > 92000) recent.splice(0, 2);
    const response = await api("/chat", {model:name, source, api_key:keys[keyFor(name)], submodel:model,
      recommended:best, message:pending, history:recent, stream:true});
    await readReply(response, reply);
    history.push({role:"user",content:pending}, {role:"assistant",content:reply.data.slice(0,32000)});
    history = history.slice(-16);
    el("prompt").value = "";
    el("prompt").placeholder = "Ask a follow-up…";
    clearPreview();
    status("Reply received. You can route a follow-up.");
  } catch (error) {
    if (!reply.data) {user.parentNode.remove(); reply.parentNode.remove();}
    status(error.message);
  } finally { lock(false); }
};
el("reset").onclick = () => {
  history = []; el("thread").replaceChildren(); el("chat").hidden = true;
  el("prompt").value = ""; el("prompt").placeholder = "What are you working on?";
  clearPreview(); status(""); el("prompt").focus();
};
lock(true);
Promise.all([api("/provider_specs").then(r => r.json()), api("/key_status").then(r => r.json())])
  .then(([providers, availability]) => {
    specs = providers; configured = availability;
    options(el("native"), Object.keys(specs).map(name => [name,name]));
    lock(false);
  }).catch(() => status("Could not load connections. Refresh the page to retry."));
