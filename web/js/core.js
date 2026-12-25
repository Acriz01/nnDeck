// Small helpers shared by all pages. No framework and no build step: what is in this folder runs.

let words = {}, fallback = {};
export let language = "en";
export const LANGUAGES = { "zh-Hant": "繁中", "zh-Hans": "简中", en: "English" };

export async function loadLanguage(wanted) {
  if (!LANGUAGES[wanted]) {
    const sys = navigator.language.toLowerCase();
    wanted = !sys.startsWith("zh") ? "en" : /hans|cn|sg|my/.test(sys) ? "zh-Hans" : "zh-Hant";
  }
  const get = async (l) => (await fetch(`locales/${l}.json`)).json();
  [words, fallback] = await Promise.all([get(wanted), wanted === "en" ? {} : get("en")]);
  language = wanted;
  document.documentElement.lang = wanted;
}

export function t(key, values = {}) {
  const text = words[key] ?? fallback[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (all, k) => (k in values ? values[k] : all));
}
export const known = (key) => key in words || key in fallback;

// h("div.card", {onclick}, "text", child): text always becomes a text node, never HTML.
export function h(spec, attrs, ...children) {
  if (attrs === null || typeof attrs !== "object" || attrs instanceof Node || Array.isArray(attrs)) {
    children.unshift(attrs);
    attrs = {};
  }
  const [tag, ...classes] = spec.split(".");
  const el = document.createElement(tag || "div");
  if (classes.length) el.className = classes.join(" ");
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className += " " + v;
    else if (k === "style") el.style.cssText = v;
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  put(el, ...children);
  return el;
}
export function put(el, ...children) {
  for (const c of children.flat(Infinity)) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}
export const fill = (el, ...children) => (el.replaceChildren(), put(el, ...children));

const ICONS = {
  home: "M4 11 12 4l8 7v9h-5v-6H9v6H4z", data: "M4 6h16M4 12h16M4 18h16M8 4v4M8 10v4M8 16v4",
  train: "M4 20V10M10 20V4M16 20v-8M22 20H2", analyze: "M10 4a6 6 0 1 0 0 12 6 6 0 0 0 0-12M15 15l6 6",
  view: "M3 5h18v14H3zM12 5v14M3 12h18", models: "M12 3 3 8l9 5 9-5zM3 13l9 5 9-5",
  assistant: "M4 5h16v11H10l-5 4v-4H4z", settings: "M4 7h9M17 7h3M4 17h3M11 17h9M15 4v6M9 14v6", go: "M9 5l7 7-7 7",
};
export function icon(name, cls = "") {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true", class: cls })) s.setAttribute(k, v);
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", ICONS[name]);
  s.append(p);
  return s;
}

// ---- talking to the server
export class Problem extends Error {
  constructor(e) {
    super(errorText(e));
    this.info = e;
  }
}
export function errorText(e) {
  if (!e) return "";
  if (typeof e === "string") return e;
  const text = t(known(e.key) ? e.key : "err.unexpected", e.values ?? {});
  const technical = ["err.unexpected", "err.engine", "err.process", "err.dataset_check", "err.model_import", "err.llm_unreachable"];
  return e.detail && technical.includes(e.key) ? `${text}\n${e.detail}` : text;
}
export async function api(path, body, method) {
  let r;
  try {
    r = await fetch("/api/" + path, body === undefined ? { method: method ?? "GET" }
      : { method: method ?? "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Problem({ key: "err.closed" });
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Problem(data.error ?? { key: "err.unexpected", detail: `HTTP ${r.status}` });
  return data;
}
export const post = (path, body = {}) => api(path, body);
export const del = (path) => api(path, undefined, "DELETE");
export const seg = encodeURIComponent;

// ---- messages, dialogs
export function toast(text, bad = false) {
  const el = h("div.toast", { class: bad ? "bad" : "" }, text);
  document.getElementById("toasts").append(el);
  setTimeout(() => el.remove(), bad ? 11000 : 5000);
}
// Runs an action, shows problems, and keeps its button from being pressed twice.
export async function attempt(fn, button) {
  if (button) button.disabled = true;
  try {
    return await fn();
  } catch (e) {
    if (!(e instanceof Problem)) console.error(e);
    toast(e.message, true);
  } finally {
    if (button) button.disabled = false;
  }
}
export const button = (label, fn, cls = "", attrs = {}) =>
  h("button" + (cls && "." + cls.replaceAll(" ", ".")), { type: "button", onclick: (e) => attempt(fn, e.currentTarget), ...attrs }, label);

export function dialog(title, content, buttons) {
  const d = h("dialog", { "aria-label": title });
  const close = () => { d.close(); d.remove(); };
  const err = h("div");
  const run = async (fn, b) => {
    b.disabled = true;
    fill(err);
    try {
      if ((await fn()) !== false) close();
    } catch (e) {
      fill(err, h("div.note.bad", { role: "alert" }, e.message));
    } finally {
      b.disabled = false;
    }
  };
  const row = h("div.row.end", buttons.map((b) => h("button", { type: b.fn ? "submit" : "button", class: b.cls ?? "",
    onclick: (e) => { e.preventDefault(); b.fn ? run(b.fn, e.currentTarget) : close(); } }, b.label)));
  d.append(h("form", { onsubmit: (e) => e.preventDefault() }, h("h2", title), content, err, row));
  d.addEventListener("cancel", () => d.remove());
  document.body.append(d);
  d.showModal();
  return { close, error: (text) => fill(err, h("div.note.bad", text)) };
}
export const confirm = (title, text, label, fn, danger = true) =>
  dialog(title, h("p", text), [{ label: t("cancel") }, { label, cls: danger ? "danger" : "primary", fn }]);

// ---- choosing files: Windows' own dialog in the window, a simple list in a browser
const bridge = () => window.pywebview?.api;
export async function pickFolder() {
  if (bridge()) return bridge().pick_folder();
  return browser("");
}
export async function pickFile(description, endings) {
  if (bridge()) return bridge().pick_file(description, endings.map((e) => "*" + e).join(";"));
  return browser(endings.join(","));
}
export const canShowFolder = () => Boolean(bridge());
export const showFolder = (path) => bridge()?.show_folder(path);
export async function saveText(name, text) {
  if (bridge()) return bridge().save_text(name, text);
  const a = h("a", { href: URL.createObjectURL(new Blob([text])), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  return true;
}
function browser(files) {
  return new Promise((done) => {
    const here = h("strong.clip"), list = h("div.list", { style: "max-height:46vh;overflow:auto;margin:0" });
    let current = "";
    const go = async (path) => {
      const d = await api(`browse?path=${seg(path)}&files=${seg(files)}`);
      current = d.path;
      here.textContent = d.path || t("pick.computer");
      const name = (p) => p.split(/[\\/]/).filter(Boolean).pop() ?? p;
      fill(list, d.parent !== null && h("button", { type: "button", onclick: () => attempt(() => go(d.parent)) }, t("pick.up")),
        d.folders.map((f) => h("button", { type: "button", onclick: () => attempt(() => go(f)) }, name(f), h("span.muted", icon("go")))),
        d.files.map((f) => h("button", { type: "button", onclick: () => { dlg.close(); done(f); } }, name(f))));
      for (const s of list.querySelectorAll("svg")) s.style.width = "16px";
    };
    const dlg = dialog(files ? t("pick.file") : t("pick.folder"), h("div.stack", here, list), [
      { label: t("cancel"), fn: () => done("") }, ...(files ? [] : [{ label: t("pick.this"), cls: "primary", fn: () => { if (!current) return false; done(current); } }])]);
    attempt(() => go(""));
  });
}
// A field with a chosen path and a button. onchange gets the new path.
export function pathField(label, hint, kind, onchange, file) {
  const value = h("div.value.muted", t("pick.none"));
  const field = h("div.stack", h("strong", label), hint && h("span.muted.small", hint), h("div.path", value,
    button(t(kind === "folder" ? "pick.folder" : "pick.file"), async () => {
      const p = kind === "folder" ? await pickFolder() : await pickFile(...file);
      if (p) { value.textContent = field.value = p; value.classList.remove("muted"); await onchange(p); }
    })));
  field.value = "";
  return field;
}

// ---- formatting
export const num = (v, digits = 0) => (v === null || v === undefined ? "–" : Number(v).toLocaleString(language, { minimumFractionDigits: digits, maximumFractionDigits: digits }));
export const dice = (v) => num(v, 3);
export const percent = (v) => (v === null || v === undefined ? "–" : num(v * 100, 0) + "%");
export function duration(s) {
  if (s === null || s === undefined) return "–";
  if (s < 90) return t("time.seconds", { n: Math.round(s) });
  if (s < 5400) return t("time.minutes", { n: Math.round(s / 60) });
  if (s < 172800) return t("time.hours", { n: num(s / 3600, s < 36000 ? 1 : 0) });
  return t("time.days", { n: num(s / 86400, 1) });
}
export const when = (s) => new Date(s * 1000).toLocaleString(language, { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
export function hours([a, b]) {
  if (b < 1) return t("time.under_hour");
  return b <= 48 ? t("time.range_hours", { a: num(Math.max(1, a)), b: num(b) }) : t("time.range_days", { a: num(Math.max(0.5, a / 24), 1), b: num(b / 24, 1) });
}
export function wedge(value) {
  const el = h("div.wedge", { role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round(value * 100)) });
  const at = value * 21;
  for (let n = 0; n < 21; n++) {
    const i = h("i", { style: `--n:${n};--part:${Math.round((at - n) * 100)}%` });
    if (n + 1 <= at) i.className = "on";
    else if (n < at) i.className = "now";
    el.append(i);
  }
  return el;
}
export const modelTitle = (m) => m.name || `${m.network || (/U2Net|CSEA/i.test(m.trainer) ? m.trainer.replace("nnUNetTrainer_", "") : "nnU-Net")} ${m.configuration.startsWith("2d") ? "2D" : "3D"}`;
export const note = (kind, ...c) => h("div.note" + (kind && "." + kind), ...c);
