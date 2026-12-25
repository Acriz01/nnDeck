import { api, attempt, button, dialog, fill, h, icon, LANGUAGES, language, loadLanguage, post, t, toast, wedge } from "./core.js";
import { jobLine } from "./jobs.js";
import home from "./pages/home.js";
import data from "./pages/data.js";
import train from "./pages/train.js";
import analyze from "./pages/analyze.js";
import view from "./pages/view.js";
import models from "./pages/models.js";
import assistant from "./pages/assistant.js";
import settings from "./pages/settings.js";

const PAGES = { home, data, train, analyze, view, models, assistant, settings };
export const app = { state: null, jobs: [], hardware: null };
const nav = document.getElementById("nav"), page = document.getElementById("page");
let leave = null, current = "", busy, onJobs = null;

export const go = (path) => { location.hash = "#/" + path; };
export const refreshState = async () => (app.state = await api("state"));
export async function hardware() { return (app.hardware ??= await api("hardware")); }

function drawNav() {
  busy = h("div");
  fill(nav, h("div.brand", h("img", { src: "icon.svg", alt: "" }), "nnDeck"),
    Object.keys(PAGES).map((p) => [p === "assistant" && h("div.fill"), h("a", { href: "#/" + p, "aria-current": p === current ? "page" : null }, icon(p), t("nav." + p))]), busy);
}

async function route() {
  const [name, query] = (location.hash.slice(2) || "home").split("?");
  current = PAGES[name] ? name : "home";
  leave?.();
  leave = onJobs = null;
  drawNav();
  drawBusy();
  const root = h("div.page");
  fill(page, root);
  page.scrollTop = 0;
  const params = Object.fromEntries(new URLSearchParams(query));
  await attempt(async () => {
    const ctx = { root, params, app, setLeave: (f) => (leave = f), onJobs: (f) => { onJobs = f; f(app.jobs); } };
    await PAGES[current](ctx);
  });
}

function drawBusy() {
  const j = app.jobs.find((x) => x.state === "running" && ["train", "analyze", "engine"].includes(x.kind));
  fill(busy, j && h("button.busy", { type: "button", onclick: () => go("home") }, h("span.clip", t("job.kind." + j.kind)), wedge(j.progress), h("small.muted", jobLine(j))));
}

let known = null;
async function poll() {
  try {
    app.jobs = await api("jobs");
    const now = Object.fromEntries(app.jobs.map((j) => [j.id, j.state]));
    if (known) {
      for (const j of app.jobs) {
        if (known[j.id] && known[j.id] !== j.state && ["done", "failed"].includes(j.state)) {
          toast(t(`job.toast.${j.state}`, { kind: t("job.kind." + j.kind), title: j.title }), j.state === "failed");
          if (j.kind === "engine") await refreshState();
        }
      }
    }
    known = now;
    drawBusy();
    onJobs?.(app.jobs);
  } catch { /* closed, or a hiccup: the next round tries again */ }
  setTimeout(poll, app.jobs.some((j) => ["running", "queued"].includes(j.state)) ? 1500 : 5000);
}

function welcome() {
  const box = h("div.stack", { style: "gap:16px" });
  const lang = h("div.segments", Object.entries(LANGUAGES).map(([k, v]) =>
    h("button", { type: "button", "aria-pressed": String(k === language), onclick: async () => { await loadLanguage(k); d.close(); welcome(); drawNav(); drawBusy(); } }, v)));
  fill(box, lang, h("p", t("welcome.text")), h("div.note.warn", h("strong", t("welcome.research")), h("p", t("welcome.research_text"))));
  const d = dialog(t("welcome.title"), box, [{ label: t("welcome.ok"), cls: "primary", fn: async () => {
    app.state.settings = await post("settings", { language, accepted_research_use: true });
    route();
  } }]);
}

export async function applySettings(s) {
  app.state.settings = s;
  document.documentElement.dataset.theme = s.theme;
  await loadLanguage(s.language);
  route();
}

await refreshState();
document.documentElement.dataset.theme = app.state.settings.theme;
await loadLanguage(app.state.settings.language);
window.addEventListener("hashchange", route);
app.jobs = await api("jobs").catch(() => []);
await route();
if (!app.state.settings.accepted_research_use) welcome();
poll();
