import { button, h, icon, note, num, post, t, fill } from "../core.js";
import { jobList } from "../jobs.js";
import { app, go, hardware } from "../main.js";

export default async function home({ root, onJobs, setLeave }) {
  const engineBox = h("div"), work = h("div"), machine = h("div.stack");
  const way = (page, key) => h("a", { href: "#/" + page }, icon(page), h("strong", t(`home.${key}`)), h("span", t(`home.${key}_text`)), icon("go", "go"));
  root.append(h("div.head", h("div", h("h1", t("home.title")))), engineBox,
    h("div.split.wide-left",
      h("section", h("div.ways", way("analyze", "analyze"), way("train", "train"), way("view", "view"))),
      h("section", h("h2", t("home.computer")), machine)),
    h("section", h("h2", t("home.work")), work));

  let alive = true;
  setLeave(() => (alive = false));
  let shown = "";
  onJobs((jobs) => {
    const running = jobs.some((j) => j.kind === "engine" && ["running", "queued"].includes(j.state));
    const key = `${app.state.engine.installed}${running}`;
    if (shown !== key) { shown = key; fill(engineBox, engineNote(running)); }
    if (jobs.length) jobList(work, jobs.slice(0, 12), {});
    else if (!work.childElementCount) fill(work, h("p.muted", t("home.no_work")));
  });

  const { machine: m, plan } = await hardware();
  if (!alive) return;
  const gpu = m.gpus[plan.gpu_index] ?? m.gpus[0];
  fill(machine, h("dl.facts",
    h("dt", t("hw.gpu")), h("dd", gpu ? t("hw.gpu_value", { name: gpu.name, gb: num(gpu.vram_gb) }) : m.other_gpu || t("hw.none")),
    h("dt", t("hw.cpu")), h("dd", m.cpu), h("dt", t("hw.ram")), h("dd", `${num(m.ram_gb)} GB`),
    h("dt", t("hw.disk")), h("dd", t("hw.disk_value", { gb: num(m.free_disk_gb) }))),
  h("p", plan.can_train ? t("hw.choice", { size: t("hw.size." + plan.size), gb: num(plan.vram_target_gb), dims: t(plan.allow_3d ? "hw.dims3" : "hw.dims2") }) : t("hw.choice_cpu")),
  plan.notes.map((n) => note(n.includes("gpu") ? "warn" : "warn", t(n, { name: m.other_gpu }))));
}

function engineNote(running) {
  const e = app.state.engine;
  if (e.installed) {
    const s = e.status;
    if (s && s.cuda && !s.gpu_works) return note("warn", h("strong", t("engine.gpu_broken")), h("p", t("engine.gpu_broken_text")), h("p.small", s.gpu_error));
    return null;
  }
  if (running) return note("", h("strong", t("engine.installing")), h("p", t("engine.installing_text")));
  return note("", h("strong", t("engine.missing")), h("p", t("engine.missing_text")),
    h("div", button(t("engine.install"), async () => { await post("engine/install"); go("home"); }, "primary")));
}
