// How work in progress is shown, everywhere in the program.
import { api, button, confirm, del, dice, duration, errorText, fill, h, num, post, t, wedge, when } from "./core.js";

export function jobLine(j) {
  if (j.stopping) return t(j.kind === "train" ? "job.stopping_train" : "job.stopping");
  return t(j.stage, j.stage_values ?? {});
}

export function jobView(j, { details = true } = {}) {
  const active = ["running", "queued"].includes(j.state);
  const el = h("div.job");
  const actions = [];
  if (active) {
    actions.push(j.stopping
      ? button(t("job.kill"), () => confirm(t("job.kill"), t("job.kill_text"), t("job.kill"), () => post(`jobs/${j.id}/kill`)), "plain danger")
      : button(t("job.stop"), () => post(`jobs/${j.id}/stop`), "plain"));
  } else {
    if (["failed", "stopped", "interrupted"].includes(j.state) && j.kind !== "export_model") actions.push(button(t("job.resume"), () => post(`jobs/${j.id}/resume`), "plain"));
    if (j.state === "done" && j.kind === "analyze") actions.push(h("a", { href: `#/view?analysis=${j.result.analysis}` }, t("job.open")));
    if (j.state === "done" && j.kind === "train") actions.push(h("a", { href: `#/view?model=${encodeURIComponent(j.result.model)}` }, t("job.open")));
    actions.push(button(t("remove_entry"), async () => { await del(`jobs/${j.id}`); el.remove(); }, "plain"));
  }
  fill(el, h("div.row", h("div.grow", h("strong", t("job.kind." + j.kind)), " ", h("span.muted", j.title)), h("small.muted", when(j.created)), actions),
    active && wedge(j.progress),
    h("div.row.small", h("span.grow", { class: j.state === "failed" ? "bad" : "" }, active ? jobLine(j) : t("job.state." + j.state)),
      j.state === "running" && j.info.eta_seconds != null && h("span.muted", t("job.left", { time: duration(j.info.eta_seconds) }))),
    j.error && h("div.note.bad", { style: "white-space:pre-wrap" }, errorText(j.error)),
    details && logBox(j));
  return el;
}

function logBox(j) {
  const pre = h("pre", "…");
  const d = h("details", { ontoggle: async () => { if (d.open) { pre.textContent = (await api(`jobs/${j.id}`)).log.join("\n") || "–"; pre.scrollTop = 1e9; } } },
    h("summary.small", t("job.log")), pre);
  return d;
}

// Redrawing would close an opened log, so a list only changes when its content did.
export function jobList(box, jobs, options) {
  const sig = JSON.stringify(jobs.map((j) => [j.id, j.state, j.progress, j.stage, j.stage_values, j.stopping, j.info.eta_seconds]));
  if (box.dataset.sig === sig) return;
  if (box.querySelector("details[open]") && box.dataset.ids === jobs.map((j) => j.id + j.state).join()) return;
  box.dataset.sig = sig;
  box.dataset.ids = jobs.map((j) => j.id + j.state).join();
  fill(box, jobs.map((j) => jobView(j, options)));
}

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };

// Overlap with the annotation during training, one line per fold. A single, easily read measure;
// the loss values are in the log for those who want them.
export function trainingChart(history, epochs) {
  const W = 640, H = 200, L = 40, B = 24, T = 10;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": t("train.chart") });
  const x = (e) => L + (e / Math.max(1, epochs)) * (W - L - 8), y = (v) => T + (1 - v) * (H - T - B);
  for (const v of [0, 0.5, 1]) {
    svg.append(s("line", { x1: L, x2: W - 8, y1: y(v), y2: y(v), class: "axis" }), s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, num(v, 1)));
  }
  svg.append(s("text", { x: L, y: H - 5 }, "0"), s("text", { x: W - 8, y: H - 5, "text-anchor": "end" }, t("train.epochs_n", { n: epochs })));
  const folds = {};
  for (const p of history) (folds[p.fold] ??= new Map()).set(p.epoch, p);
  const list = Object.values(folds);
  list.forEach((points, i) => {
    const row = [...points.values()].filter((p) => p.dice_smooth !== null).sort((a, b) => a.epoch - b.epoch);
    svg.append(s("polyline", { points: row.map((p) => `${x(p.epoch)},${y(Math.max(0, Math.min(1, p.dice_smooth)))}`).join(" "), fill: "none", stroke: "var(--model)", "stroke-width": i === list.length - 1 ? 2.5 : 1.2, "stroke-opacity": i === list.length - 1 ? 1 : 0.45, "stroke-linejoin": "round" }));
    const last = row.at(-1);
    if (last && i === list.length - 1) svg.append(s("circle", { cx: x(last.epoch), cy: y(last.dice_smooth), r: 4, fill: "var(--model)" }));
  });
  const last = history.at(-1);
  return h("div.stack", h("div.row", h("strong.grow", t("train.chart")), last && h("span", dice(last.dice_smooth))), svg, h("p.muted.small", t("train.chart_hint")));
}
