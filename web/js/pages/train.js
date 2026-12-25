import { api, button, duration, fill, h, hours, note, num, post, seg, t } from "../core.js";
import { jobView, trainingChart } from "../jobs.js";
import { app, go, hardware } from "../main.js";

export default async function train({ root, params, onJobs }) {
  const [sets, networks, hw] = await Promise.all([api("datasets"), api("networks"), hardware()]);
  const own = sets.filter((d) => !d.read_only);
  const monitor = h("section");
  root.append(h("div.head", h("div", h("h1", t("nav.train")), h("p", t("train.intro")))));
  if (!app.state.engine.installed) root.append(note("warn", t("engine.needed"), h("a", { href: "#/home" }, t("nav.home"))));
  if (!own.length) {
    root.append(h("div.empty", h("p", t("train.no_data")), h("a.button", { href: "#/data" }, t("data.add"))));
  } else {
    const usable = networks.filter((n) => n.checked && (n.d2?.ok || n.d3?.ok));
    root.append(h("div.split", form(own, usable, hw, params), monitor));
  }

  let shown = "";
  onJobs(async (jobs) => {
    const j = jobs.find((x) => x.kind === "train" && ["running", "queued"].includes(x.state)) ?? jobs.find((x) => x.kind === "train");
    if (!j) return fill(monitor, h("h2", t("train.monitor")), h("p.muted", t("train.monitor_empty")));
    const sig = JSON.stringify([j.id, j.state, j.progress, j.stage, j.stopping, j.info]);
    if (sig === shown || monitor.querySelector("details[open]")) return;
    shown = sig;
    const full = await api(`jobs/${j.id}`);
    const net = full.info.network, plan = full.info.plan;
    fill(monitor, h("h2", t("train.monitor")), jobView(full),
      full.history.length > 0 && trainingChart(full.history, full.params.epochs),
      net && h("dl.facts", h("dt", t("train.network")), h("dd", net.name, " ", h("span.muted", t(net.custom ? "train.network_custom" : "train.network_builtin"))),
        h("dt", t("train.parameters")), h("dd", t("million", { n: num(net.parameters / 1e6, 1) })),
        plan && [h("dt", t("train.patch")), h("dd", plan.patch_size.join(" × "), ", ", t("train.batch", { n: net.batch_size })), h("dt", t("train.spacing")), h("dd", plan.spacing.map((v) => num(v, 2)).join(" × ") + " mm")],
        full.info.seconds_per_epoch && [h("dt", t("train.pace")), h("dd", t("train.pace_value", { time: duration(full.info.seconds_per_epoch) }))]));
  });
}

function form(own, networks, hw, params) {
  const { plan } = hw;
  const wanted = own.find((d) => d.key === params.dataset) ?? own[0];
  const v = { epochs: plan.can_train ? 250 : 5, folds: "one" };
  const dataset = h("select", { id: "dataset", onchange: () => check() }, own.map((d) => h("option", { value: d.key, selected: d === wanted }, `${d.name} (${t("cases_n", { n: d.cases })})`)));
  const name = h("input", { type: "text", maxlength: "80", placeholder: t("train.name_example") });
  const network = h("select", h("option", { value: "" }, t("train.network_default")), networks.map((n) => h("option", { value: n.slug }, `${n.name} (${n.class_name})`)));
  const dims = h("select", h("option", { value: "auto" }, t("train.dims_auto")), h("option", { value: "3d_fullres" }, "3D"), h("option", { value: "2d" }, "2D"));
  const warnings = h("div.stack"), timeBox = h("p"), choices = h("div.choices"), foldBox = h("div.choices");
  const names = { 5: "test", 100: "quick", 250: "standard", 1000: "full" };
  const redraw = () => {
    fill(choices, [5, 100, 250, 1000].map((e) => h("label", h("input", { type: "radio", name: "epochs", checked: e === v.epochs, disabled: !plan.can_train && e > 5, onchange: () => { v.epochs = e; redraw(); } }),
      h("span", t("train.level." + names[e])), h("span.side", t("train.epochs_n", { n: e })), h("span.muted", t(`train.level.${names[e]}_text`)))));
    fill(foldBox, ["one", "five"].map((f) => h("label", h("input", { type: "radio", name: "folds", checked: f === v.folds, onchange: () => { v.folds = f; redraw(); } }),
      h("span", t("train.folds." + f)), h("span"), h("span.muted", t(`train.folds.${f}_text`)))));
    timeBox.textContent = plan.can_train ? t("train.time", { time: hours(hw.hours[v.epochs][v.folds]) }) : "";
  };
  const check = () => {
    const d = own.find((x) => x.key === dataset.value);
    fill(warnings, d.cases < 5 && note("bad", t("err.too_few_cases", { count: d.cases, needed: 5 })), !plan.can_train && note("warn", t("train.no_gpu")));
  };
  network.addEventListener("change", () => {
    const n = networks.find((x) => x.slug === network.value);
    if (n && n.d2?.ok !== n.d3?.ok) dims.value = n.d3?.ok ? "3d_fullres" : "2d";
    if (!n) dims.value = "auto";
  });
  redraw();
  check();
  return h("section", h("h2", t("train.new")), h("div.sheet", { style: "gap:20px" },
    h("label.field", t("train.dataset"), dataset), warnings,
    h("fieldset", h("legend", t("train.how_long")), choices),
    h("fieldset", h("legend", t("train.how_often")), foldBox),
    h("details", h("summary", t("advanced")), h("div.stack", { style: "gap:14px" },
      h("label.field", t("train.network"), network, h("span.muted.small", t("train.network_hint"))),
      h("label.field", t("train.dims"), dims, h("span.muted.small", t("train.dims_hint"))),
      h("label.field", t("train.name"), name))),
    timeBox,
    h("div.row.end", button(t("train.start"), async () => {
      await post("train", { dataset: dataset.value, epochs: v.epochs, folds: v.folds === "five" ? [0, 1, 2, 3, 4] : [0], name: name.value.trim(), configuration: dims.value, custom_model: network.value });
      go(`train?dataset=${seg(dataset.value)}&n=${Date.now()}`);
    }, "primary", { disabled: !app.state.engine.installed }))));
}
