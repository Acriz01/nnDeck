import { api, attempt, button, confirm, del, dialog, dice, fill, h, modelTitle, note, num, pathField, percent, pickFolder, pickFile, post, seg, t, toast } from "../core.js";
import { jobList } from "../jobs.js";
import { go } from "../main.js";

export default async function models({ root, onJobs }) {
  const jobs = h("div"), trained = h("div"), networks = h("div");
  root.append(h("div.head", h("div", h("h1", t("nav.models")), h("p", t("models.intro"))), button(t("models.import"), importDialog)),
    jobs, trained,
    h("section", h("div.row", h("h2.grow", t("models.networks")), button(t("models.add_network"), networkDialog)), h("p.muted", { style: "max-width:70ch" }, t("models.networks_text")), networks));
  const redraw = () => Promise.all([drawTrained(trained), drawNetworks(networks, redraw)]);
  await redraw();
  let n = null;
  onJobs((all) => {
    const mine = all.filter((j) => ["import_model", "export_model", "check_model", "evaluate"].includes(j.kind));
    jobList(jobs, mine.filter((j) => ["running", "queued", "failed"].includes(j.state)).slice(0, 3), {});
    const done = mine.filter((j) => j.state === "done").length + all.filter((j) => j.kind === "train" && j.state === "done").length;
    if (n !== null && n !== done) attempt(redraw);
    n = done;
  });
}

const perLesion = (m) => !m.lesions ? "–" : m.lesions.map((l) => h("div", m.lesions.length > 1 && h("span.muted", l.name + " "), t("models.lesion_line", { hits: num(l.hits), all: num(l.annotated), fp: num(l.false_alarms_per_scan, 1) })));

async function drawTrained(box) {
  const all = await api("models");
  if (!all.length) return fill(box, h("div.empty", h("p", t("models.empty")), h("a.button", { href: "#/train" }, t("home.train"))));
  fill(box, h("div.scroll", h("table", h("thead", h("tr", h("th", t("model")), h("th", t("data_set")), h("th.num", "Dice"), h("th", t("models.per_lesion")), h("th.num", t("models.folds")), h("th"))),
    h("tbody", all.map((m) => h("tr",
      h("td", h("strong", modelTitle(m)), h("div.muted.small", m.epochs && t("train.epochs_n", { n: m.epochs }), m.parameters && `, ${t("million", { n: num(m.parameters / 1e6, 1) })}`, h("div", { style: "overflow-wrap:anywhere" }, m.trainer), m.read_only && h("span.tag", t("linked", { name: m.source_name })))),
      h("td", m.dataset_name), h("td.num", dice(m.dice)), h("td", perLesion(m)), h("td.num", `${m.folds_ready.length}/5`),
      h("td.act", h("a", { href: `#/view?model=${seg(m.key)}` }, t("look")), " ", m.folds_ready.length > 0 && button(t("nav.analyze"), () => go(`analyze?model=${seg(m.key)}`), "plain"),
        h("div", button(t("models.count"), async () => { await post(`models/${seg(m.key)}/lesions`); toast(t("started")); }, "plain"),
          m.folds_ready.length > 0 && button(t("models.export"), async () => { const p = await pickFolder(); if (p) { await post(`models/${seg(m.key)}/export`, { folder: p }); toast(t("started")); } }, "plain"),
          !m.read_only && button(t("delete"), () => confirm(t("models.delete"), t("models.delete_text", { name: modelTitle(m) }), t("delete"), async () => { await del(`models/${seg(m.key)}`); await drawTrained(box); }), "plain danger")))))))));
}

function importDialog() {
  let path = "";
  const name = h("input", { type: "text", maxlength: "80" });
  const trust = h("label.check", h("input", { type: "checkbox" }), h("span", t("models.trust"), h("span.muted.small", { style: "display:block" }, t("models.trust_hint"))));
  const field = pathField(t("models.zip"), t("models.zip_hint"), "file", (p) => { path = p; }, ["nnU-Net", [".zip"]]);
  dialog(t("models.import"), h("div.stack", { style: "gap:16px" }, field, button(t("models.folder_instead"), async () => { const p = await pickFolder(); if (p) { path = p; field.querySelector(".value").textContent = p; } }, "plain"),
    h("label.field", t("name"), name), trust), [{ label: t("cancel") }, { label: t("models.import"), cls: "primary", fn: async () => {
    if (!path) throw new Error(t("models.choose_first"));
    await post("models/import", { path, name: name.value.trim(), trust_code: trust.querySelector("input").checked });
  } }]);
}

function networkDialog() {
  let path = "", main = null;
  const files = h("div"), name = h("input", { type: "text", maxlength: "40", placeholder: "MyNet" });
  const chosen = async (p) => {
    path = p;
    const found = (await post("networks/files", { path })).files;
    if (!found.length) return fill(files, note("bad", t("err.model_not_python")));
    main = h("select", found.map((f) => h("option", { value: f }, f)));
    if (!name.value) name.value = p.split(/[\\/]/).pop().replace(/\.py$/, "").replace(/[^A-Za-z0-9]/g, "");
    fill(files, h("label.field", t("models.main_file"), main));
  };
  const field = pathField(t("models.code"), t("models.code_hint"), "file", chosen, ["Python", [".py"]]);
  dialog(t("models.add_network"), h("div.stack", { style: "gap:16px" }, field, button(t("models.folder_instead"), async () => { const p = await pickFolder(); if (p) { field.querySelector(".value").textContent = p; await chosen(p); } }, "plain"),
    files, h("label.field", t("name"), name, h("span.muted.small", t("models.ascii_name"))), note("warn", h("span.small", t("models.code_warning")))),
  [{ label: t("cancel") }, { label: t("models.check"), cls: "primary", fn: async () => {
    if (!path || !main) throw new Error(t("models.choose_first"));
    await post("networks", { path, file: main.value, name: name.value.trim() });
  } }]);
}

async function drawNetworks(box, redraw) {
  const all = await api("networks");
  const test = (r) => !r ? "–" : !r.ok ? h("span.muted", t("models.not_usable")) : h("span.good", t("models.usable"));
  fill(box, all.length === 0 ? h("p.muted", t("models.no_networks")) : all.map((n) => {
    const ok = n.d2?.ok ? n.d2 : n.d3?.ok ? n.d3 : null;
    const lr = h("input", { type: "number", step: "0.0001", min: "0.000001", max: "1", value: String(n.learning_rate), style: "width:130px", onchange: () => attempt(async () => { await post(`networks/${n.slug}`, { learning_rate: Number(lr.value) }); toast(t("saved")); }) });
    return h("div.job", h("div.row", h("strong.grow", n.name), button(t("delete"), () => confirm(t("models.delete_network"), t("models.delete_network_text"), t("delete"), async () => { await del(`networks/${n.slug}`); await redraw(); }), "plain danger")),
      n.checked && h("div.row", { style: "gap:24px;align-items:end" },
        h("label.field", t("models.class"), h("select", { style: "width:auto", onchange: (e) => attempt(() => post(`networks/${n.slug}`, { class_name: e.target.value })) }, n.classes.map((c) => h("option", { value: c, selected: c === n.class_name }, c)))),
        h("label.field", t("models.learning_rate"), lr),
        h("dl.facts", h("dt", "2D"), h("dd", test(n.d2)), h("dt", "3D"), h("dd", test(n.d3)), ok && [h("dt", t("train.parameters")), h("dd", t("million", { n: num(ok.parameters / 1e6, 2) }))])),
      n.checked && !ok && note("bad", t("models.nothing_works"), h("span.small", n.d2?.error)),
      ok?.already_activated && note("warn", h("strong", t("models.activated")), h("span", t("models.activated_text"))),
      ok && ok.parameters < 100000 && note("warn", t("models.tiny")));
  }));
}
