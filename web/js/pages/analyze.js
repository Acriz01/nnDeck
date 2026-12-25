import { api, attempt, button, confirm, del, dice, fill, h, modelTitle, note, num, pathField, post, seg, t, when } from "../core.js";
import { jobList } from "../jobs.js";
import { app } from "../main.js";

const ENDINGS = [".nii.gz", ".nii", ".mha", ".nrrd"];

export default async function analyze({ root, params, onJobs }) {
  const models = (await api("models")).filter((m) => m.folds_ready.length);
  const jobs = h("div"), list = h("div");
  root.append(h("div.head", h("div", h("h1", t("nav.analyze")), h("p", t("analyze.intro")))));
  if (!app.state.engine.installed) root.append(note("warn", t("engine.needed"), h("a", { href: "#/home" }, t("nav.home"))));
  root.append(h("div.split", models.length ? form(models, params) : h("div.empty", h("p", t("analyze.no_model")), h("div.row", h("a.button", { href: "#/train" }, t("home.train")), h("a.button", { href: "#/models" }, t("models.import")))),
    h("section", h("h2", t("analyze.done")), jobs, list)));
  await draw(list);
  let n = null;
  onJobs((all) => {
    const mine = all.filter((j) => j.kind === "analyze");
    jobList(jobs, mine.filter((j) => j.state !== "done").slice(0, 4), {});
    const done = mine.filter((j) => j.state === "done").length;
    if (n !== null && n !== done) attempt(() => draw(list));
    n = done;
  });
}

function form(models, params) {
  const wanted = models.find((m) => m.key === params.model) ?? models[0];
  const model = h("select", models.map((m) => h("option", { value: m.key, selected: m === wanted }, `${m.dataset_name}: ${modelTitle(m)} (Dice ${dice(m.dice)})`)));
  const accurate = h("input", { type: "checkbox", checked: true });
  const found = h("div.stack");
  let source = "", scan = null;
  const pick = async (p) => {
    source = p;
    scan = null;
    fill(found, h("p.muted", t("analyze.reading")));
    try {
      scan = await post("analyses/scan", { source });
    } catch (e) { return fill(found, note("bad", e.message)); }
    if (scan.images.length) return fill(found, note("", t("analyze.found_images", { n: scan.images.length })));
    if (!scan.dicom.length) { scan = null; return fill(found, note("bad", t("err.no_images"))); }
    // Scouts and reports are series too; only what looks like a real volume is ticked.
    fill(found, h("fieldset", h("legend", t("analyze.series")), scan.dicom.map((s) => h("label.check", h("input", { type: "checkbox", value: s.uid, checked: s.slices >= 10 }),
      h("span", `${s.modality} ${s.description || t("analyze.no_description")}`, h("span.muted.small", { style: "display:block" }, t("analyze.slices", { n: s.slices })))))));
  };
  return h("section", h("h2", t("analyze.new")), h("div.sheet", { style: "gap:18px" },
    h("label.field", t("analyze.model"), model),
    pathField(t("analyze.folder"), t("analyze.folder_hint"), "folder", pick),
    h("div", h("span.muted.small", t("analyze.or_file"), " "), pathFile(pick)), found,
    h("label.check", accurate, h("span", t("analyze.accurate"), h("span.muted.small", { style: "display:block" }, t("analyze.accurate_hint")))),
    note("", h("span.small", t("analyze.privacy"))),
    h("div.row.end", button(t("analyze.start"), async () => {
      if (!scan) throw new Error(t("analyze.choose_first"));
      const series = scan.dicom.length ? [...found.querySelectorAll("input:checked")].map((i) => i.value) : null;
      if (series && !series.length) throw new Error(t("analyze.choose_series"));
      await post("analyses", { model: model.value, source, series, accurate: accurate.checked });
    }, "primary", { disabled: !app.state.engine.installed }))));
}

function pathFile(pick) {
  return button(t("pick.file"), async () => {
    const { pickFile } = await import("../core.js");
    const p = await pickFile("NIfTI, MHA, NRRD", ENDINGS);
    if (p) await pick(p);
  }, "plain");
}

async function draw(box) {
  const all = await api("analyses");
  if (!all.length) return fill(box, h("p.muted", t("analyze.none")));
  fill(box, h("table", h("tbody", all.map((a) => h("tr",
    h("td", h("a", { href: `#/view?analysis=${a.id}` }, h("strong", a.title || a.model_name)), h("div.muted.small", when(a.created))),
    h("td.num.nowrap", t("cases_n", { n: num(a.cases) }), h("div.muted.small", t("analyze.lesions_n", { n: num(a.lesions) }))),
    h("td.act", button(t("delete"), () => confirm(t("analyze.delete"), t("analyze.delete_text"), t("delete"), async () => { await del(`analyses/${seg(a.id)}`); await draw(box); }), "plain danger")))))));
}
