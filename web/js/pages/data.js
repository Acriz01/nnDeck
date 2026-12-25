import { api, attempt, button, confirm, del, dialog, fill, h, note, num, pathField, post, seg, t, toast } from "../core.js";
import { jobList } from "../jobs.js";
import { go } from "../main.js";

export default async function data({ root, onJobs }) {
  const list = h("div"), jobs = h("div");
  root.append(h("div.head", h("div", h("h1", t("nav.data")), h("p", t("data.intro"))), button(t("data.add"), addDialog, "primary")), jobs, list);
  await draw(list);
  let done = null;
  onJobs((all) => {
    const mine = all.filter((j) => j.kind === "import_dataset");
    jobList(jobs, mine.filter((j) => j.state !== "done").slice(0, 3), {});
    const n = mine.filter((j) => j.state === "done").length;
    if (done !== null && n !== done) attempt(() => draw(list));
    done = n;
  });
}

async function draw(box) {
  const all = await api("datasets");
  if (!all.length) return fill(box, h("div.empty", h("p", t("data.empty")), button(t("data.add"), addDialog, "primary")));
  fill(box, h("div.scroll", h("table", h("thead", h("tr", h("th", t("name")), h("th.num", t("data.cases")), h("th", t("data.channels")), h("th", t("data.classes")), h("th"))),
    h("tbody", all.map((d) => h("tr",
      h("td", h("strong", d.name), h("div.muted.small", d.folder, d.read_only && [" ", h("span.tag", t("linked", { name: d.source_name }))])),
      h("td.num", num(d.cases)), h("td", d.channels.join(", ") || "–"), h("td", Object.entries(d.labels).filter(([, v]) => v).map(([k]) => k).join(", ") || "–"),
      h("td.act", h("a", { href: `#/view?dataset=${seg(d.key)}` }, t("look")), " ",
        d.read_only ? button(t("data.copy"), () => copyDialog(d), "plain")
          : [button(t("nav.train"), () => go(`train?dataset=${seg(d.key)}`), "plain"),
            button(t("delete"), () => confirm(t("data.delete"), t("data.delete_text", { name: d.name }), t("delete"), async () => { await del(`datasets/${seg(d.key)}`); await draw(box); }), "plain danger")])))))));
}

// Training on a linked data set would write preprocessed files into it, so it is copied first.
function copyDialog(d) {
  dialog(t("data.copy"), h("p", t("data.copy_text", { name: d.name })), [{ label: t("cancel") }, { label: t("data.copy"), cls: "primary", fn: async () => {
    const link = (await api("state")).settings.linked_folders.find((x) => x.id === d.source);
    const sep = link.path.includes("\\") ? "\\" : "/";
    const base = /nnUNet_raw$/.test(link.path) ? link.path : link.path + sep + "nnUNet_raw";
    await post("datasets/import", { mode: "dataset", folder: base + sep + d.folder, name: d.name });
    toast(t("started"));
  } }]);
}

function addDialog() {
  const result = h("div.stack", { style: "gap:14px" });
  let mode = "pairs", scan = null, folder = "", images = "", labels = "";
  const body = h("div.stack", { style: "gap:14px" });
  const name = h("input", { type: "text", id: "ds-name", maxlength: "60" });
  const rescan = async () => {
    scan = null;
    fill(result);
    if (mode === "pairs" ? !(images && labels) : !folder) return;
    fill(result, h("p.muted", t("data.checking")));
    try {
      scan = await post("datasets/scan", mode === "pairs" ? { images, labels } : { folder });
    } catch (e) {
      return fill(result, note("bad", e.message));
    }
    if (!name.value) name.value = scan.name ?? "";
    fill(result, summary(scan), h("label.field", t("data.name"), name));
  };
  const fields = () => fill(body, mode === "pairs"
    ? [pathField(t("data.images_folder"), t("data.images_hint"), "folder", (p) => { images = p; return rescan(); }), pathField(t("data.labels_folder"), t("data.labels_hint"), "folder", (p) => { labels = p; return rescan(); })]
    : pathField(t("data.nnunet_folder"), t("data.nnunet_hint"), "folder", (p) => { folder = p; return rescan(); }));
  const choice = (value, key) => h("label", h("input", { type: "radio", name: "mode", value, checked: value === mode, onchange: () => { mode = value; fields(); rescan(); } }), h("span", t(key)), h("span"), h("span.muted", t(key + "_text")));
  fields();
  dialog(t("data.add"), h("div.stack", { style: "gap:16px" }, h("div.choices", choice("pairs", "data.mode_pairs"), choice("dataset", "data.mode_dataset")), body, result), [
    { label: t("cancel") },
    { label: t("data.import"), cls: "primary", fn: async () => {
      if (!scan) throw new Error(t("data.choose_first"));
      const b = { mode, name: name.value.trim() || t("nav.data") };
      if (mode === "dataset") b.folder = folder;
      else Object.assign(b, { images, labels, label_names: Object.fromEntries([...result.querySelectorAll("[data-label]")].map((i) => [i.dataset.label, i.value])),
        channel_names: [...result.querySelectorAll("[data-channel]")].map((i) => i.value.trim() || "image"), number_cases: result.querySelector("#number").checked });
      await post("datasets/import", b);
    } }]);
}

function summary(s) {
  const out = [note("", t("data.found", { n: s.cases }))];
  const skipped = (s.images_without_label?.length ?? 0) + (s.labels_without_image?.length ?? 0);
  if (skipped) out.push(note("warn", t("data.unmatched", { a: s.images_without_label.length, b: s.labels_without_image.length }), h("span.small", [...s.images_without_label, ...s.labels_without_image].slice(0, 5).join(", "))));
  if (s.cases < 5) out.push(note("warn", t("data.few")));
  if (s.mode !== "pairs") return out;
  out.push(h("fieldset", h("legend", t("data.what_images")), Array.from({ length: s.channels }, (_, i) => h("label.field", s.channels > 1 ? t("data.channel_n", { n: i + 1 }) : "",
    h("select", { "data-channel": i, "aria-label": t("data.what_images") }, ["CT", "MRI", "PET", "US", "XR", "image"].map((c) => h("option", { value: c, selected: c === s.kinds?.[i] }, t("channel." + c))))))),
  h("p.muted.small", t("data.ct_matters")),
  h("fieldset", h("legend", t("data.what_labels")), s.values.map((v) => h("label.field", h("span", t("data.label_n", { n: v })), h("input", { type: "text", "data-label": v, maxlength: "40", placeholder: t("data.label_example") })))),
  h("label.check", h("input", { type: "checkbox", id: "number", checked: true }), h("span", t("data.number"), h("span.muted.small", { style: "display:block" }, t("data.number_hint")))));
  return out;
}
