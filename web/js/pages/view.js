// The viewer: images with the expert's annotation and up to two models on top.
import { api, attempt, button, dice, fill, h, modelTitle, note, num, percent, saveText, seg, t } from "../core.js";
import { go } from "../main.js";

const WINDOWS = { auto: null, lung: [-1350, 150], soft: [-160, 240], bone: [-450, 1050], brain: [0, 80], liver: [-45, 145] };
const SLICES = { multi: 3, axial: 0, coronal: 1, sagittal: 2, render: 4 };
const RED = [[224, 72, 54], [255, 146, 120], [176, 38, 70], [240, 110, 160]];
const BLUE = [[58, 142, 240], [120, 200, 255], [52, 92, 214], [80, 210, 210]];
const AMBER = [[232, 160, 40], [250, 214, 110], [200, 112, 20], [214, 190, 70]];
const MANY = [[58, 142, 240], [232, 160, 40], [66, 178, 128], [190, 110, 220], [224, 72, 54], [80, 205, 215], [240, 130, 170], [160, 180, 70]];

export default async function view(ctx) {
  const { root, params } = ctx;
  if (!params.analysis && !params.model && !params.dataset) return chooser(root);
  const viewer = h("div.viewer");
  root.replaceWith(viewer);
  const source = params.analysis ? await fromAnalysis(params.analysis) : await fromDataset(params);
  return new Viewer(viewer, source, ctx);
}

async function chooser(root) {
  const [sets, analyses, models] = await Promise.all([api("datasets"), api("analyses"), api("models")]);
  root.append(h("div.head", h("div", h("h1", t("nav.view")), h("p", t("view.intro")))));
  if (!sets.length && !analyses.length) return root.append(h("div.empty", h("p", t("view.nothing")), h("div.row", h("a.button", { href: "#/data" }, t("data.add")), h("a.button", { href: "#/settings" }, t("set.add_link")))));
  root.append(h("div.split",
    h("section", h("h2", t("view.sets")), sets.length ? h("table", h("tbody", sets.map((d) => h("tr", h("td", h("a", { href: `#/view?dataset=${seg(d.key)}` }, h("strong", d.name)), h("div.muted.small", d.folder, d.read_only && [" ", h("span.tag", t("linked", { name: d.source_name }))])),
      h("td.num.nowrap", t("cases_n", { n: num(d.cases) }), h("div.muted.small", t("view.models_n", { n: models.filter((m) => m.dataset_folder === d.folder).length }))))))) : h("p.muted", t("data.empty"))),
    h("section", h("h2", t("view.analyses")), analyses.length ? h("table", h("tbody", analyses.map((a) => h("tr", h("td", h("a", { href: `#/view?analysis=${a.id}` }, h("strong", a.title))), h("td.num.nowrap", t("cases_n", { n: num(a.cases) })))))) : h("p.muted", t("analyze.none")))));
}

// ---- both kinds of source look the same to the viewer
async function fromAnalysis(id) {
  const a = await api("analyses/" + id);
  const labels = Object.entries(a.labels).filter(([, v]) => v);
  return {
    kind: "analysis", title: a.title, labels, ct: /ct/i.test(a.channels?.[0] ?? ""), analysis: a,
    cases: a.cases.map((c) => ({ case: c.case, error: c.error, sub: c.error ? t(c.error) : t("analyze.lesions_n", { n: c.lesions.length }) })),
    layers: async (c) => c.error ? [] : [{ name: t("view.model"), url: `volume/analysis/${id}/${c.case}/seg.nii.gz`, colors: labels.length > 1 ? MANY : BLUE, regions: async () => a.cases.find((x) => x.case === c.case).lesions, volumes: a.cases.find((x) => x.case === c.case).volume_ml }],
    image: (c) => `volume/analysis/${id}/${c.case}/0.nii.gz`,
  };
}

async function fromDataset(params) {
  const sets = await api("datasets");
  const all = await api("models");
  const wanted = all.find((m) => m.key === params.model);
  const folder = params.model?.split("~")[1];
  const d = params.dataset ? sets.find((x) => x.key === params.dataset) : sets.find((x) => x.key === params.model.split("~").slice(0, 2).join("~")) ?? sets.find((x) => x.folder === folder);
  if (!d) throw new Error(t("view.no_images"));
  const cases = await api(`datasets/${seg(d.key)}/cases`);
  const labels = Object.entries(d.labels).filter(([, v]) => v);
  return {
    kind: "dataset", title: d.name, labels, ct: /ct/i.test(d.channels[0] ?? ""), lung: /lung|肺/i.test(d.name + d.folder),
    models: all.filter((m) => m.dataset_folder === d.folder && m.folds_checked.length), chosen: [wanted?.key ?? "", params.b ?? ""],
    cases: cases.map((c) => ({ ...c, sub: c.part === "test" ? t("view.test") : "" })), dataset: d,
    image: (c) => `volume/dataset/${seg(d.key)}/${seg(c.case)}/0.nii.gz`,
  };
}

class Viewer {
  constructor(el, source, ctx) {
    this.s = source;
    this.scores = [{}, {}];
    this.sort = "case";
    this.case = null;
    this.shown = [true, true, true];
    this.outline = false;
    this.window = source.ct ? (source.lung ? "lung" : "auto") : "auto";
    this.build(el);
    ctx.setLeave(() => { this.gone = true; removeEventListener("keydown", this.keys); this.nv?.gl?.getExtension("WEBGL_lose_context")?.loseContext(); });
    this.ready = attempt(() => this.start(ctx.params.case));
  }

  build(el) {
    const s = this.s;
    const segments = (options, value, fn) => { const box = h("div.segments"); for (const k of options) box.append(h("button", { type: "button", "aria-pressed": String(k === value), onclick: (e) => { for (const b of box.children) b.setAttribute("aria-pressed", String(b === e.currentTarget)); fn(k); } }, t("view.slice." + k))); return box; };
    const title = (m) => { const same = s.models.filter((x) => modelTitle(x) === modelTitle(m) && x.epochs === m.epochs).length > 1; return `${modelTitle(m)}${m.epochs ? ", " + t("train.epochs_n", { n: m.epochs }) : ""}${same ? ", " + (m.trainer.replace(/nnUNetTrainer_?/, "") || t("view.default")) : ""} (${dice(m.dice)})`; };
    const modelSelect = (i) => h("label", h("span.swatch", { style: `background:rgb(${(i ? AMBER : BLUE)[0]})` }), h("select", { "aria-label": t("model") + " " + "AB"[i], onchange: (e) => attempt(async () => { s.chosen[i] = e.target.value; await this.loadScores(); this.drawCases(); if (this.case) await this.open(this.case); }) },
      h("option", { value: "" }, t(i ? "view.no_second" : "view.no_model")), s.models.map((m) => h("option", { value: m.key, selected: m.key === s.chosen[i] }, title(m)))));
    this.bar = h("div.bar", h("strong.clip", { style: "max-width:170px;font-size:17px" }, s.title),
      s.models?.length > 0 && [modelSelect(0), s.models.length > 1 && modelSelect(1)],
      segments(Object.keys(SLICES), "multi", (k) => { this.slice = k; this.nv.setSliceType(SLICES[k]); this.refresh({ layers: false }); }),
      s.ct && h("label", t("view.window"), h("select", { onchange: (e) => { this.window = e.target.value; this.refresh({ layers: false }); } }, Object.keys(WINDOWS).map((w) => h("option", { value: w, selected: w === this.window }, t("view.window." + w))))),
      h("label", h("input", { type: "checkbox", style: "margin:0", onchange: (e) => { this.outline = e.target.checked; this.refresh({ image: false }); } }), t("view.outline")),
      h("label", t("view.opacity"), h("input", { type: "range", min: "0", max: "1", step: "0.05", value: "0.5", style: "width:90px", oninput: (e) => { this.opacity = Number(e.target.value); this.refresh({ image: false }); } })),
      h("span.grow"), button(t("view.save"), () => this.saveImage(), "plain"),
      s.kind === "analysis" && button(t("view.table"), async () => { const r = await fetch(`/api/analyses/${s.analysis.id}/findings.csv`); await saveText(`findings_${s.analysis.id}.csv`, "\ufeff" + (await r.text())); }, "plain"));
    this.opacity = 0.5;
    this.left = h("aside.side", { "aria-label": t("view.cases") });
    this.right = h("aside.side", { "aria-label": t("view.findings") });
    this.canvas = h("canvas", { tabindex: "0", "aria-label": t("view.canvas") });
    this.over = h("div.over");
    this.read = h("div.read");
    el.append(this.bar, this.left, h("div.film", this.canvas, this.read, this.over), this.right);
    this.keys = (e) => {
      if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || !this.case) return;
      const step = { ArrowUp: 1, ArrowDown: -1, PageUp: 10, PageDown: -10 }[e.key];
      if (step) { e.preventDefault(); this.nv.moveCrosshairInVox(...(this.slice === "coronal" ? [0, step, 0] : this.slice === "sagittal" ? [step, 0, 0] : [0, 0, step])); }
    };
    addEventListener("keydown", this.keys);
  }

  message(...c) {
    this.over.hidden = !c.length;
    this.over.style.display = c.length ? "" : "none";
    fill(this.over, ...c);
  }

  async start(first) {
    this.message(h("p", t("view.loading")));
    const { Niivue } = await import("../../vendor/niivue.min.js");
    this.nv = new Niivue({ backColor: [0, 0, 0, 1], crosshairColor: [1, 1, 1, 0.45], crosshairWidth: 0.25, crosshairWidthUnit: "percent", show3Dcrosshair: true, isColorbar: false, fontMinPx: 19, fontColor: [0.86, 0.92, 0.95, 1], multiplanarShowRender: 0, isRadiologicalConvention: true, dragAndDropEnabled: false, loadingText: "", logLevel: "error" });
    try {
      await this.nv.attachToCanvas(this.canvas);
      if (!this.nv.gl) throw new Error();
    } catch {
      return this.message(h("p", t("view.no_webgl")));
    }
    // Radiological convention: the patient's right is on the left of the screen, as on a light box.
    this.nv.setRadiologicalConvention(true);
    this.nv.setInterpolation(false);
    this.nv.onLocationChange = (p) => { const v = p.values?.[0]; if (v) this.read.textContent = `${t("view.value")} ${num(v.value, Number.isInteger(v.value) ? 0 : 1)}${this.s.ct ? " HU" : ""}   ${p.mm ? Array.from(p.mm).slice(0, 3).map((x) => num(x, 0)).join(", ") + " mm" : ""}`; };
    await this.loadScores();
    this.drawCases();
    const c = this.s.cases.find((x) => x.case === first) ?? this.order()[0];
    if (!c) return this.message(h("p", t("view.no_cases")));
    await this.open(c);
  }

  async loadScores() {
    if (!this.s.models) return;
    this.scores = await Promise.all(this.s.chosen.map((k) => (k ? api(`models/${seg(k)}/cases`) : {})));
    // With a model chosen, the weakest cases are what people come to look at.
    if (this.sort === "case" && this.s.chosen[0]) this.sort = "low";
    if (!this.s.chosen[0] && !this.s.chosen[1]) this.sort = "case";
  }

  order() {
    const v = (c, i) => this.scores[i][c.case]?.dice ?? 9;
    const list = [...this.s.cases];
    const active = this.s.chosen?.some(Boolean);
    if (active) list.sort((a, b) => Boolean(this.scores[0][b.case] || this.scores[1][b.case]) - Boolean(this.scores[0][a.case] || this.scores[1][a.case]));
    if (this.sort === "low") list.sort((a, b) => v(a, 0) - v(b, 0));
    if (this.sort === "diff") list.sort((a, b) => Math.abs((v(b, 1) % 9) - (v(b, 0) % 9)) - Math.abs((v(a, 1) % 9) - (v(a, 0) % 9)));
    return list;
  }

  drawCases() {
    const why = (r) => { const zero = r && Object.values(r.labels).find((x) => x.why); return zero && t("view.why." + zero.why); };
    const [a, b] = this.scores, both = this.s.chosen?.[0] && this.s.chosen?.[1];
    fill(this.left, h("h2", t("view.cases")),
      this.s.chosen?.[0] && h("label.field.small", t("view.sort"), h("select", { onchange: (e) => { this.sort = e.target.value; this.drawCases(); } }, ["low", ...(both ? ["diff"] : []), "case"].map((k) => h("option", { value: k, selected: k === this.sort }, t("view.sort." + k))))),
      h("div.list", this.order().map((c) => {
        const x = a[c.case], y = b[c.case], reason = why(x) ?? why(y);
        return h("button", { type: "button", "aria-pressed": String(c.case === this.case?.case), onclick: () => attempt(() => this.open(c)) }, h("span.clip", c.case),
          h("span.nowrap", x && h("span", { class: x.dice === 0 ? "bad" : "" }, dice(x.dice)), y && [" / ", h("span", { class: y.dice === 0 ? "bad" : "" }, dice(y.dice))]),
          (reason || c.sub) && h("small", { class: reason ? "bad" : "" }, reason ?? c.sub));
      })));
  }

  async layersFor(c) {
    if (this.s.layers) return this.s.layers(c);
    const d = this.s.dataset, out = [];
    if (c.labelled) out.push({ name: t("view.expert"), url: `volume/dataset/${seg(d.key)}/${seg(c.case)}/label.nii.gz`, colors: RED, regions: () => api(`regions/dataset/${seg(d.key)}/${seg(c.case)}`) });
    this.s.chosen.forEach((k, i) => {
      if (k && this.scores[i][c.case]) out.push({ name: `${t("model")} ${"AB"[i]}`, url: `volume/model/${seg(k)}/${seg(c.case)}/pred.nii.gz`, colors: i ? AMBER : BLUE, regions: () => api(`regions/model/${seg(k)}/${seg(c.case)}`), score: this.scores[i][c.case] });
    });
    return out;
  }

  async open(c) {
    this.case = c;
    const turn = (this.turn = (this.turn ?? 0) + 1);
    this.drawCases();
    this.left.querySelector("[aria-pressed=true]")?.scrollIntoView({ block: "nearest" });
    fill(this.right, h("h2", c.case));
    if (c.error) return this.message(h("p", t(c.error)));
    this.message(h("p", t("view.loading_case", { name: c.case })));
    const layers = await this.layersFor(c);
    const same = this.loaded === c.case && this.s.kind === "dataset";
    const base = { url: "/api/" + this.s.image(c), name: "image.nii.gz", colormap: "gray" };
    // The library uploads everything again for each volume it adds. Hold that back and do it once, in refresh().
    this.nv.updateGLVolume = () => {};
    try {
      if (same) {
        while (this.nv.volumes.length > 1) this.nv.removeVolume(this.nv.volumes.at(-1));
        for (const [i, l] of layers.entries()) await this.nv.addVolumeFromUrl({ url: "/api/" + l.url, name: `layer${i}.nii.gz`, opacity: this.opacity });
      } else {
        this.loaded = null;
        await this.nv.loadVolumes([base, ...layers.map((l, i) => ({ url: "/api/" + l.url, name: `layer${i}.nii.gz`, opacity: this.opacity }))]);
      }
    } catch (e) {
      console.error(e);
      if (turn === this.turn && !this.gone) this.message(h("p", t("view.load_failed")));
      return;
    } finally {
      if (turn === this.turn) delete this.nv.updateGLVolume;
    }
    if (turn !== this.turn || this.gone) return;
    this.loaded = c.case;
    this.layers = layers;
    layers.forEach((l, i) => {
      const v = this.nv.volumes[i + 1];
      v.setColormapLabel(this.colormap(l.colors));
      v.hdr.intent_code = 1002;              // "this is a label map": switches the outline drawing on
    });
    if (!same) this.auto = [this.nv.volumes[0].cal_min, this.nv.volumes[0].cal_max];
    this.refresh({ image: !same });
    this.message();
    await this.drawFindings(c, layers, turn, !same);
  }

  colormap(colors) {
    const R = [0], G = [0], B = [0], A = [0], I = [0], labels = [""];
    this.s.labels.forEach(([name, value], i) => { const c = colors[i % colors.length]; R.push(c[0]); G.push(c[1]); B.push(c[2]); A.push(255); I.push(value); labels.push(""); });
    return { R, G, B, A, I, labels };
  }

  // Every setter of the viewer library uploads all volumes again, 250 MB and more for a large CT.
  // Here all settings are written first, and then only what changed is uploaded.
  refresh({ image = true, layers = true } = {}) {
    const [base, ...rest] = this.nv?.volumes ?? [];
    if (!base) return;
    rest.forEach((v, i) => (v.opacity = this.shown[i] ? (this.outline ? 0.02 : this.opacity) : 0));
    this.nv.opts.atlasOutline = this.outline ? 1 : 0;
    // In 3D the outer tissue would hide everything, so CT shows bone and lesions there.
    const [low, high] = this.slice === "render" && this.s.ct ? [150, 1200] : WINDOWS[this.window] ?? this.auto;
    const changed = low !== base.cal_min || high !== base.cal_max;
    [base.cal_min, base.cal_max] = [low, high];
    if (image && layers) return this.nv.updateGLVolume();
    if (image && changed) this.nv.refreshLayers(base, 0);
    if (layers) rest.forEach((v, i) => this.nv.refreshLayers(v, i + 1));
    this.nv.drawScene();
  }

  jump(r, zoom = true) {
    this.nv.scene.crosshairPos = this.nv.mm2frac(r.point_mm);
    // Show about four times the lesion's size, but never less than 8 cm of context.
    const { dims, pixDims } = this.nv.volumes[0].hdr;
    const field = Math.max(dims[1] * pixDims[1], dims[2] * pixDims[2]);
    const z = zoom ? Math.max(1, Math.min(6, field / Math.max(80, r.longest_mm * 4))) : 1;
    this.nv.setPan2Dxyzmm([...r.point_mm.map((x) => x * (1 - z)), z]);
    this.nv.createOnLocationChange();
    this.nv.drawScene();
  }

  async drawFindings(c, layers, turn, move) {
    const box = h("div.stack", { style: "gap:18px" });
    fill(this.right, h("h2", c.case), box);
    if (!layers.length) return put_(box, h("p.muted", t("view.no_layers")));
    let first = null;
    const groups = layers.map((l, i) => {
      const list = h("div", h("p.muted.small", t("view.measuring")));
      put_(box, h("section", h("label.check", h("input", { type: "checkbox", checked: this.shown[i], onchange: (e) => { this.shown[i] = e.target.checked; this.refresh({ image: false }); } }),
        h("span", h("span.swatch", { style: `background:rgb(${l.colors[0]})` }), h("strong", l.name), l.score && ` Dice ${dice(l.score.dice)}`)),
        l.score && this.s.labels.length > 1 && h("dl.facts.small", this.s.labels.map(([name, v]) => l.score.labels[v] && [h("dt", name), h("dd", dice(l.score.labels[v].dice), " ", l.score.labels[v].why && h("span.bad", t("view.why." + l.score.labels[v].why)))])),
        l.volumes && h("dl.facts.small", Object.entries(l.volumes).map(([k, v]) => [h("dt", k), h("dd", `${num(v, 1)} ml`)])), list));
      return { l, list };
    });
    put_(box, h("div", button(t("view.whole"), () => { this.nv.setPan2Dxyzmm([0, 0, 0, 1]); }, "plain")), this.s.kind === "analysis" && note("warn", h("span.small", t("view.research"))));
    for (const { l, list } of groups) {
      let regions;
      try { regions = await l.regions(); } catch (e) { fill(list, note("bad", e.message)); continue; }
      if (turn !== this.turn || this.gone) return;
      if (!first && regions.length) {
        first = regions.reduce((a, b) => (b.volume_mm3 > a.volume_mm3 ? b : a));
        if (move) this.jump(first, first.longest_mm < 60);
      }
      const names = Object.fromEntries(this.s.labels.map(([n, v]) => [v, n]));
      fill(list, regions.length === 0 ? h("p.muted.small", t("view.no_regions")) : h("div.list", regions.slice(0, 100).map((r) => h("button", { type: "button", onclick: () => this.jump(r) },
        h("span", this.s.labels.length > 1 && l.colors === MANY && h("span.swatch", { style: `background:rgb(${MANY[this.s.labels.findIndex(([, v]) => v === r.label) % MANY.length]})` }), `${r.number}. ${names[r.label] ?? r.label}`), h("span", `${num(r.longest_mm, 1)} mm`),
        h("small", t("view.region", { ml: r.volume_mm3 < 1000 ? `${num(r.volume_mm3)} mm³` : `${num(r.volume_mm3 / 1000, 1)} ml` }), r.confidence != null && `${t("comma")}${t("view.sure", { p: percent(r.confidence) })}`,
          Object.entries(r.extra ?? {}).map(([k, v]) => `${t("comma")}${k} ${typeof v === "number" ? num(v, 2) : v}`))))), regions.length > 100 && h("p.muted.small", t("view.more", { n: regions.length - 100 })));
    }
  }

  saveImage() {
    this.nv.drawScene();
    return new Promise((done) => this.canvas.toBlob((b) => { const a = h("a", { href: URL.createObjectURL(b), download: `${this.case?.case ?? "image"}.png` }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); done(); }));
  }
}

const put_ = (el, ...c) => { for (const x of c.flat(Infinity)) if (x) el.append(x); return el; };
