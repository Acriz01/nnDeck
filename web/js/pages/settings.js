import { api, attempt, button, canShowFolder, confirm, del, fill, h, LANGUAGES, language, note, pickFile, pickFolder, post, showFolder, t, toast } from "../core.js";
import { app, applySettings, refreshState } from "../main.js";

export default async function settings({ root }) {
  const s = app.state.settings;
  const save = async (changes, redraw = true) => { const n = await post("settings", changes); if (redraw) await applySettings(n); else { app.state.settings = n; toast(t("saved")); } };
  const segments = (options, value, onpick) => h("div.segments", Object.entries(options).map(([k, v]) => h("button", { type: "button", "aria-pressed": String(k === value), onclick: () => attempt(() => onpick(k)) }, v)));
  const block = (title, text, ...c) => h("section", h("h2", title), text && h("p.muted", { style: "max-width:72ch" }, text), ...c);
  const number = (key, value, step) => { const i = h("input", { type: "number", min: "0", step, value: String(value), style: "width:140px", onchange: () => attempt(() => save({ [key]: Math.max(0, Number(i.value) || 0) }, false)) }); return i; };

  const links = h("div"), plug = h("div"), access = h("div");
  root.append(h("div.head", h("div", h("h1", t("nav.settings")))),
    h("div.split", block(t("set.language"), "", segments(LANGUAGES, language, (k) => save({ language: k }))), block(t("set.theme"), "", segments({ light: t("set.light"), dark: t("set.dark") }, s.theme, (k) => save({ theme: k })))),
    block(t("set.workspace"), t("set.workspace_text"), h("div.path", h("div.value", app.state.workspace),
      canShowFolder() && button(t("set.show"), () => showFolder(app.state.workspace)),
      button(t("set.change"), async () => { const p = await pickFolder(); if (p) { await save({ workspace: p }, false); await refreshState(); app.hardware = null; location.reload(); } }))),
    block(t("set.links"), t("set.links_text"), links),
    block(t("set.lesions"), t("set.lesions_text"), h("div.row", { style: "gap:26px;align-items:start" },
      h("label.field", t("set.min_size"), number("lesion_min_mm3", s.lesion_min_mm3, "1"), h("span.muted.small", t("set.min_size_hint"))),
      h("label.field", t("set.merge"), number("lesion_merge_mm", s.lesion_merge_mm, "0.5"), h("span.muted.small", t("set.merge_hint"))))),
    block(t("set.plugins"), t("set.plugins_text"), plug),
    block(t("set.llm"), t("set.llm_text"), llm(s.llm, save)),
    block(t("set.api"), t("set.api_text"), access),
    block(t("set.about"), "", h("p", `nnDeck ${app.state.version}, MIT License`), h("p.muted", { style: "max-width:72ch" }, t("set.about_text"))));

  drawLinks(links);
  await Promise.all([drawPlugins(plug), drawAccess(access, s.external_api, save)]);
}

function drawLinks(box) {
  const all = app.state.settings.linked_folders;
  const again = async () => { await refreshState(); drawLinks(box); };
  fill(box, h("div.stack", all.map((l) => h("div.path", h("div.value", l.path), button(t("remove"), async () => { await del(`links/${l.id}`); await again(); }, "plain danger"))),
    h("div", button(t("set.add_link"), async () => { const p = await pickFolder(); if (p) { await post("links", { path: p }); await again(); toast(t("set.link_added")); } }))));
}

async function drawPlugins(box) {
  const all = await api("plugins");
  fill(box, h("div.stack", all.map((p) => h("div.job", h("div.row", h("label.check.grow", h("input", { type: "checkbox", checked: p.enabled, disabled: !p.compatible, onchange: (e) => attempt(async () => {
    const box_ = e.target;
    if (box_.checked && !p.bundled) {
      box_.checked = false;
      confirm(t("set.plugin_on"), t("set.plugin_warning", { name: p.name }), t("set.plugin_on"), async () => { await post(`plugins/${p.id}/on`); await drawPlugins(box); }, false);
    } else await post(`plugins/${p.id}/${box_.checked ? "on" : "off"}`);
  }) }), h("span", h("strong", p.name), " ", h("span.muted.small", p.version), h("span.muted", { style: "display:block" }, p.description))),
  !p.bundled && button(t("remove"), async () => { await del(`plugins/${p.id}`); await drawPlugins(box); }, "plain danger")), !p.compatible && note("warn", t("set.plugin_old")))),
  h("div.row", button(t("set.plugin_zip"), async () => { const p = await pickFile("nnDeck plugin", [".zip"]); if (p) { await post("plugins/install", { path: p }); await drawPlugins(box); } }),
    button(t("set.plugin_folder"), async () => { const p = await pickFolder(); if (p) { await post("plugins/install", { path: p }); await drawPlugins(box); } }, "plain"))));
}

function llm(s, save) {
  const on = h("input", { type: "checkbox", checked: s.enabled });
  const url = h("input", { type: "url", value: s.base_url }), model = h("input", { type: "text", value: s.model, placeholder: t("set.llm_model_auto") });
  const key = h("input", { type: "password", placeholder: s.has_key ? "••••••••" : t("set.llm_key_none"), autocomplete: "off" });
  const preset = (label, u) => button(label, () => { url.value = u; }, "plain");
  return h("div.sheet", { style: "max-width:720px" }, h("label.check", on, h("span", t("set.llm_on"))),
    h("label.field", t("set.llm_url"), url), h("div.row", preset("LM Studio", "http://127.0.0.1:1234/v1"), preset("Ollama", "http://127.0.0.1:11434/v1")),
    h("label.field", t("set.llm_model"), model), h("label.field", t("set.llm_key"), key),
    h("div.row.end", button(t("save"), () => save({ llm: { enabled: on.checked, base_url: url.value.trim(), model: model.value.trim(), api_key: key.value } }, false), "primary")));
}

async function drawAccess(box, s, save) {
  const on = h("input", { type: "checkbox", checked: s.enabled }), act = h("input", { type: "checkbox", checked: s.allow_actions });
  const details = h("div");
  const change = () => attempt(async () => { await save({ external_api: { enabled: on.checked, allow_actions: act.checked } }, false); await show(); });
  on.addEventListener("change", change);
  act.addEventListener("change", change);
  const show = async () => {
    if (!on.checked) return fill(details);
    const c = await api("settings/connection");
    const copy = (text) => button(t("copy"), async () => { await navigator.clipboard.writeText(text); toast(t("copied")); }, "plain");
    const mcp = JSON.stringify(c.mcp, null, 2);
    fill(details, h("div.stack", { style: "gap:16px" },
      h("div.stack", h("div.row", h("strong.grow", t("set.mcp")), copy(mcp)), h("p.muted.small", t("set.mcp_text")), h("pre", mcp)),
      h("div.stack", h("div.row", h("strong.grow", t("set.http")), copy(`curl -H "Authorization: Bearer ${c.token}" ${c.url}/tools`)), h("p.muted.small", t("set.http_text")), h("pre", `GET  ${c.url}/tools\nPOST ${c.url}/tools/list_models\nAuthorization: Bearer ${"•".repeat(12)}`),
        h("div", button(t("set.new_token"), async () => { await post("settings/token"); await show(); toast(t("set.token_renewed")); }, "plain")))));
  };
  fill(box, h("div.sheet", { style: "max-width:720px" }, h("label.check", on, h("span", t("set.api_on"))),
    h("label.check", act, h("span", t("set.api_act"), h("span.muted.small", { style: "display:block" }, t("set.api_act_hint")))), details));
  await show();
}
