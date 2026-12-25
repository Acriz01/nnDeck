import { api, fill, h, language, note, post, t } from "../core.js";
import { app } from "../main.js";

let talk = [];               // kept while the program is open, never written to disk

export default async function assistant({ root }) {
  root.append(h("div.head", h("div", h("h1", t("nav.assistant")), h("p", t("assistant.intro")))));
  const s = app.state.settings.llm;
  if (!s.enabled) {
    root.append(h("div.empty", h("p", t("assistant.off")), h("p", t("assistant.how")), h("a.button", { href: "#/settings" }, t("nav.settings"))));
    return;
  }
  const status = h("div"), messages = h("div.messages", { "aria-live": "polite" });
  const input = h("textarea", { rows: "2", placeholder: t("assistant.ask"), "aria-label": t("assistant.ask") });
  const send = h("button.primary", { type: "submit" }, t("assistant.send"));
  const draw = () => {
    fill(messages, talk.length ? talk.map((m) => h("div.msg." + m.role, m.content, m.used?.length > 0 && h("div.muted.small", t("assistant.looked", { what: [...new Set(m.used)].map((u) => t("tool." + u)).join(t("comma")) }))))
      : h("div.stack", h("p.muted", t("assistant.examples")), ["a", "b", "c"].map((k) => h("div", h("button", { type: "button", onclick: () => { input.value = t("assistant.example_" + k); input.focus(); } }, t("assistant.example_" + k))))));
    messages.scrollTop = 1e9;
  };
  const submit = async () => {
    const text = input.value.trim();
    if (!text || send.disabled) return;
    talk.push({ role: "user", content: text });
    input.value = "";
    send.disabled = true;
    draw();
    const wait = h("p.muted", t("assistant.thinking"));
    messages.append(wait);
    messages.scrollTop = 1e9;
    try {
      const r = await post("assistant/chat", { messages: talk.map(({ role, content }) => ({ role, content })), language });
      talk.push({ role: "assistant", content: r.content, used: r.used });
      draw();
    } catch (e) {
      talk.pop();
      input.value = text;
      draw();
      messages.append(note("bad", e.message));
    } finally { send.disabled = false; }
  };
  root.append(status, h("div.talk", messages, h("form", { onsubmit: (e) => { e.preventDefault(); submit(); } }, input, send)));
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); } });
  draw();
  try {
    const r = await api("assistant/models");
    fill(status, h("p.small.muted", t("assistant.connected", { model: s.model || r.models[0] || "?" })), !r.local && note("warn", t("assistant.remote")));
  } catch (e) { fill(status, note("bad", e.message)); }
}
