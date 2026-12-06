/* Site language (English | Ukrainian) and company-name language, shared by the dashboard and the Network Lab.
   - Site language translates the interface. Text is translated as it is rendered: each text node (and placeholder,
     aria-label, title) is looked up in window.I18N_UK with its numbers replaced by "#", then the numbers are put back.
   - Name language defaults to the site language; a second toggle shows names in the other language.
   Choices are remembered per browser (localStorage, best effort). */
(function () {
  const get = k => { try { return localStorage.getItem(k) } catch (e) { return null } };
  const set = (k, v) => { try { localStorage.setItem(k, v) } catch (e) {} };
  const S = { lang: get("cn.lang") === "uk" ? "uk" : "en", names: get("cn.names") || "auto" };
  const NUM = /\d+(?:[.,:]\d+)*/g;
  const norm = t => t.replace(NUM, "#");
  const orig = new WeakMap(), origAttr = new WeakMap();
  let dict = null, subs = [], wild = [];
  const reEsc = x => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  function load() {
    if (dict) return;
    const D = window.I18N_UK || { exact: {}, sub: [] };
    dict = new Map(); wild = [];
    for (const [k, v] of Object.entries(D.exact)) {
      if (k.includes("*")) wild.push({ re: new RegExp("^" + reEsc(k).replace(/\\\*/g, "(.+?)").replace(/#/g, "(\\d+(?:[.,:]\\d+)*)") + "$"), k, v });
      else dict.set(k, v);
    }
    subs = (D.sub || []).slice().sort((a, b) => b[0].length - a[0].length);
  }
  const SPLITS = [" · ", " → ", " ↔ ", " vs ", " minus ", ": ", ", ", " / "];
  function core(t, depth) {
    const nums = t.match(NUM) || [];
    let hit = dict.get(norm(t));
    if (hit != null) { let i = 0; return hit.replace(/#/g, () => nums[i++] ?? "#") }
    for (const w of wild) {
      const m = t.match(w.re); if (!m) continue;
      const slots = [...w.k.matchAll(/[#*]/g)].map(x => x[0]), caps = m.slice(1), nq = [], sq = [];
      slots.forEach((c, j) => (c === "#" ? nq : sq).push(caps[j]));
      let a = 0, b = 0; return w.v.replace(/[#*]/g, c => c === "#" ? (nq[a++] ?? "") : core(sq[b++] ?? "", depth + 1));
    }
    const pm = t.match(/^([·•●→↔(\-–]+\s*)(.+)$/) || t.match(/^(.+?)(\s*[·→↔)]+)$/);
    if (pm && depth < 6) { const head = /^[·•●→↔(\-–]/.test(t); const inner = head ? pm[2] : pm[1]; const tr2 = core(inner.trim(), depth + 1);
      if (tr2 !== inner.trim()) return head ? pm[1] + tr2 : tr2 + pm[2] }
    if (depth < 4) for (const sep of SPLITS) {
      if (!t.includes(sep)) continue;
      const parts = t.split(sep), out = parts.map(x => x.trim() ? core(x.trim(), depth + 1) : x);
      if (out.some((x, j) => parts[j].trim() && x !== parts[j].trim()))
        return parts.map((x, j) => x.trim() ? x.match(/^\s*/)[0] + out[j] + x.match(/\s*$/)[0] : x).join(sep);
    }
    let o = t, ch = false;
    for (const [en, uk] of subs) if (o.includes(en)) { o = o.split(en).join(uk); ch = true }
    return ch ? o : t;
  }
  function tr(text) {
    if (S.lang !== "uk" || !text || !/[A-Za-z]/.test(text)) return text;
    load();
    const lead = text.match(/^\s*/)[0], trail = text.match(/\s*$/)[0], c = text.trim(), out = core(c, 0);
    return out === c ? text : lead + out + trail;
  }
  function node(n) {
    if (n.nodeType === 3) {
      const p = n.parentNode; if (!p || /^(SCRIPT|STYLE)$/.test(p.nodeName) || p.closest && p.closest("[data-noi18n]")) return;
      const src = orig.has(n) && orig.get(n).out === n.nodeValue ? orig.get(n).src : n.nodeValue;
      const out = tr(src); orig.set(n, { src, out });
      if (out !== n.nodeValue) n.nodeValue = out;
    } else if (n.nodeType === 1) {
      if (n.closest && n.closest("[data-noi18n]")) return;
      for (const a of ["placeholder", "aria-label", "title"]) if (n.hasAttribute && n.hasAttribute(a)) {
        const m = origAttr.get(n) || {}; const cur = n.getAttribute(a);
        const src = m[a] && m[a].out === cur ? m[a].src : cur; const out = tr(src); m[a] = { src, out }; origAttr.set(n, m);
        if (out !== cur) n.setAttribute(a, out);
      }
      for (const c of n.childNodes) node(c);
    }
  }
  let busy = false;
  const obs = new MutationObserver(ms => {
    if (busy) return; busy = true;
    try { for (const m of ms) { if (m.type === "characterData") node(m.target); else if (m.type === "attributes") node(m.target); else m.addedNodes.forEach(node) } }
    finally { busy = false }
  });
  function run() { busy = true; try { node(document.body); document.title = tr(document.title) } finally { busy = false } }
  const nameLang = () => S.names === "auto" ? S.lang : S.names;
  window.I18N = {
    get lang() { return S.lang }, get nameLang() { return nameLang() }, t: tr,
    name: o => o ? (nameLang() === "uk" && o.name_uk ? o.name_uk : o.name) : "",
    person: (en, uk) => nameLang() === "uk" && uk ? uk : en,
    setLang(l) { S.lang = l; set("cn.lang", l); S.names = "auto"; set("cn.names", "auto"); document.documentElement.lang = l === "uk" ? "uk" : "en"; this.refresh() },
    setNames(l) { S.names = l === S.lang ? "auto" : l; set("cn.names", S.names); this.refresh() },
    refresh() { paint(); document.dispatchEvent(new Event("langchange")); run() },
    mount(el) { el.setAttribute("data-noi18n", ""); el.innerHTML = `<div class="lang-row"><span class="lang-l" data-k="site"></span><div class="lang-seg"><button data-l="en">EN</button><button data-l="uk">УКР</button></div></div>
      <div class="lang-row"><span class="lang-l" data-k="names"></span><div class="lang-seg"><button data-n="en">EN</button><button data-n="uk">УКР</button></div></div>`;
      el.querySelectorAll("[data-l]").forEach(b => b.onclick = () => this.setLang(b.dataset.l));
      el.querySelectorAll("[data-n]").forEach(b => b.onclick = () => this.setNames(b.dataset.n)); paint() }
  };
  function paint() {
    document.querySelectorAll("[data-noi18n] [data-l]").forEach(b => b.classList.toggle("on", b.dataset.l === S.lang));
    document.querySelectorAll("[data-noi18n] [data-n]").forEach(b => b.classList.toggle("on", b.dataset.n === nameLang()));
    document.querySelectorAll("[data-noi18n] [data-k=site]").forEach(s => s.textContent = S.lang === "uk" ? "Мова" : "Language");
    document.querySelectorAll("[data-noi18n] [data-k=names]").forEach(s => s.textContent = S.lang === "uk" ? "Назви компаній" : "Company names");
  }
  document.documentElement.lang = S.lang === "uk" ? "uk" : "en";
  const start = () => { obs.observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["placeholder", "aria-label", "title"] }); run(); paint() };
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
})();
