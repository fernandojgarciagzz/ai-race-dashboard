/*
 * Draws the six charts from the JSON snapshots in ./data.
 * No numbers are computed here beyond formatting: every figure and headline
 * comes from pipeline/build.py, so the page can't disagree with the data.
 */

const DATA = {};
const FILES = ["meta", "frontier", "leaderboard", "gap", "price", "usage", "chips"];

// ── Helpers ──────────────────────────────────────────────────────────────────
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const $ = (sel) => document.querySelector(sel);
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;
const money = (v) => (v < 1 ? `$${v.toFixed(2)}` : `$${v.toFixed(v < 10 ? 2 : 0)}`);
const isNarrow = () => window.innerWidth < 640;

// Date axis that always ends on the current month, so the chart reads as up to date
// (Plotly's automatic ticks stop at the last half-year, e.g. "Jul 2026" in December).
// Regular ticks every 6 months (12 on phones); a tick too close to today is dropped
// so the labels never collide.
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function dateAxis(start, end) {
  const s = new Date(`${start}T00:00:00Z`), e = new Date(`${end}T00:00:00Z`);
  const step = isNarrow() ? 12 : 6;
  const fmt = (d) => (isNarrow() ? `${d.getUTCFullYear()}` : `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`);
  const vals = [], text = [];
  const t = new Date(Date.UTC(s.getUTCFullYear(), Math.ceil(s.getUTCMonth() / step) * step, 1));
  while (t <= e) {
    if ((e - t) / 864e5 > (isNarrow() ? 150 : 75)) { vals.push(t.toISOString().slice(0, 10)); text.push(fmt(t)); }
    t.setUTCMonth(t.getUTCMonth() + step);
  }
  vals.push(end);
  text.push(isNarrow() ? `Now` : `<b>${MONTHS[e.getUTCMonth()]} ${e.getUTCFullYear()}</b>`);
  const pad = new Date(e.getTime() + 20 * 864e5).toISOString().slice(0, 10); // room for the last marker
  return { type: "date", range: [start, pad], tickvals: vals, ticktext: text, showgrid: false };
}

const LAB_VAR = { Anthropic: "--anthropic", Google: "--google", OpenAI: "--openai" };
const labColor = (org) => (LAB_VAR[org] ? css(LAB_VAR[org]) : css("--neutral-mark"));

const CONFIG = { displayModeBar: false, responsive: true, scrollZoom: false, doubleClick: false };

function baseLayout(extra = {}) {
  const axis = {
    gridcolor: css("--grid"), linecolor: css("--axis"), zeroline: false,
    fixedrange: true, ticks: "", tickfont: { size: 11, color: css("--ink-2") },
    title: { font: { size: 12, color: css("--ink-2") }, standoff: 10 }, automargin: true,
  };
  return {
    paper_bgcolor: css("--surface"),
    plot_bgcolor: css("--surface"),
    font: { family: css("--sans"), size: 12, color: css("--ink-2") },
    margin: { l: 56, r: 24, t: 36, b: 44 },
    hovermode: "closest",
    hoverlabel: {
      bgcolor: css("--surface"), bordercolor: css("--axis"),
      font: { family: css("--sans"), size: 13, color: css("--ink") }, align: "left",
    },
    legend: {
      orientation: "h", x: 0, y: 1.02, yanchor: "bottom",
      font: { size: 12, color: css("--ink-2") }, itemclick: false, itemdoubleclick: false,
    },
    dragmode: false,
    xaxis: { ...axis },
    yaxis: { ...axis },
    ...extra,
  };
}

function merge(layout, overrides) {
  for (const [k, v] of Object.entries(overrides)) {
    layout[k] = v && typeof v === "object" && !Array.isArray(v) && layout[k] && typeof layout[k] === "object"
      ? { ...layout[k], ...v } : v;
  }
  return layout;
}

function label(x, y, text, opts = {}) {
  return {
    x, y, text, showarrow: false, xanchor: "left", yanchor: "middle", xshift: 8,
    font: { size: 12, color: css("--ink"), family: css("--sans") }, ...opts,
  };
}

function table(target, columns, rows) {
  const el = document.querySelector(`[data-table="${target}"]`);
  if (!el) return;
  const head = columns.map((c) => `<th>${c.label}</th>`).join("");
  const body = rows.map((r) => `<tr>${columns.map((c) =>
    `<td class="${c.num ? "n" : ""}">${c.fmt ? c.fmt(r[c.key], r) : r[c.key]}</td>`).join("")}</tr>`).join("");
  el.innerHTML = `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function fail(id, msg) {
  const el = document.getElementById(id);
  if (el) el.innerHTML = `<p class="error">${msg}</p>`;
}

// ── Chart 1: the frontier ────────────────────────────────────────────────────
function drawFrontier() {
  const d = DATA.frontier;
  const recs = d.records;
  const orgs = [...new Set(recs.map((r) => r.org))];

  const traces = [
    {
      name: "Every other model", type: "scatter", mode: "markers",
      x: d.all_models.map((m) => m.date), y: d.all_models.map((m) => m.eci),
      text: d.all_models.map((m) => m.name), customdata: d.all_models.map((m) => m.org),
      marker: { size: 6, color: css("--muted-mark") },
      hovertemplate: "<b>%{text}</b><br>%{customdata} · ECI %{y}<br>%{x|%b %Y}<extra></extra>",
    },
    {
      // The state-of-the-art line: holds flat until a new record, then steps up.
      type: "scatter", mode: "lines", showlegend: false, hoverinfo: "skip",
      x: [...recs.map((r) => r.date), d.today], y: [...recs.map((r) => r.eci), recs.at(-1).eci],
      line: { shape: "hv", width: 2, color: css("--ink") },
    },
    ...orgs.map((org) => {
      const rs = recs.filter((r) => r.org === org);
      return {
        name: `${org} record`, type: "scatter", mode: "markers",
        x: rs.map((r) => r.date), y: rs.map((r) => r.eci), text: rs.map((r) => r.name),
        marker: { size: 11, color: labColor(org), line: { width: 2, color: css("--surface") } },
        hovertemplate: `<b>%{text}</b><br>${org} · ECI %{y}<br>New record, %{x|%b %d, %Y}<extra></extra>`,
      };
    }),
  ];

  const pick = ["GPT-4 (Mar 2023)", "o1", "GPT-5"];
  const annotations = recs
    .filter((r, i) => pick.includes(r.name) || i === recs.length - 1)
    .filter((r, i, all) => !isNarrow() || i === all.length - 1)
    .map((r, i, all) => (i === all.length - 1
      ? label(r.date, r.eci, `<b>${r.name}</b>`, { xanchor: "right", xshift: -10, yshift: 12 })
      : label(r.date, r.eci, r.name, { xanchor: "left", xshift: -4, yshift: 14, font: { size: 11, color: css("--ink-2") } })));

  const layout = merge(baseLayout(), {
    xaxis: dateAxis("2023-01-01", d.today),
    yaxis: { title: { text: "Capability (ECI)" } },
    annotations,
  });
  Plotly.react("chart-frontier", traces, layout, CONFIG);

  table("frontier", [
    { key: "date", label: "Date" }, { key: "name", label: "New record" },
    { key: "org", label: "Lab" }, { key: "eci", label: "ECI", num: true },
  ], [...recs].reverse());
}

// ── Chart 2: today's leaderboard with uncertainty ────────────────────────────
function drawLeaderboard() {
  const rows = DATA.leaderboard.rows;
  const leader = rows[0];
  const order = [...rows].reverse().map((r) => r.name);
  const orgs = [...new Set(rows.map((r) => r.org))];

  const traces = orgs.map((org) => {
    const rs = rows.filter((r) => r.org === org);
    return {
      name: org, type: "scatter", mode: "markers",
      x: rs.map((r) => r.eci), y: rs.map((r) => r.name),
      customdata: rs.map((r) => [r.low, r.high, r.date]),
      error_x: {
        type: "data", symmetric: false, thickness: 2, width: 0, color: labColor(org),
        array: rs.map((r) => r.high - r.eci), arrayminus: rs.map((r) => r.eci - r.low),
      },
      marker: {
        size: 11, color: labColor(org), line: { width: 2, color: css("--surface") },
        opacity: rs.map((r) => (r.tied_with_leader ? 1 : 0.45)),
      },
      hovertemplate: `<b>%{y}</b> · ${org}<br>ECI %{x} (range %{customdata[0]} to %{customdata[1]})<br>Released %{customdata[2]}<extra></extra>`,
    };
  });

  const layout = merge(baseLayout(), {
    margin: { l: 8, r: 24, t: 36, b: 44 },
    yaxis: { type: "category", categoryorder: "array", categoryarray: order, showgrid: false,
             tickfont: { size: 12, color: css("--ink") } },
    xaxis: { title: { text: isNarrow() ? "ECI, 90% range" : "Capability (ECI), with 90% confidence range" } },
    shapes: [{
      type: "rect", xref: "x", yref: "paper", x0: leader.low, x1: leader.high, y0: 0, y1: 1,
      fillcolor: css("--grid"), opacity: 0.6, line: { width: 0 }, layer: "below",
    }],
    annotations: [{
      xref: "x", yref: "paper", x: leader.low, y: 1, yanchor: "bottom", xanchor: "left",
      text: "Leader's margin of error", showarrow: false, font: { size: 11, color: css("--ink-2") },
    }],
  });
  Plotly.react("chart-leaderboard", traces, layout, CONFIG);

  table("leaderboard", [
    { key: "name", label: "Model" }, { key: "org", label: "Lab" },
    { key: "eci", label: "ECI", num: true }, { key: "low", label: "Low", num: true },
    { key: "high", label: "High", num: true },
    { key: "tied_with_leader", label: "Tied with #1", fmt: (v) => (v ? "Yes" : "No") },
    { key: "date", label: "Released" },
  ], rows);
}

// ── Chart 3: how far behind the chasers are ──────────────────────────────────
function drawGap() {
  const d = DATA.gap;
  const pts = d.open_vs_closed;
  const traces = [{
    name: "Open-weight models", type: "scatter", mode: "lines", showlegend: false,
    x: pts.map((p) => p.date), y: pts.map((p) => p.months),
    customdata: pts.map((p) => [p.chaser_best, p.chaser_org, p.chaser_eci]),
    line: { width: 2.5, color: css("--open") },
    hovertemplate: "<b>%{y:.0f} months behind</b><br>Best open model: %{customdata[0]} (%{customdata[1]}, ECI %{customdata[2]})<br>%{x|%b %Y}<extra></extra>",
  }];
  const last = pts.at(-1);
  const annotations = [label(last.date, last.months, `<b>${Math.round(last.months)} months</b>`)];
  const layout = merge(baseLayout(), {
    margin: { l: 56, r: 88, t: 24, b: 44 },
    hovermode: "x",
    xaxis: dateAxis(`${pts[0].date.slice(0, 8)}01`, last.date),
    yaxis: { title: { text: "Months behind" }, rangemode: "tozero" },
    annotations,
  });
  Plotly.react("chart-gap", traces, layout, CONFIG);

  const byDate = d.open_vs_closed.map((p, i) => ({
    date: p.date, open: p.months, open_best: `${p.chaser_best} (${p.chaser_org})`,
    china: d.china_vs_us[i]?.months, china_best: d.china_vs_us[i]?.chaser_best,
  })).reverse();
  table("gap", [
    { key: "date", label: "Month" },
    { key: "open", label: "Open models behind (mo)", num: true }, { key: "open_best", label: "Best open model" },
    { key: "china", label: "China behind (mo)", num: true }, { key: "china_best", label: "Best Chinese model" },
  ], byDate);
}

// ── Chart 4: price of intelligence ───────────────────────────────────────────
function drawPrice() {
  const d = DATA.price;
  const rows = d.rows;
  const frontier = rows.filter((r) => r.frontier).sort((a, b) => a.price - b.price);
  const group = (open) => rows.filter((r) => r.open === open);
  const hover = "<b>%{text}</b> · %{customdata[0]}<br>ECI %{y}<br>$%{customdata[1]} per 1M tokens<extra></extra>";

  const dots = (rs, name, color) => ({
    name, type: "scatter", mode: "markers",
    x: rs.map((r) => r.price), y: rs.map((r) => r.eci), text: rs.map((r) => r.name),
    customdata: rs.map((r) => [r.org, r.price < 1 ? r.price.toFixed(3) : r.price.toFixed(2)]),
    marker: { size: 9, color, line: { width: 2, color: css("--surface") } },
    hovertemplate: hover,
  });

  const traces = [
    {
      name: "Best value for the money", type: "scatter", mode: "lines", hoverinfo: "skip",
      x: frontier.map((r) => r.price), y: frontier.map((r) => r.eci),
      line: { shape: "hv", width: 1.5, color: css("--ink") },
    },
    dots(group(false), "Closed models", css("--neutral-mark")),
    dots(group(true), "Open-weight models", css("--open")),
  ];

  // Label only three models: the top one, the cheapest near the top, and the best open one.
  const top = rows.reduce((a, b) => (b.eci > a.eci ? b : a));
  const nearTop = rows.filter((r) => r.eci >= top.eci - 5).reduce((a, b) => (b.price < a.price ? b : a));
  const bestOpen = rows.filter((r) => r.open).reduce((a, b) => (b.eci > a.eci ? b : a));
  const annotations = [top, nearTop, bestOpen]
    .filter((r, i, a) => a.findIndex((x) => x.name === r.name) === i)
    .map((r) => ({
      x: Math.log10(r.price), y: r.eci, text: r.name, showarrow: true, arrowhead: 0, arrowwidth: 1,
      arrowcolor: css("--axis"), ax: r === top ? -60 : 50, ay: r === top ? -18 : -26,
      font: { size: 12, color: css("--ink") }, bgcolor: css("--surface"),
    }));

  const layout = merge(baseLayout(), {
    xaxis: { type: "log", title: { text: "Blended price, $ per million tokens (log scale)" },
             tickvals: [0.01, 0.1, 1, 10, 100], ticktext: ["$0.01", "$0.10", "$1", "$10", "$100"] },
    yaxis: { title: { text: "Capability (ECI)" } },
    annotations,
  });
  Plotly.react("chart-price", traces, layout, CONFIG);

  table("price", [
    { key: "name", label: "Model" }, { key: "org", label: "Lab" },
    { key: "eci", label: "ECI", num: true }, { key: "price", label: "$ / 1M tokens", num: true, fmt: (v) => money(v) },
    { key: "open", label: "Open weights", fmt: (v) => (v ? "Yes" : "No") },
    { key: "frontier", label: "Best value", fmt: (v) => (v ? "Yes" : "") },
    { key: "id", label: "OpenRouter ID" },
  ], [...rows].sort((a, b) => b.eci - a.eci));
}

// ── Chart 5: what developers use ─────────────────────────────────────────────
function drawUsage() {
  const d = DATA.usage;
  const labs = Object.keys(d.period_share).filter((l) => l !== "Everyone else");
  const ordered = [...labs, "Everyone else"];
  const colorFor = (c) => ({ China: css("--china"), US: css("--us") }[c] || css("--muted-mark"));
  const groups = [["China", "Chinese labs"], ["US", "US labs"], ["Other", "Everyone else"]];

  const traces = groups.map(([country, name]) => {
    const ls = ordered.filter((l) => (d.country[l] || "Other") === country);
    return {
      name, type: "bar", orientation: "h",
      y: ls, x: ls.map((l) => d.period_share[l]),
      text: ls.map((l) => pct(d.period_share[l])), textposition: "outside", cliponaxis: false,
      textfont: { size: 12, color: css("--ink") },
      marker: { color: colorFor(country), line: { width: 0 } },
      hovertemplate: "<b>%{y}</b>: %{x:.1%} of tokens<extra></extra>",
    };
  });
  const max = Math.max(...Object.values(d.period_share));
  const layout = merge(baseLayout(), {
    margin: { l: 8, r: 24, t: 36, b: 24 },
    bargap: 0.35,
    yaxis: { type: "category", categoryorder: "array", categoryarray: [...ordered].reverse(),
             showgrid: false, tickfont: { size: 12, color: css("--ink") } },
    xaxis: { tickformat: ".0%", range: [0, max * 1.18], showticklabels: false, showgrid: false },
  });
  Plotly.react("chart-usage", traces, layout, CONFIG);
  const src = document.querySelector("[data-usage-source]");
  if (src) src.textContent = `Source: OpenRouter (openrouter.ai/rankings), ${d.window}. CC BY 4.0`;

  table("usage", [
    { key: "lab", label: "Lab" }, { key: "country", label: "Country" },
    { key: "share", label: "Share of tokens", num: true, fmt: (v) => pct(v, 1) },
  ], ordered.map((l) => ({ lab: l, country: d.country[l] || "—", share: d.period_share[l] })));
}

// ── Chart 6: the compute race ────────────────────────────────────────────────
function drawChips() {
  const d = DATA.chips;
  const colors = {
    "NVIDIA": css("--nvidia"), "Google TPU": css("--google"),
    "Other US (AMD, Amazon)": css("--muted-mark"), "China (Huawei, Cambricon)": css("--china"),
  };
  const traces = d.order.map((g) => ({
    name: g, type: "bar", x: d.quarters, y: d.series[g],
    marker: { color: colors[g], line: { width: 1.5, color: css("--surface") } },
    hovertemplate: `<b>${g}</b><br>%{x}: %{y:,.0f} H100e<extra></extra>`,
  }));
  const layout = merge(baseLayout(), {
    barmode: "stack", bargap: 0.25, legend: { ...baseLayout().legend, traceorder: "normal" },
    xaxis: { type: "category", showgrid: false },
    yaxis: { title: { text: "H100-equivalents shipped" }, tickformat: ".2s" },
  });
  Plotly.react("chart-chips", traces, layout, CONFIG);

  const designers = Object.keys(d.by_designer);
  table("chips", [{ key: "q", label: "Quarter" }, ...designers.map((n) => ({
    key: n, label: n, num: true, fmt: (v) => (v ? v.toLocaleString() : "—"),
  }))], d.quarters.map((q, i) => Object.fromEntries([["q", q], ...designers.map((n) => [n, d.by_designer[n][i]])])).reverse());
}

// ── Masthead KPIs, headlines, footer ─────────────────────────────────────────
function drawText() {
  document.querySelectorAll("[data-headline]").forEach((el) => {
    const d = DATA[el.dataset.headline];
    if (d?.headline) el.textContent = d.headline;
  });

  const tiles = [];
  if (DATA.frontier) {
    const k = DATA.frontier.kpis;
    tiles.push({
      label: "Most capable model", value: k.leader,
      note: `<span class="swatch" style="background:${labColor(k.leader_org)}"></span>${k.leader_org} · ${k.tie ? `statistical tie with ${k.runner}` : `${k.gap} pts ahead`}`,
    });
  }
  if (DATA.gap) {
    const o = DATA.gap.open_vs_closed.at(-1);
    tiles.push({ label: "Open models are behind by", value: `${Math.round(o.months)} months`, note: `Best open model: ${o.chaser_best}` });
  }
  if (DATA.usage) {
    const [lab, share] = Object.entries(DATA.usage.period_share).find(([l]) => l !== "Everyone else");
    tiles.push({ label: "Most used by developers", value: `${lab} ${pct(share)}`, note: `Chinese labs: ${pct(DATA.usage.china_share)} of OpenRouter tokens` });
  }
  if (DATA.chips) {
    const s = DATA.chips.latest_share;
    tiles.push({ label: "New AI compute on NVIDIA", value: pct(s.NVIDIA), note: `Google TPU ${pct(s["Google TPU"])} · ${DATA.chips.quarters.at(-1)}` });
  }
  $("#kpis").innerHTML = tiles.map((t) =>
    `<div class="kpi"><div class="label">${t.label}</div><div class="value">${t.value}</div><div class="note">${t.note}</div></div>`).join("");

  const m = DATA.meta;
  if (m) {
    $("#updated").textContent = `updated ${m.fetched_at.slice(0, 10)}`;
    const asof = document.querySelector('[data-asof="eci"]');
    if (asof && m.sources.eci) asof.textContent = `newest model ${m.sources.eci.as_of}`;
    $("#meta-line").textContent = `Last data refresh: ${m.fetched_at}.` +
      (m.failures?.length ? ` Some sources failed on the last run and show older data.` : "");
  }
}

// ── Boot ─────────────────────────────────────────────────────────────────────
const CHARTS = [
  ["frontier", "chart-frontier", drawFrontier], ["leaderboard", "chart-leaderboard", drawLeaderboard],
  ["gap", "chart-gap", drawGap], ["price", "chart-price", drawPrice],
  ["usage", "chart-usage", drawUsage], ["chips", "chart-chips", drawChips],
];

function renderAll() {
  drawText();
  for (const [key, id, draw] of CHARTS) {
    if (!DATA[key]) { fail(id, "This chart's data couldn't load. The rest of the page is unaffected."); continue; }
    try { draw(); } catch (err) { console.error(key, err); fail(id, "This chart couldn't be drawn."); }
  }
}

async function boot() {
  const v = Date.now().toString().slice(0, -5); // cache-bust roughly every 100s
  await Promise.all(FILES.map(async (f) => {
    try {
      const r = await fetch(`data/${f}.json?v=${v}`);
      if (r.ok) DATA[f] = await r.json();
    } catch (e) { console.error(f, e); }
  }));
  renderAll();
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
  // Some hosts (like a claude.ai preview) switch theme with a data-theme attribute instead.
  new MutationObserver(renderAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  let t;
  window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(renderAll, 250); });
}

window.addEventListener("DOMContentLoaded", () => {
  if (window.Plotly) boot();
  else window.addEventListener("load", boot);
});
