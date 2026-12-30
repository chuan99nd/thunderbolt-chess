"use strict";
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const whole = (v) => v.toLocaleString("en-US");
const short = (v) => {
  for (const [size, unit] of [[1e9, " G"], [1e6, " M"], [1e3, " K"]])
    if (Math.abs(v) >= size) return Number((v / size).toPrecision(3)) + unit;
  return String(Number(v.toPrecision(4)));
};

// ---- words: English is written here in place; vi.js holds the Vietnamese of every phrase.
// say`Ply ${n} of ${all}` looks up "Ply {0} of {1}"; a phrase without a translation stays English.
const vietnamese = localStorage.getItem("language") === "vi";
const said = (text) => (vietnamese && VI[text]) || text;
const say = (parts, ...values) =>
  said(parts.reduce((all, part, i) => `${all}{${i - 1}}${part}`)).replace(/\{(\d+)\}/g, (_, i) => values[i]);
const saidEach = (text, mark) => text.split(mark).map(said).join(mark);  // "Red wins: checkmate"
document.documentElement.lang = vietnamese ? "vi" : "en";
for (const at of document.querySelectorAll("[aria-label]")) at.ariaLabel = said(at.ariaLabel);
for (const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); walk.nextNode();)
  walk.currentNode.data = said(walk.currentNode.data.trim()) || " ";
$("language").addEventListener("click", () => {
  localStorage.setItem("language", vietnamese ? "en" : "vi");
  location.reload();
});

async function get(path) {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(await answer.text());
  return answer.json();
}

// ---- tooltip: any element with data-tip, by pointer or keyboard
const tip = $("tip");
function showTip(html, x, y) {
  tip.innerHTML = html;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - box.width - 8)) + "px";
  tip.style.top = (y + 16 + box.height > innerHeight ? y - box.height - 10 : y + 16) + "px";
}
document.addEventListener("pointermove", (e) => {
  const at = e.target.closest?.("[data-tip]");
  if (at) showTip(at.dataset.tip, e.clientX, e.clientY);
  else if (!e.target.closest?.("[data-chart]")) tip.hidden = true;
});
document.addEventListener("focusin", (e) => {
  const at = e.target.closest?.("[data-tip]");
  if (!at) return;
  const box = at.getBoundingClientRect();
  showTip(at.dataset.tip, box.left, box.bottom);
});
document.addEventListener("focusout", () => { tip.hidden = true; });

// ---- the model
let data, version, shape, card;
const BLOCKS = {  // name shown, colour; one colour per block wherever it appears
  "layers.attention": [say`Attention`, "var(--s1)"],
  "layers.feed_forward": [say`Feed-forward`, "var(--s2)"],
  policy: [say`Policy head`, "var(--s3)"],
  value: [say`Value head`, "var(--s4)"],
  embedding: [say`Embedding`, "var(--s5)"],
  norms: [say`Layer norms`, "var(--axis)"],
};
const label = (name) => BLOCKS[name]?.[0] ?? name;
const colour = (name) => BLOCKS[name]?.[1] ?? "var(--axis)";

function grouped(blocks) {  // the norms are three small rows; shown as one
  const out = {};
  for (const [name, cost] of Object.entries(blocks)) {
    const key = /(^|_|\.)norm$/.test(name) ? "norms" : name;
    out[key] ??= { parameters: 0, flops: 0 };
    out[key].parameters += cost.parameters;
    out[key].flops += cost.flops;
  }
  const order = Object.keys(BLOCKS);
  return Object.fromEntries(Object.entries(out).sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0])));
}

// Text taken from a document of the repo: shown as written, with where it comes from.
const quoted = (body, path) => `<div class="prose source" lang="en">${body}<p class="note" lang="${document.documentElement.lang}">${say`Source:`} <a href="${path}">${path.replace("/doc/", "")}</a></p></div>`;
const table = (head, rows) => `<div class="scroll"><table><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>${rows.map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</table></div>`;

// ---- the overview: the idea, and how far it has come, counted from the records
function showOverview() {
  const lots = data.datasets.lots, sum = (name) => lots.reduce((all, l) => all + l.counts[name], 0);
  const trainings = data.runs.filter((r) => r.kind === "train").length, matches = data.runs.filter((r) => r.kind === "match").length;
  const cost = version.metadata.budget.measured, reported = data.experiments.filter((x) => x.result).length;
  const step = (n, name, text, link, fact) => `<a class="card" href="${link}"><span>${n}</span><b>${name}</b><p>${text}</p><span>${fact}</span></a>`;
  $("steps").innerHTML =
    step(1, say`Teach`, say`A strong engine plays itself. We keep its moves and how each game ended.`, "#data", say`${whole(sum("games"))} games, ${short(sum("positions"))} positions`) +
    step(2, say`Learn`, say`A small network studies those positions, to choose moves the way the teacher does.`, "#model", cost ? say`${short(cost.parameters)} parameters` : say`Not measured yet.`) +
    step(3, say`Measure`, say`Trained networks play matches. The results give a strength, with its uncertainty.`, "#arena", say`matches recorded: ${matches}`) +
    step(4, say`Improve`, say`Change one thing, predict its effect, compare at equal cost. Keep only what helps.`, "#ideas", say`experiments: ${data.experiments.length}`);
  $("standing").textContent = data.models.length || matches ? say`Counted from the records at this moment.`
    : say`The data and the design of the network are there, but no trained model is registered and no match is recorded. Nothing is known yet about how well this design plays.`;
  const state = (done, text) => `<i class="key" style="background:var(${done ? "--s6" : "--axis"})"></i>${text}`;
  $("progress").innerHTML = table([say`Stage`, say`State`, say`Evidence`], [
    [say`Training data`, lots.length ? state(true, say`ready`) : state(false, say`not yet`), lots.map((l) => `<a href="#data/${lotName(l)}">${lotName(l)}</a>`).join(", ") || "—"],
    [say`Network design`, cost ? state(true, say`built`) : state(false, say`not yet`), `<a href="#model">${esc(version.ref)}</a>`],
    [say`Trained model`, data.models.length ? state(true, say`registered: ${data.models.length}`) : state(false, say`not yet`), `<a href="#runs">${say`training runs: ${trainings}`}</a>`],
    [say`Strength measured`, matches ? state(true, say`matches recorded: ${matches}`) : state(false, say`not yet`), `<a href="#arena">${say`Match results`}</a>`],
    [say`Question answered`, reported ? state(true, say`experiments with a result: ${reported}`) : state(false, say`not yet`), data.experiments.map((x) => `<a href="#experiment">${esc(x.id)}</a>: ${esc(said(x.status))}`).join(", ") || "—"],
  ]);
  $("rules").innerHTML = facts([
    [say`Predict first`, say`We write down what we expect before we look. A surprise then teaches something, instead of being explained away.`],
    [say`Equal cost`, say`A bigger network is usually stronger. "Better" only counts when both sides spend the same computation.`],
    [say`One change at a time`, say`If two things change at once, nobody can tell which one mattered.`],
    [say`Show the uncertainty`, say`Games involve luck. Each measured strength comes with a 95% interval and the number of games behind it.`],
    [say`Failure is a result`, say`"This idea does not work" is worth knowing, and is reported like a success.`],
  ]);
  $("terms").innerHTML = facts([
    ["Elo", say`A scale of playing strength. Only differences matter: 100 Elo more means about 64% of the points.`],
    ["FLOP", say`One basic arithmetic operation, an addition or a multiplication. We count them to compare costs fairly on any machine.`],
    [say`Parameter`, say`A number inside the network that training adjusts. Together they hold what it has learned.`],
    ["Policy", say`The network's answer to "which move?": a probability for every legal move.`],
    ["Value", say`The network's answer to "who will win?": the chances of a win, a draw and a loss.`],
    ["Loss", say`How wrong the network is on its lessons. Training makes it smaller.`],
    ["Seed", say`The starting number for everything random. Repeating with other seeds shows how much is luck.`],
    ["Node", say`One position an engine looks at while searching. More nodes, deeper thinking.`],
    [say`Ply`, say`One move by one side.`],
    ["Centipawn", say`An engine's unit for an advantage. 0 is level; the higher, the better for the side to move.`],
    [say`95% interval`, say`The range of values that fit the data. Wide means we know little; a longer match narrows it.`],
  ]);
}

// ---- what is recorded about trainings of the chosen version
function showModelRuns() {
  const runs = data.runs.filter((r) => r.kind === "train" && JSON.stringify(r.factors.model_config ?? "").includes(version.ref));
  const kept = data.models.filter((m) => m.model === version.ref);
  $("model-runs").innerHTML = (runs.length ? table([say`Run`, say`Experiment`, say`Status`, say`Started (UTC)`, say`Headline numbers`], runs.map((r) => [
    runName(r) + runProgress(r), esc(r.experiment ?? "—"), runStatus(r), time(r.started),
    Object.entries(r.summary).map(([name, s]) => `${esc(name)}: ${measured(s)}`).join("<br>") || "—"])) + `<p><a href="#runs">${say`Compare their curves`}</a></p>`
    : `<div class="card">${say`<b>This model has not been trained yet.</b> Its runs will appear here with their settings and results: first loss and accuracy, then strength from matches.`}</div>`)
    + (kept.length ? `<h3>${say`Registered weights`}</h3>${table(["ID", "Step", say`Registered`], kept.map((m) => [esc(m.id), whole(m.step), esc(m.registered)]))}` : "");
}

function showVersion() {
  const m = version.metadata, h = m.hyperparameters;
  const trained = data.models.filter((x) => x.model === version.ref).length;
  $("model-name").textContent = `${m.name} ${m.version}`;
  const state = !m.code_hash ? say`Specified, no code yet.`
    : trained ? say`Built; registered trainings: ${trained}.` : say`Built, not trained.`;
  $("model-summary").textContent = `${said(m.summary.trim())} ${state}`;
  shape = { layers: h.layers, width: h.width, heads: h.heads, ratio: h.feed_forward / h.width };
  card = m.budget.measured;
  const choices = {
    layers: [say`Layers`, [1, 2, 4, 6, 8, 10, 12, 15]],
    width: [say`Width`, [32, 64, 96, 128, 192, 256, 384, 512]],
    heads: [say`Heads`, [1, 2, 4, 8, 16]],
    ratio: [say`Feed-forward ÷ width`, [1, 2, 3, 4]],
  };
  $("shape").innerHTML = Object.entries(choices).map(([name, [text, values]]) => {
    const all = [...new Set([...values, shape[name]])].sort((a, b) => a - b);
    return `<label>${text}<select name="${name}">${all.map((v) =>
      `<option${v === shape[name] ? " selected" : ""}>${v}</option>`).join("")}</select></label>`;
  }).join("") + `<button type="reset">${say`Back to ${esc(m.version)}`}</button>`;
  const readme = `/doc/${version.readme}`;
  $("reasons").innerHTML = `
    <h3>${say`Why it is built this way`}</h3>${quoted(version.sections.reasons, readme)}
    <h3>${say`What is expected of it`}</h3>${quoted(version.sections.expected, readme)}`;
  $("design").innerHTML = `
    <h2>${say`1. Weaknesses we know of`}</h2>${quoted(version.sections.limits, readme)}
    <h2>${say`2. Changes we could try`}</h2>${quoted(version.sections.next, readme)}
    <h2>${say`3. Evidence from others`}</h2>
    <p class="lead">${say`Published results on similar networks for chess. They suggest where to look first; they prove nothing about xiangqi until measured here.`}</p>
    <details><summary>${say`Research notes on board transformers for chess`}</summary>${quoted(data.research, "/doc/docs/MODEL_DESIGN.md")}</details>`;
  showModelRuns();
  drawModel();
}

$("shape").addEventListener("change", async (e) => {
  shape[e.target.name] = Number(e.target.value);
  const asked = JSON.stringify(shape), h = version.metadata.hyperparameters;
  const same = shape.layers === h.layers && shape.width === h.width && shape.heads === h.heads
    && shape.ratio * shape.width === h.feed_forward;
  try {
    const found = same ? version.metadata.budget.measured
      : await get(`/api/cost?ref=${version.ref}&layers=${shape.layers}&width=${shape.width}&heads=${shape.heads}&feed_forward=${shape.ratio * shape.width}`);
    if (asked !== JSON.stringify(shape)) return;  // a later choice is on its way
    card = found;
    drawModel();
  } catch (error) { $("shape-note").textContent = say`Cannot be built: ${error.message}`; }
});
$("shape").addEventListener("reset", (e) => { e.preventDefault(); showVersion(); });

function drawModel() {
  const base = version.metadata.budget.measured, estimated = version.metadata.budget.estimated;
  if (!card) { $("tiles").textContent = say`Not measured yet.`; return; }
  const times = (now, was) => now === was ? "" : `${Number((now / was).toPrecision(3))} × ${version.metadata.version}`;
  $("tiles").innerHTML =
    tile(say`Parameters`, short(card.parameters), times(card.parameters, base.parameters) || say`estimated ${short(estimated.parameters)}`) +
    tile(say`FLOPs per evaluation`, short(card.flops_per_evaluation), times(card.flops_per_evaluation, base.flops_per_evaluation) || say`estimated ${short(Number(estimated.flops_per_evaluation))}`) +
    tile(say`Size at float32`, `${short(card.bytes_float32)}B`, say`weights only`) +
    tile(say`FLOPs per training sample`, short(3 * card.flops_per_evaluation), say`estimate: 3 × one evaluation`);
  $("shape-note").textContent = card === base
    ? say`Change the shape to see what another design would cost before proposing it.`
    : say`Not a registered version. A new shape is a new MINOR version with its own prediction; this shows its cost, not its strength.`;
  $("diagram").innerHTML = version.metadata.name === "board-transformer" ? diagram()
    : say`No drawing for this family; see <a href="/doc/${version.readme}">its README</a>.`;
  const forBoard = version.metadata.name === "board-transformer", T = version.metadata.hyperparameters.board_points;
  $("parts").innerHTML = !forBoard ? "" : `<p class="note">${say`Read it from left to right. Hover or tab to a block to see its cost.`}</p>${facts([
    [say`Embedding`, say`Turns each piece code into a list of ${shape.width} numbers the network can work with, and adds where on the board it stands.`],
    [say`Attention`, say`Each point looks at all ${T} points and gathers what matters to it, for example which pieces attack it. It does so in several ways at once, one per head.`],
    [say`Feed-forward`, say`Each point then digests on its own what it has gathered.`],
    [say`${shape.layers} × layer`, say`The two steps are repeated ${shape.layers} times. Each round builds on the one before, from simple relations to whole situations.`],
  ])}`;
  $("outputs").innerHTML = !forBoard ? "" : table([say`Output`, say`Question it answers`, say`Form`], [
    ["<b>Policy</b>", say`Which move should be played?`, say`A score for each pair of points, from and to: ${T} × ${T}. Illegal moves are struck out, and the rest become probabilities.`],
    ["<b>Value</b>", say`Who is likely to win?`, say`Three probabilities for the side to move: win, draw, loss.`],
  ]);
  const now = grouped(card.blocks), was = grouped(base.blocks);
  $("flops").innerHTML = bars(now, was, "flops");
  $("parameters").innerHTML = bars(now, was, "parameters");
  $("blocks").innerHTML = `<table><tr><th>${say`Block`}</th><th class="num">${say`Parameters`}</th><th class="num">${say`Share`}</th><th class="num">FLOPs</th><th class="num">${say`Share`}</th></tr>${
    Object.entries(card.blocks).map(([name, c]) => `<tr><td>${esc(name)}</td><td class="num">${whole(c.parameters)}</td><td class="num">${share(c.parameters, card.parameters)}</td><td class="num">${whole(c.flops)}</td><td class="num">${share(c.flops, card.flops_per_evaluation)}</td></tr>`).join("")
  }<tr><td>${say`All`}</td><td class="num">${whole(card.parameters)}</td><td></td><td class="num">${whole(card.flops_per_evaluation)}</td><td></td></tr></table>`;
}
const share = (part, all) => { const p = 100 * part / all; return p > 0 && p < 0.1 ? "<0.1%" : `${p.toFixed(1)}%`; };

function costTip(name) {
  const c = grouped(card.blocks)[name], part = (some, all) => share(some, all).replace("<", `${say`under`} `);
  return esc(`<b>${label(name)}</b><br>${say`${whole(c.parameters)} parameters`} (${part(c.parameters, card.parameters)})<br>${whole(c.flops)} FLOPs (${part(c.flops, card.flops_per_evaluation)})`);
}

function bars(now, was, what) {
  const names = Object.keys(now), most = Math.max(...names.flatMap((n) => [now[n][what], was[n]?.[what] ?? 0]));
  const W = 480, left = 96, room = W - left - 64, row = 30;
  const x = (v) => left + room * v / most;
  return `<svg viewBox="0 0 ${W} ${names.length * row + 4}" role="img" aria-label="${what === "flops" ? say`FLOPs per evaluation, by block` : say`Parameters, by block`}">` + names.map((name, i) => {
    const v = now[name][what], y = i * row + 6, w = x(v) - left, r = Math.min(4, w);
    const old = was[name]?.[what] ?? 0;
    return `<g data-tip="${costTip(name)}"><rect x="0" y="${i * row}" width="${W}" height="${row}" fill="transparent"/>
      <text x="${left - 8}" y="${y + 13}" text-anchor="end">${label(name)}</text>
      <path d="M${left} ${y}h${w - r}q${r} 0 ${r} ${r}v${18 - 2 * r}q0 ${r} ${-r} ${r}h${r - w}z" fill="${colour(name)}"/>
      ${card !== version.metadata.budget.measured && old ? `<line x1="${x(old)}" x2="${x(old)}" y1="${y - 4}" y2="${y + 22}" stroke="var(--ink-2)" stroke-width="1.5" stroke-dasharray="4 3"/>` : ""}
      <text x="${x(Math.max(v, card !== version.metadata.budget.measured ? old : 0)) + 8}" y="${y + 13}">${short(v)}</text></g>`;
  }).join("") + `<line x1="${left}" x2="${left}" y1="0" y2="${names.length * row}" stroke="var(--axis)"/></svg>`;
}

function diagram() {
  const h = version.metadata.hyperparameters, { layers, width: d, heads, ratio } = shape;
  const T = h.board_points, ff = ratio * d;
  const box = (name, x, y, w, ht, lines) => `<g class="block" tabindex="0" data-tip="${costTip(name)}">
    <rect x="${x}" y="${y}" width="${w}" height="${ht}" rx="7" fill="color-mix(in srgb, ${colour(name)} 14%, var(--surface))" stroke="${colour(name)}" stroke-width="1.5"/>
    ${lines.map((t, i) => `<text x="${x + w / 2}" y="${y + ht / 2 + 5 + (i - (lines.length - 1) / 2) * 18}" text-anchor="middle"${i ? ' class="soft"' : ' font-weight="600"'}>${t}</text>`).join("")}</g>`;
  const wire = (path) => `<path class="wire" d="${path}" marker-end="url(#head)"/>`;
  const plus = (x) => `<circle cx="${x}" cy="200" r="10" fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.5"/><path class="wire" d="M${x - 5} 200h10M${x} 195v10"/>`;
  const note = (x, y, text) => `<text class="soft" x="${x}" y="${y}" text-anchor="middle">${text}</text>`;
  return `<svg class="diagram" viewBox="0 36 1100 320" role="img" aria-label="${say`Architecture: ${layers} pre-LN layers of width ${d}, a from-to policy and a win, draw, loss value`}">
    <defs><marker id="head" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--ink-2)"/></marker></defs>
    <rect x="330" y="78" width="436" height="200" rx="10" fill="none" stroke="var(--axis)"/>
    <text x="346" y="100" font-weight="600">${say`${layers} × layer`}</text>
    <rect x="10" y="150" width="124" height="100" rx="7" fill="var(--plane)" stroke="var(--axis)"/>
    <text x="72" y="187" text-anchor="middle" font-weight="600">${say`Position`}</text>${note(72, 205, say`mover's view`)}${note(72, 223, say`${T} codes, 0–${h.piece_codes - 1}`)}
    ${wire("M134 200H164")}
    ${box("embedding", 166, 150, 124, 100, [say`Embedding`, say`piece ${h.piece_codes} × ${d}`, say`+ point ${T} × ${d}`])}
    ${wire("M290 200H350")}
    ${wire("M340 200V136H538V188")}
    ${box("norms", 352, 178, 40, 44, ["LN"])}${wire("M392 200H404")}
    ${box("layers.attention", 406, 160, 110, 80, [say`Attention`, say`heads: ${heads} of ${d / heads}`, say`${T} × ${T} each`])}
    ${wire("M516 200H526")}${plus(538)}
    ${wire("M548 200H566")}${wire("M557 200V136H742V188")}
    ${box("norms", 568, 178, 40, 44, ["LN"])}${wire("M608 200H614")}
    ${box("layers.feed_forward", 616, 160, 106, 80, ["Feed-fwd", `${d}→${ff}→${d}`, h.activation.toUpperCase()])}
    ${wire("M722 200H730")}${plus(742)}
    ${wire("M752 200H780")}
    ${box("norms", 782, 178, 40, 44, ["LN"])}
    ${note(802, 246, `${T} × ${d}`)}
    ${wire("M822 200H844V110H866")}${wire("M844 200V290H866")}
    ${box("policy", 868, 50, 222, 120, ["Policy", say`from · to ÷ √${d}`, `${T} × ${T} = ${whole(T * T)} logits`, say`softmax over legal moves`])}
    ${box("value", 868, 240, 222, 100, ["Value", say`mean of ${T} tokens`, say`win · draw · loss`])}
    ${note(542, 306, say`A layer reads its input through a norm (pre-LN) and adds its answer back to the stream.`)}
  </svg>`;
}

// ---- the board
let moves = [], view, picked = null;
const GLYPHS = ["", ..."帥仕相傌俥炮兵", "", ..."將士象馬車砲卒"];
function drawBoard(codes, options) {
  const S = 40, P = 28, seat = (sq) => options.flip ? 89 - sq : sq;
  const x = (sq) => P + S * (seat(sq) % 9), y = (sq) => P + S * (9 - Math.floor(seat(sq) / 9));
  const lines = [];
  for (let r = 0; r < 10; r++) lines.push(`M${P} ${P + S * r}h${8 * S}`);
  for (let f = 0; f < 9; f++) lines.push(f % 8 ? `M${P + S * f} ${P}v${4 * S}m0 ${S}v${4 * S}` : `M${P + S * f} ${P}v${9 * S}`);
  for (const top of [0, 7]) lines.push(`M${P + 3 * S} ${P + top * S}l${2 * S} ${2 * S}m0 ${-2 * S}l${-2 * S} ${2 * S}`);
  const last = (options.last ?? []).map((sq) => `<rect x="${x(sq) - 19}" y="${y(sq) - 19}" width="38" height="38" rx="4" fill="var(--s4)" fill-opacity=".35"/>`).join("");
  const points = codes.map((code, sq) => {
    const red = code < 8, mark = options.marks.has(sq), chosen = options.chosen === sq;
    const ink = red ? "var(--s8)" : "var(--ink)";
    return `<g ${options.act ? `class="point" data-square="${sq}"` : ""}><circle cx="${x(sq)}" cy="${y(sq)}" r="19" fill="transparent"/>${
      code ? `<circle cx="${x(sq)}" cy="${y(sq)}" r="16" fill="var(--surface)" stroke="${chosen ? "var(--s1)" : ink}" stroke-width="${chosen ? 4 : 1.5}"/><text x="${x(sq)}" y="${y(sq) + 6}" text-anchor="middle" font-size="${options.codes ? 14 : 17}" style="fill:${ink}">${options.codes ? code : GLYPHS[code]}</text>` : ""}${
      mark ? `<circle cx="${x(sq)}" cy="${y(sq)}" r="${code ? 19 : 6}" fill="${code ? "none" : "var(--s1)"}" stroke="var(--s1)" stroke-width="2.5"/>` : ""}</g>`;
  });
  return `<svg viewBox="0 0 ${2 * P + 8 * S} ${2 * P + 9 * S}" role="img" aria-label="${options.name}"><path d="${lines.join("")}" fill="none" stroke="var(--axis)"/>${last}${points.join("")}</svg>`;
}
function showPosition() {
  const split = (m) => [Math.floor(m / 90), m % 90];
  const from = (list, sq) => new Set(list.map(split).filter(([a]) => a === sq).map(([, b]) => b));
  const seenAt = picked === null ? null : split(view.legal_seen[view.legal.findIndex((m) => split(m)[0] === picked)])[0];
  $("game").innerHTML = drawBoard(view.board, { act: true, chosen: picked, marks: from(view.legal, picked), name: say`The game` });
  $("seen").innerHTML = drawBoard(view.tokens, { codes: true, chosen: seenAt, marks: from(view.legal_seen, seenAt), name: say`Network input` });
  $("game-caption").textContent = view.over ? say`Game over` : view.turn ? say`Game: Black to move` : say`Game: Red to move`;
  $("codes").textContent = `${say`Codes 1–7 are the mover's pieces, 8–14 the opponent's, 0 is empty.`} ${view.played.length ? say`Played: ${view.played.join(" ")}.` : ""}`;
  $("mask").textContent = say`For the position on the boards above, ${view.legal.length} of the ${whole(8100)} pairs are legal moves (${(view.legal.length / 81).toFixed(2)}%).`;
}
async function loadPosition() {
  picked = null;
  view = await get(`/api/position?ref=${version.ref}&moves=${moves.join(",")}`);
  showPosition();
}
$("game").addEventListener("click", (e) => {
  const at = e.target.closest("[data-square]");
  if (!at) return;
  const square = Number(at.dataset.square), move = picked * 90 + square;
  if (picked !== null && view.legal.includes(move)) { moves.push(move); loadPosition(); return; }
  picked = view.legal.some((m) => Math.floor(m / 90) === square) ? square : null;
  showPosition();
});
$("undo").addEventListener("click", () => { moves.pop(); loadPosition(); });
$("restart").addEventListener("click", () => { moves = []; loadPosition(); });

// ---- a game against the machine
const NODES = [100, 1000, 5000, 20000, 100000, 500000];
let match = null, waiting = false;
const field = (name) => $("setup").elements[name];
const rival = () => data.opponents.find((o) => o.id === field("opponent").value);
function showSetup() {
  const pick = (name, text, options, chosen) => `<label>${text}<select name="${name}">${options.map(([v, t]) =>
    `<option value="${esc(v)}"${v === chosen ? " selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
  $("setup").innerHTML =
    pick("opponent", say`Opponent`, data.opponents.map((o) => [o.id, saidEach(o.name, ", ")])) +
    pick("human", say`You play`, [["0", say`Red, moves first`], ["1", say`Black`]], "0") +
    pick("level", say`Difficulty`, [["easy", say`Easy`], ["medium", say`Medium`], ["hard", say`Hard`]], "medium") +
    pick("nodes", say`Compute per move`, NODES.map((n) => [String(n), say`${whole(n)} nodes`]), "5000") +
    `<button type="submit">${say`New game`}</button>`;
  showRival();
}
function showRival() {
  const o = rival();
  field("level").disabled = !o.levels;
  field("nodes").disabled = !o.nodes;
  $("opponent-note").textContent = [said(o.note), o.levels ? say`Easier levels choose lesser moves more often; no level has a measured Elo.` : "", say`Changes take effect with a new game.`].join(" ");
}
$("setup").addEventListener("change", showRival);
$("setup").addEventListener("submit", (e) => { e.preventDefault(); newGame(); });
function newGame() {
  match = { opponent: field("opponent").value, name: saidEach(rival().name, ", "), level: field("level").value,
    nodes: field("nodes").value, human: Number(field("human").value), moves: [], picked: null, view: null };
  advance();
}
async function advance() {  // asks for the position, and with it for the machine's reply
  const g = match;
  waiting = true;
  showGame();
  try {
    const found = await get(`/api/play?${new URLSearchParams({ moves: g.moves.join(","), opponent: g.opponent, level: g.level, nodes: g.nodes, human: g.human })}`);
    if (g !== match) return;  // a new game was started meanwhile
    g.view = found; g.moves = found.moves; g.error = null;
  } catch (error) {
    if (g !== match) return;
    g.error = error.message;
  }
  waiting = false;
  showGame();
}
function showGame() {
  const g = match, v = g.view;
  if (!v) { $("play-status").textContent = g.error ? say`The game stopped: ${g.error}` : say`Setting up…`; return; }
  const last = g.moves.at(-1);
  const marks = new Set(v.legal.filter((m) => Math.floor(m / 90) === g.picked).map((m) => m % 90));
  $("play-board").innerHTML = drawBoard(g.shown ?? v.board, { act: true, flip: g.human === 1, chosen: g.picked, marks, name: say`Your game`, last: last === undefined ? [] : [Math.floor(last / 90), last % 90] });
  $("play-status").textContent = g.error ? say`The game stopped: ${g.error}` : waiting ? say`The machine is thinking…`
    : v.ending ? saidEach(v.ending, ": ") : v.check ? say`Your move: you are in check` : say`Your move`;
  $("play-cost").textContent = v.reply && !waiting
    ? `${say`${g.name}: ${short(v.reply.ms)} ms for its last move`}${v.reply.evaluations ? `, ${say`${v.reply.evaluations} evaluation`}, ${short(v.reply.flops)}FLOP` : ""}.` : "";
  $("play-undo").disabled = waiting || g.moves.length < 1 + g.human;
  const texts = v.played, rows = [];
  for (let i = 0; i < texts.length; i += 2) rows.push(`<li>${texts[i]} ${texts[i + 1] ?? ""}</li>`);
  $("play-moves").innerHTML = rows.join("");
  $("play-moves").scrollTop = 1e6;
}
$("play-board").addEventListener("click", (e) => {
  const at = e.target.closest("[data-square]"), g = match;
  if (!at || waiting || g.error || g.view.ending) return;
  const square = Number(at.dataset.square), move = g.picked * 90 + square;
  if (g.picked !== null && g.view.legal.includes(move)) {
    g.shown = g.view.board.slice();  // show the person's move while the machine thinks
    g.shown[square] = g.shown[g.picked];
    g.shown[g.picked] = 0;
    g.moves = [...g.moves, move];
    g.picked = null;
    g.view = { ...g.view, legal: [] };
    advance().then(() => { g.shown = null; if (g === match) showGame(); });
    return;
  }
  g.picked = g.view.legal.some((m) => Math.floor(m / 90) === square) ? square : null;
  showGame();
});
$("play-undo").addEventListener("click", () => {
  const g = match;  // back to the person's last turn: one move if theirs ended the game, else two
  const back = g.moves.length % 2 === g.human ? 2 : 1;
  g.moves = g.moves.slice(0, -back);
  g.picked = null;
  advance();
});

// ---- experiments
function showExperiments() {
  const part = (title, why, body, x, open) => `<details${open ? " open" : ""}><summary><b>${title}</b> <span class="note">${why}</span></summary>${quoted(body, `/doc/${x.plan}`)}</details>`;
  $("experiments").innerHTML = data.experiments.map((x) => `<article>
    <h2>${esc(said(x.title))}</h2>
    ${facts([
      [say`Hypothesis`, esc(said(x.hypothesis)) || "—"],
      [say`Status`, esc(said(x.status))],
      [say`Ready to run`, say`${x.checks.done} of ${x.checks.all} conditions met`],
      [say`Result`, esc(said(x.result)) || say`none yet; it is filled in when the report is written`],
    ])}
    <h3>${say`The plan, step by step`}</h3>
    ${part(say`1. Question`, say`What we want to know, and what depends on the answer`, x.sections.question, x)}
    ${part(say`2. Design`, say`What changes, and what is held equal so that the comparison is fair`, x.sections.design, x)}
    ${part(say`3. Measurement`, say`Which number decides, and how many games it takes`, x.sections.analysis, x)}
    ${part(say`4. Prediction`, say`What we expect, written before the first result`, x.sections.predictions, x, true)}
    ${part(say`5. Decision rule`, say`What we will conclude from each possible outcome`, x.sections.decision, x)}
    ${part(say`6. Cost`, say`Time and money it will take`, x.sections.cost, x)}
    ${part(say`7. Conditions before running`, say`Nothing runs until every box is ticked`, x.sections.checks, x)}
    </article>`).join("");
}

// ---- runs
const slots = new Map();  // run ID -> colour slot; a run keeps its colour while it is shown
const curveCache = new Map();
const time = (t) => t ? t.slice(0, 16).replace("T", " ") : "—";
const measured = (s) => `${s.value === null ? "—" : short(s.value)}${s.interval ? ` [${s.interval.map(short).join(", ")}]` : ""}, n = ${whole(s.n)}`;
const nice = (v) => v === null || v === undefined ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v);

const runName = (r) => esc(r.name ?? r.run_id);
const lasting = (s) => s < 5400 ? say`${Math.max(1, Math.round(s / 60))} min` : say`${(s / 3600).toFixed(1)} h`;
const runStatus = (r) => `${esc(r.status)}${r.debug ? ", debug" : r.exploratory ? `, ${say`exploratory`}` : ""}`;
function runProgress(r) {
  const p = r.progress;
  if (!p) return "";
  // it writes every few seconds, so minutes of silence mean that it was killed or the machine slept
  const then = p.silent > 180 ? `<b>${say`⚠ nothing written for ${lasting(p.silent)}`}</b>`
    : p.left === null ? "" : say`about ${lasting(p.left)} left`;
  return `<br><progress value="${p.step}" max="${p.steps}" aria-label="${say`Progress`}"></progress> ${Math.floor(100 * p.step / p.steps)}%
    <br><span class="note">${say`step ${whole(p.step)} of ${whole(p.steps)}`}${then && `, ${then}`}</span>`;
}

function showRuns() {
  const trained = data.runs.filter((r) => r.kind === "train");
  const empty = trained.length ? "" : `<div class="card">${say`<b>No training run yet.</b> Once one has started, tick it below to see its loss, accuracy, learning rate and speed against steps, beside any other run.`}</div>`;
  if (!data.runs.length) { $("run-list").innerHTML = empty; $("run-detail").innerHTML = ""; return; }
  $("run-list").innerHTML = `${empty}<div class="scroll"><table><tr><th>${say`Show`}</th><th>${say`Run`}</th><th>${say`Kind`}</th><th>${say`Experiment`}</th><th>${say`Status`}</th><th>${say`Started (UTC)`}</th><th>${say`Machine`}</th><th>${say`Record`}</th></tr>${
    data.runs.map((r) => `<tr><td><input type="checkbox" value="${esc(r.run_id)}" aria-label="${say`Show`} ${esc(r.run_id)}"${slots.has(r.run_id) ? " checked" : ""}></td>
      <td>${slots.has(r.run_id) ? key(r.run_id) : ""}${r.name ? `<b>${runName(r)}</b><br><span class="note">${esc(r.run_id)}</span>` : esc(r.run_id)}${runProgress(r)}</td><td>${esc(r.kind)}</td><td>${esc(r.experiment ?? "—")}</td>
      <td>${runStatus(r)}</td><td>${time(r.started)}</td><td>${esc(r.hardware.cpu)}</td><td>${said(r.source)}</td></tr>`).join("")}</table></div>
    <p class="note">${say`Published records are in git, under each experiment's results/. Local ones exist on this machine only until <code>scripts/publish_run.py</code> copies them there.`}</p>`;
}
const key = (id) => `<i class="key" style="background:var(--s${slots.get(id)})"></i>`;
$("run-list").addEventListener("change", (e) => {
  const id = e.target.value;
  if (e.target.checked) {
    const free = [1, 2, 3, 4, 5, 6, 7, 8].find((s) => ![...slots.values()].includes(s));
    if (free) slots.set(id, free);  // eight colours can be told apart, no more
  } else slots.delete(id);
  showRuns();
  showDetail();
});

let drawing = 0;
async function showDetail() {
  const turn = ++drawing, runs = data.runs.filter((r) => slots.has(r.run_id));
  if (!runs.length) { $("run-detail").innerHTML = ""; return; }
  await Promise.all(runs.map(async (r) => {
    if (!curveCache.has(r.run_id) || r.status === "running")
      curveCache.set(r.run_id, await get(`/api/curves?run=${r.run_id}`));
  }));
  if (turn !== drawing) return;
  const heads = runs.map((r) => `<th>${key(r.run_id)}${runName(r)}</th>`).join("");
  const factors = Object.keys(runs[0].factors).map((name) => {
    const values = runs.map((r) => nice(r.factors[name])), differs = new Set(values).size > 1;
    return `<tr${differs ? ' class="differs"' : ""}><td>${esc(name)}${differs ? ` (${say`differs`})` : ""}</td>${values.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`;
  }).join("");
  const headline = [...new Set(runs.flatMap((r) => Object.keys(r.summary)))].sort().map((name) =>
    `<tr><td>${esc(name)}</td>${runs.map((r) => {
      const s = r.summary[name];
      return `<td>${s ? measured(s) : "—"}</td>`;
    }).join("")}</tr>`).join("");
  const metrics = [...new Set(runs.flatMap((r) => Object.keys(curveCache.get(r.run_id))))].sort();
  $("run-detail").innerHTML = `
    <h3>${say`Curves`}</h3>
    ${metrics.length ? `<p class="note">${runs.map((r) => `${key(r.run_id)}${runName(r)}`).join(" &nbsp; ")}</p><div class="two">${metrics.map((_, i) => `<figure class="card" data-chart="${i}"></figure>`).join("")}</div>` : `<p class="note">${say`These runs logged no metrics, or left them out of git.`}</p>`}
    <h3>${say`Headline numbers`}</h3><p class="note">${say`Brackets hold the 95% interval.`}</p>
    <div class="scroll"><table><tr><th>${say`Metric`}</th>${heads}</tr>${headline}</table></div>
    <h3>${say`Factors`}</h3><p class="note">${say`Two runs show the effect of a change only if that change is the one factor that differs.`}</p>
    <div class="scroll"><table><tr><th>${say`Factor`}</th>${heads}</tr>${factors}</table></div>`;
  metrics.forEach((name, i) => lineChart($("run-detail").querySelector(`[data-chart="${i}"]`), name, runs));
}

function ticks(low, high) {
  const raw = (high - low) / 4 || 1, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw), out = [];
  for (let i = Math.ceil(low / step); i * step <= high + step * 1e-9; i++) out.push(i * step);
  return out;
}
function lineChart(figure, name, runs) {
  const series = runs.map((r) => ({ id: r.run_id, ...(curveCache.get(r.run_id)[name] ?? { points: [], not_finite: 0 }) }));
  const bad = series.reduce((sum, s) => sum + s.not_finite, 0);
  const all = series.flatMap((s) => s.points);
  const title = `<figcaption>${esc(name)}</figcaption>${bad ? `<p class="note">${say`⚠ ${whole(bad)} samples were NaN or infinite and are not drawn.`}</p>` : ""}`;
  if (!all.length) { figure.innerHTML = `${title}<p class="note">${say`No finite samples.`}</p>`; return; }
  const W = 480, H = 230, L = 56, R = 12, T = 8, B = 36;
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const [a, b] of all) { x0 = Math.min(x0, a); x1 = Math.max(x1, a); y0 = Math.min(y0, b); y1 = Math.max(y1, b); }
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  const pad = (y1 - y0) * 0.05 || Math.abs(y1) * 0.05 || 1;
  y0 -= pad; y1 += pad;
  const x = (v) => L + (W - L - R) * (v - x0) / (x1 - x0), y = (v) => T + (H - T - B) * (y1 - v) / (y1 - y0);
  figure.innerHTML = `${title}<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${say`${esc(name)} against step`}">
    ${ticks(y0, y1).map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text class="soft" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${short(v)}</text>`).join("")}
    ${ticks(x0, x1).filter(Number.isInteger).map((v) => `<text class="soft" x="${x(v)}" y="${H - B + 16}" text-anchor="middle">${short(v)}</text>`).join("")}
    <text class="soft" x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">${say`step`}</text>
    ${series.map((s) => s.points.length === 1
      ? `<circle cx="${x(s.points[0][0])}" cy="${y(s.points[0][1])}" r="4" fill="var(--s${slots.get(s.id)})"/>`
      : `<polyline points="${s.points.map(([a, b]) => `${x(a).toFixed(1)},${y(b).toFixed(1)}`).join(" ")}" fill="none" stroke="var(--s${slots.get(s.id)})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`).join("")}
    <line class="cross" y1="${T}" y2="${H - B}" stroke="var(--ink-2)" visibility="hidden"/></svg>`;
  const svg = figure.querySelector("svg"), cross = figure.querySelector(".cross");
  svg.onpointermove = (e) => {
    const box = svg.getBoundingClientRect();
    const step = x0 + ((e.clientX - box.left) * W / box.width - L) / (W - L - R) * (x1 - x0);
    const rows = series.filter((s) => s.points.length).map((s) => {
      const p = s.points.reduce((a, b) => Math.abs(b[0] - step) < Math.abs(a[0] - step) ? b : a);
      return [p, s.id];
    });
    const at = x(rows[0][0][0]);
    cross.setAttribute("x1", at); cross.setAttribute("x2", at); cross.setAttribute("visibility", "visible");
    showTip(rows.map(([p, id]) => `${key(id)}${rows.length > 1 ? `${runName(runs.find((r) => r.run_id === id))}: ` : ""}${say`<b>${short(p[1])}</b> at step ${whole(p[0])}`}`).join("<br>"), e.clientX, e.clientY);
  };
  svg.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
}

// ---- a stored game, ply by ply; ``aside`` may add HTML about the position shown
function replayer(root, aside = () => "") {
  root.innerHTML = `<div class="table"><div class="card" data-at="board"></div><div>
    <p data-at="note" class="status" role="status"></p>
    <label class="note">${say`Ply`} <input data-at="ply" type="range" min="0" value="0" style="width:100%"></label>
    <div class="controls"><button type="button" data-at="back">${say`Back`}</button><button type="button" data-at="on">${say`Forward`}</button></div>
    <div data-at="aside"></div></div></div>`;
  const at = (name) => root.querySelector(`[data-at="${name}"]`);
  let game;
  const step = (by) => {
    at("ply").value = Number(at("ply").value) + by;
    const n = Number(at("ply").value), m = game.moves[n - 1];
    at("board").innerHTML = drawBoard(game.boards[n], { name: say`Replay`, marks: new Set(), last: n ? [Math.floor(m / 90), m % 90] : [] });
    const played = !n ? "" : n % 2 ? say`: Red played ${game.played[n - 1]}` : say`: Black played ${game.played[n - 1]}`;
    at("note").textContent = `${say`Ply ${n} of ${game.moves.length}`}${played}${n && n <= game.opening_plies ? ` (${say`opening`})` : ""}`;
    at("aside").innerHTML = aside(game, n);
  };
  at("ply").oninput = () => step(0);
  at("back").onclick = () => step(-1);
  at("on").onclick = () => step(1);
  return (found) => {
    game = found;
    at("ply").max = game.moves.length;
    at("ply").value = game.opening_plies;
    step(0);
  };
}

// ---- arena results, by player
// Registered weights are one player whatever the match; anything else is its full identity.
const who = (identity) => identity.match(/^MDL-\d{3}/)?.[0] ?? identity;
// An engine's file and memory settings are left out where names are shown; the record has them.
const brief = (identity) => identity.replace(/^uci:/, "").replace(/:nodes=(\d+)/, `, ${say`${"$1"} nodes`}`).replace(/:[A-Z]\w*=[^:]*/, "");
function pairings() {
  return data.runs.filter((r) => r.kind === "match").flatMap((r) =>
    Object.keys(r.summary).filter((k) => k.startsWith("strength/score/")).map((k) => {
      const [a, b] = k.split("/")[2].split("_against_").map(Number);
      return { run: r, a, b, score: r.summary[k], elo: r.summary[k.replace("score", "elo")] ?? null };
    }));
}
function showArena() {
  const all = pairings(), names = (p) => [p.run.factors.model_config[p.a], p.run.factors.model_config[p.b]];
  const players = [...new Set(all.flatMap(names).map(who))].sort((a, b) => b.startsWith("MDL-") - a.startsWith("MDL-") || a.localeCompare(b));
  const chosen = players.includes($("who").value) ? $("who").value : "";
  $("who").innerHTML = `<option value="">${say`Every player`}</option>` + players.map((p) => `<option value="${esc(p)}"${p === chosen ? " selected" : ""}>${esc(brief(p))}</option>`).join("");
  if (!all.length) {
    $("results").innerHTML = `<div class="card">${say`<b>No match recorded yet.</b> Each match played with <code>scripts/play_match.py</code> appears here under both its players: score, Elo difference, and every game to replay.`}</div>`;
    $("replay").innerHTML = "";
    return;
  }
  const minus = (s) => s && { ...s, value: -s.value, interval: s.interval && [-s.interval[1], -s.interval[0]] };
  const rest = (s) => ({ ...s, value: 1 - s.value, interval: s.interval && [1 - s.interval[1], 1 - s.interval[0]] });
  const rows = all.flatMap((p) => {
    const [first, second] = names(p);
    if (chosen && who(first) !== chosen && who(second) !== chosen) return [];
    const turned = chosen && who(first) !== chosen;  // seen from the chosen player
    return [{ ...p, us: turned ? second : first, them: turned ? first : second, score: turned ? rest(p.score) : p.score, elo: turned ? minus(p.elo) : p.elo }];
  });
  const range = (s, digits) => `${s.value.toFixed(digits)}${s.interval ? ` [${s.interval.map((v) => v.toFixed(digits)).join(", ")}]` : ""}`;
  $("results").innerHTML = `${eloChart(rows.filter((r) => r.elo), chosen)}
    <div class="scroll"><table><tr><th>${say`Player`}</th><th>${say`Against`}</th><th>${say`Score`}</th><th>${say`Elo difference`}</th><th class="num">${say`Pairs`}</th><th>${say`Experiment`}</th><th>${say`Played (UTC)`}</th><th>${say`Record`}</th><th></th></tr>${rows.map((r) => `<tr>
      <td title="${esc(r.us)}">${esc(brief(r.us))}</td><td title="${esc(r.them)}">${esc(brief(r.them))}</td><td>${range(r.score, 3)}</td><td>${r.elo ? range(r.elo, 0) : say`not bounded`}</td><td class="num">${r.score.n}</td>
      <td>${esc(r.run.experiment ?? "—")}${r.run.exploratory ? `, ${say`exploratory`}` : ""}</td><td>${time(r.run.started)}</td><td>${said(r.run.source)}</td>
      <td><button type="button" data-match="${esc(r.run.run_id)}" data-pair="${r.a},${r.b}">${say`Games`}</button></td></tr>`).join("")}</table></div>
    <p class="note">${say`Brackets hold the 95% interval; a pair is one opening played with both colours. A one-sided score bounds no Elo difference. Exploratory matches support no claim.`}</p>`;
}
function eloChart(rows, chosen) {
  if (!chosen || !rows.length) return "";
  const W = 720, L = 260, R = 60, row = 30, H = rows.length * row + 40;
  const reach = Math.max(50, ...rows.flatMap((r) => (r.elo.interval ?? [r.elo.value]).map(Math.abs))) * 1.08;
  const x = (v) => L + (W - L - R) * (v + reach) / (2 * reach);
  return `<figure class="card"><figcaption>${say`Elo difference of ${esc(brief(chosen))} to each opponent, with 95% interval`}</figcaption>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${say`Elo difference`}">${ticks(-reach, reach).map((v) => `<line x1="${x(v)}" x2="${x(v)}" y1="0" y2="${H - 34}" stroke="var(${v ? "--grid" : "--axis"})"/><text class="soft" x="${x(v)}" y="${H - 18}" text-anchor="middle">${v}</text>`).join("")}
    ${rows.map((r, i) => {
      const y = i * row + 15, full = brief(r.them), name = full.length > 38 ? full.slice(0, 37) + "…" : full;
      const [low, high] = r.elo.interval ?? [r.elo.value, r.elo.value];
      return `<g data-tip="${esc(`<b>${esc(r.them)}</b><br>${r.elo.value.toFixed(0)} Elo [${low.toFixed(0)}, ${high.toFixed(0)}], ${say`${r.score.n} pairs`}`)}"><rect x="0" y="${y - 15}" width="${W}" height="${row}" fill="transparent"/><text x="${L - 10}" y="${y + 4}" text-anchor="end">${esc(name)}</text>
        <line x1="${x(low)}" x2="${x(high)}" y1="${y}" y2="${y}" stroke="var(--s1)" stroke-width="2"/><circle cx="${x(r.elo.value)}" cy="${y}" r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/></g>`;
    }).join("")}<text class="soft" x="${x(0)}" y="${H - 3}" text-anchor="middle">${say`Elo; right of 0 is better`}</text></svg></figure>`;
}
$("who").addEventListener("change", showArena);
$("results").addEventListener("click", async (e) => {
  const at = e.target.closest("[data-match]");
  if (!at) return;
  const run = data.runs.find((r) => r.run_id === at.dataset.match), [a, b] = at.dataset.pair.split(",").map(Number);
  const names = run.factors.model_config;
  try {
    const games = (await get(`/api/match?run=${run.run_id}`)).map((g, i) => ({ ...g, i })).filter((g) => (g.red === a && g.black === b) || (g.red === b && g.black === a));
    const count = (f) => games.filter(f).length, won = (p, g) => g.outcome === (g.red === p ? 1 : 2);
    const reasons = {};
    for (const g of games) reasons[g.ending] = (reasons[g.ending] ?? 0) + 1;
    const wins = count((g) => won(a, g)), draws = count((g) => g.outcome === 3), losses = count((g) => won(b, g));
    const red = (100 * (count((g) => g.outcome === 1) + draws / 2) / games.length).toFixed(0);
    $("replay").innerHTML = `<h3>${say`${esc(brief(names[a]))} against ${esc(brief(names[b]))}`}</h3>
      <p>${say`${games.length} games: ${wins} won, ${draws} drawn, ${losses} lost by the first. Red scored ${red}%.`} ${Object.entries(reasons).map(([k, n]) => `${esc(saidEach(k, ": "))} ${n}`).join("; ")}.</p>
      <div class="controls"><label>${say`Game`}<select id="game-pick">${games.map((g) => `<option value="${g.i}">${g.i + 1}: ${say`opening ${g.opening + 1}`}, ${g.red === a ? say`first player Red` : say`second player Red`}, ${esc(saidEach(g.ending, ": "))}, ${say`${g.plies} plies`}</option>`).join("")}</select></label></div>
      <div id="replay-view"></div>`;
    const show = replayer($("replay-view"));
    const load = async () => show(await get(`/api/game?run=${run.run_id}&game=${$("game-pick").value}`));
    $("game-pick").onchange = load;
    await load();
  } catch (error) { $("replay").innerHTML = `<p class="note">${say`These games cannot be shown: ${esc(error.message)}`}</p>`; }
});

// ---- datasets: one lot at a time, one tab at a time
const LOT_TABS = { overview: say`Overview`, generation: say`Generation`, schema: say`Schema`, coverage: say`Coverage`, labels: say`Labels`, games: say`Games` };
const percent = (part, all) => `${(100 * part / all).toFixed(1)}%`;
const tile = (name, value, sub) => `<div class="card"><span>${name}</span><b>${value}</b><span>${sub}</span></div>`;
const facts = (rows) => `<div class="scroll"><table class="facts">${rows.map(([name, value]) => `<tr><th scope="row">${name}</th><td>${value}</td></tr>`).join("")}</table></div>`;
const linked = (text) => esc(text).replace(/https?:\/\/[^\s)]+/g, (url) => `<a href="${url}">${url}</a>`);
const lotBytes = (lot) => lot.files.reduce((sum, f) => sum + f.bytes, 0);
const lotName = (lot) => lot.id.slice(0, 7);
const lotFigures = new Map();
let lotDrawing = 0;

async function showLot(asked, tab) {
  const turn = ++lotDrawing, lots = data.datasets.lots;
  if (!lots.length) { $("lot-view").innerHTML = `<div class="card">${say`No dataset is registered yet.`}</div>`; return; }
  const lot = lots.find((l) => lotName(l) === asked) ?? lots.at(-1);
  if (!(tab in LOT_TABS)) tab = "overview";
  $("lots").innerHTML = lots.map((l) => `<a class="card" href="#data/${lotName(l)}/${tab}"${l === lot ? ' aria-current="true"' : ""}>
    <b>${esc(l.id)}</b><span>${say`${short(l.counts.positions)} positions in ${whole(l.counts.games)} games`}</span>
    <span>${esc(l.generated_by?.engine_identity ?? l.kind)}${l.generated_by?.config?.nodes ? `, ${say`${whole(l.generated_by.config.nodes)} nodes per move`}` : ""}</span></a>`).join("");
  $("lot-tabs").innerHTML = Object.entries(LOT_TABS).map(([name, text]) =>
    `<a href="#data/${lotName(lot)}/${name}"${name === tab ? ' aria-current="page"' : ""}>${text}</a>`).join("");
  const row = $("lot-tabs"), open = row.querySelector("[aria-current]");  // in view on a narrow screen
  row.scrollLeft = open.offsetLeft - row.offsetLeft - (row.clientWidth - open.offsetWidth) / 2;
  const view = $("lot-view");
  if (tab === "games") { showLotGames(view, lot); return; }
  try {
    if (!lotFigures.has(lot.id)) {
      view.innerHTML = `<p class="note">${say`Counting the files of ${esc(lot.id)}…`}</p>`;
      lotFigures.set(lot.id, await get(`/api/lot?id=${lot.id}`));
    }
    if (turn !== lotDrawing) return;  // another tab was opened meanwhile
    view.innerHTML = { overview: lotOverview, generation: lotGeneration, schema: lotSchema, coverage: lotCoverage, labels: lotLabels }[tab](lot, lotFigures.get(lot.id));
  } catch (error) {
    if (turn === lotDrawing) view.innerHTML = `<p class="note">${say`This dataset cannot be shown: ${esc(error.message)}`}</p>`;
  }
}

function lotOverview(lot, f) {
  const c = lot.counts, bytes = lotBytes(lot);
  const recipes = data.datasets.recipes.filter((r) => r.lots.some((l) => l.id === lot.id));
  return `<div class="tiles">
      ${tile(say`Games`, whole(c.games), say`half of them end within ${whole(f.length_quantiles[1])} plies`)}
      ${tile(say`Positions`, short(c.positions), say`${percent(c.unique_positions, c.positions)} unique`)}
      ${tile(say`Labelled positions`, short(c.labelled_positions), say`${percent(c.labelled_positions, c.positions)} of all`)}
      ${tile(say`Size on disk`, `${short(bytes)}B`, say`${(bytes / c.positions).toFixed(1)} bytes per position`)}
      ${tile(say`CPU time`, say`${lot.cost.cpu_hours.toFixed(1)} hours`, say`${(lot.cost.cpu_hours * 3.6e6 / c.labelled_positions).toFixed(1)} ms per label`)}
    </div>
    ${facts([
      [say`Kind`, say`<code>${esc(lot.kind)}</code>, for ${esc(lot.purpose)}`],
      [say`Teacher`, esc(lot.teacher ?? say`none`)],
      [say`Source and licence`, linked(lot.source)],
      [say`Notes`, esc(lot.notes)],
      [say`Overlap with evaluation`, esc(lot.leakage_check)],
      [say`Used by recipes`, recipes.map((r) => `<a href="/doc/${r.path}">${esc(r.id)}</a>: ${say`1 game in ${r.split.validation_every} held out; augmentation:`} ${r.augmentation.map((a) => say`${esc(a.method)} on ${percent(a.share, 1)} of samples`).join(", ") || say`none`}`).join("<br>") || say`none yet`],
      ["Manifest", `<a href="/doc/${lot.path}">${esc(lot.path)}</a>`],
    ])}`;
}

const SETTINGS = {  // config key -> name shown, how the value reads, what it does
  nodes: [say`Nodes per move`, whole, say`The search budget. The engine stops after about this many nodes, whatever depth that reaches.`],
  multipv: [say`Candidate lines (MultiPV)`, String, say`Lines scored per position. They share the nodes, so more lines make each one weaker.`],
  random_plies: [say`Random opening plies`, String, say`Uniformly random legal moves before the engine takes over; odd-numbered games get one more, so each side starts equally often.`],
  balance_cp: [say`Opening balance`, (v) => v === null ? say`any opening` : say`within ${v} centipawns`, say`An opening is redrawn until the engine's first score is this close to level.`],
  max_plies: [say`Longest game`, (v) => say`${v} plies`, say`A game still open here is adjudicated a draw.`],
  games: [say`Games`, whole, say`Number of games asked for.`],
  seed: [say`Seed`, String, say`Fixes the random openings, and with them every game.`],
  workers: [say`Parallel processes`, String, say`Changes the time taken, not the games.`],
};
function lotGeneration(lot) {
  const made = lot.generated_by, config = made.config ?? {}, options = config.engine_options ?? {};
  const limits = Object.keys(options).filter((name) => /skill|elo|strength/i.test(name));
  const rows = Object.entries(SETTINGS).filter(([name]) => name in config)
    .map(([name, [text, show, why]]) => [text, esc(show(config[name])), why]);
  if (config.nodes) rows.splice(1, 0,
    [say`Search depth`, say`not fixed, not recorded`, say`It follows from the nodes: deeper in simple positions, shallower in complex ones.`],
    [say`Difficulty`, limits.length ? esc(limits.map((n) => `${n} ${options[n]}`).join(", ")) : say`no handicap set`,
      limits.length ? say`The engine was told to play below its strength.` : say`No option that weakens the engine was given; the nodes alone limit it.`]);
  rows.push(...Object.entries(options).map(([name, value]) => [say`Engine option ${esc(name)}`, esc(value), { Threads: say`Search threads per process.`, Hash: say`Memory for remembered positions, in MB; cleared for every game.`, EvalFile: say`The engine's evaluation network.` }[name] ?? ""]));
  const opening = "random_plies" in config, steps = [];
  if (opening) steps.push(say`<b>Open.</b> Play ${config.random_plies} or ${config.random_plies + 1} random plies.`
    + ` ${config.balance_cp ? say`Redraw until the position is within ${config.balance_cp} centipawns of level.` : say`The position is kept however unbalanced it is.`}`);
  if (config.nodes) steps.push(...config.multipv > 1 ? [
    say`<b>Search.</b> For each move the engine searches about ${whole(config.nodes)} nodes, shared between ${config.multipv} candidate lines.`,
    say`<b>Label.</b> Its move is played, and its scores and candidate moves are stored with the position.`,
  ] : [
    say`<b>Search.</b> For each move the engine searches about ${whole(config.nodes)} nodes.`,
    say`<b>Label.</b> Its move is played, and its score is stored with the position.`,
  ]);
  if (config.max_plies) steps.push(say`<b>End.</b> Our rules engine decides when the game is over and who won; at ${config.max_plies} plies it is called a draw.`);
  return `${steps.length ? `<h3>${say`How a game is made`}</h3><ol class="steps">${steps.map((s) => `<li>${s}</li>`).join("")}</ol>` : ""}
    <h3>${say`Settings`}</h3><div class="scroll"><table><tr><th>${say`Setting`}</th><th>${say`Value`}</th><th>${say`What it does`}</th></tr>${rows.map(([a, b, c]) => `<tr><td>${a}</td><td><b>${b}</b></td><td>${c}</td></tr>`).join("")}</table></div>
    <h3>${say`Provenance`}</h3>${facts([
      [say`Engine`, esc(made.engine_identity ?? say`none`)],
      [say`Command`, `<code>${esc(made.command)}</code>`],
      ["Commit", `<code>${esc(made.commit)}</code>${made.exploratory ? say`, with uncommitted changes` : say`, clean tree`}`],
      [say`Time`, say`${(lot.cost.wall_seconds / 60).toFixed(0)} minutes on ${lot.cost.workers} processes; CPU-hours are the two multiplied`],
    ])}`;
}

const FILES = {
  "format.json": [say`the lot`, say`Schema name, counts and columns; written last, so a lot without it is unfinished`],
  "games.bin": [say`game`, say`Outcome (u8), reason (u8), number of plies (u16), start position (i32, −1 for the usual one)`],
  "moves.bin": [say`ply`, say`The move played (u16): from × 90 + to, with a square as rank × 9 + file`],
  "starts.bin": [say`game`, say`Packed start positions; empty when every game begins from the usual one`],
};
function lotSchema(lot) {
  const total = lotBytes(lot), columns = lot.format.columns;
  const about = (name) => {
    if (FILES[name]) return FILES[name];
    const [scope, column] = name.split(".");
    const meaning = lot.labels[`${scope}.${column}`] ?? "";
    return [said(scope), `${esc(meaning)} (<code>${esc(columns[scope]?.[column] ?? "?")}</code>)`];
  };
  return `<p class="lead"><code>${esc(lot.schema)}</code>: ${say`a game is stored as its moves, and a position is rebuilt by replaying them. Files are flat little-endian arrays.`}</p>
    <div class="scroll"><table><tr><th>${say`File`}</th><th>${say`One item per`}</th><th>${say`Contents`}</th><th class="num">${say`Bytes`}</th><th class="num">${say`Share`}</th><th>SHA-256</th></tr>${lot.files.map((file) => {
      const [per, text] = about(file.name);
      return `<tr><td><code>${esc(file.name)}</code></td><td>${esc(per)}</td><td>${text}</td><td class="num">${whole(file.bytes)}</td><td class="num">${percent(file.bytes, total)}</td><td title="${file.sha256}"><code>${file.sha256.slice(0, 10)}…</code></td></tr>`;
    }).join("")}</table></div>
    <h3>${say`What each item carries`}</h3>${facts(Object.entries(lot.labels).map(([name, text]) => [`<code>${esc(name)}</code>`, esc(text)]))}
    ${facts([[say`Unit`, say`${esc(said(lot.unit))}, so models that read a history can use it`], [say`Stored augmentation`, (lot.augmentation ?? []).map(esc).join(", ") || say`none; it is applied while reading`], [say`Content hash`, `<code>${esc(lot.content_hash)}</code>`]].slice(lot.unit === "game" ? 0 : 1))}
    <p>${say`Full specification:`} <a href="/doc/data/README.md">data/README.md</a></p>`;
}

const RESULTS = { 1: [say`Red wins`, "var(--s8)"], 3: [say`Draw`, "var(--axis)"], 2: [say`Black wins`, "var(--ink)"] };
const legend = (items) => `<p class="legend">${items.map(([name, colour]) => `<span><i class="key" style="background:${colour}"></i>${name}</span>`).join("")}</p>`;
// Vertical bars. A bin is { name, parts: [[value, colour], ...], tip, tick: text under it or none }.
function histogram(name, axis, bins, show = short) {
  const W = 480, H = 220, L = 52, R = 8, T = 10, B = 38, total = (b) => b.parts.reduce((sum, [v]) => sum + v, 0);
  const most = Math.max(...bins.map(total)) || 1, wide = (W - L - R) / bins.length;
  const y = (v) => T + (H - T - B) * (1 - v / most);
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${name}">
    ${ticks(0, most).map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(${v ? "--grid" : "--axis"})"/><text class="soft" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${show(v)}</text>`).join("")}
    ${bins.map((bin, i) => {
      let under = 0;
      const x = L + i * wide, last = bin.parts.findLastIndex(([v]) => v > 0);
      return `<g data-tip="${esc(bin.tip)}"><rect x="${x}" y="${T}" width="${wide}" height="${H - T - B}" fill="transparent"/>${bin.parts.map(([v, fill], k) => {
        const low = y(under), high = y(under += v), tall = Math.max(0, low - high - (k < last ? 1 : 0)), w = wide - 2;
        const r = k === last ? Math.min(3, tall, w / 2) : 0;
        return tall ? `<path d="M${x + 1} ${low}v${r - tall}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}v${tall - r}z" fill="${fill}"/>` : "";
      }).join("")}${bin.tick === undefined ? "" : `<text class="soft" x="${x + wide / 2}" y="${H - B + 16}" text-anchor="middle">${bin.tick}</text>`}</g>`;
    }).join("")}<text class="soft" x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${axis}</text></svg>`;
}
const chart = (title, note, body, head, rows) => `<figure class="card"><figcaption>${title}</figcaption>${body}<p class="note">${note}</p>
  <details><summary>${say`Table`}</summary><div class="scroll"><table><tr>${head.map((h, i) => `<th${i ? ' class="num"' : ""}>${h}</th>`).join("")}</tr>${rows.map((row) => `<tr>${row.map((cell, i) => `<td${i ? ' class="num"' : ""}>${cell}</td>`).join("")}</tr>`).join("")}</table></div></details></figure>`;

function lotCoverage(lot, f) {
  const c = lot.counts, games = c.games, by = { 1: 0, 2: 0, 3: 0 };
  for (const e of f.endings) by[e.outcome] = (by[e.outcome] ?? 0) + e.games;
  const lengths = f.lengths.map((n, i) => {
    const from = i * f.length_band, name = `${from}–${from + f.length_band - 1}`;
    return { name, n, parts: [[n, "var(--s1)"]], tick: i % 3 ? undefined : from, tip: say`<b>${whole(n)} games</b><br>${name} plies` };
  });
  const pieces = f.pieces.map((n, i) => ({ name: i, n, parts: [[n, "var(--s1)"]], tick: i % 5 ? undefined : i, tip: say`<b>${whole(n)} positions</b> (${percent(n, c.positions)})<br>${i} pieces on the board` })).slice(2);
  const most = f.endings[0].games;
  return `<div class="tiles">
      ${tile(say`Unique positions`, percent(c.unique_positions, c.positions), say`${whole(c.positions - c.unique_positions)} repeats; mirror images count as different`)}
      ${f.openings === undefined ? "" : tile(say`Different openings`, whole(f.openings), say`boards where the engine took over, in ${whole(f.opened)} games`)}
      ${tile(say`Drawn games`, percent(by[3], games), say`Red won ${percent(by[1], games)}, Black ${percent(by[2], games)}`)}
      ${tile(say`Game length`, say`${whole(f.length_quantiles[1])} plies`, say`median; 80% lie between ${whole(f.length_quantiles[0])} and ${whole(f.length_quantiles[2])}`)}
    </div>
    <div class="card"><b>${say`How the games ended`}</b>${legend(Object.values(RESULTS))}
      <div class="scroll"><table><tr><th>${say`Ending`}</th><th class="num">${say`Games`}</th><th class="num">${say`Share`}</th><th style="width:45%"></th></tr>${f.endings.map((e) => `<tr><td>${esc(saidEach(e.text, ": "))}</td><td class="num">${whole(e.games)}</td><td class="num">${share(e.games, games)}</td>
        <td><div style="height:14px;margin-top:4px;border-radius:0 4px 4px 0;min-width:2px;width:${100 * e.games / most}%;background:${RESULTS[e.outcome]?.[1] ?? "var(--axis)"}"></div></td></tr>`).join("")}</table></div></div>
    <div class="two">
      ${chart(say`Length of the games`, say`Bands of ${f.length_band} plies.`, histogram(say`Length of the games`, say`plies`, lengths), [say`Plies`, say`Games`], lengths.map((b) => [b.name, whole(b.n)]))}
      ${chart(say`Phase of the game`, say`Pieces left on the board: 32 at the start, few in an endgame.`, histogram(say`Phase of the game`, say`pieces on the board`, pieces), [say`Pieces`, say`Positions`], pieces.map((b) => [b.name, whole(b.n)]))}
    </div>`;
}

function lotLabels(lot, f) {
  if (!f.score_bands) return `<div class="card">${say`This dataset holds no teacher scores.`}</div>`;
  const edge = f.score_edge, step = f.score_band, end = f.score_bands.length - 1;
  const bands = f.score_bands.map((wdl, i) => {
    const from = -edge + (i - 1) * step, n = wdl[0] + wdl[1] + wdl[2];
    const name = i === 0 ? say`below −${edge}` : i === end ? say`${edge} or more` : say`${from} to ${from + step - 1}`.replaceAll("-", "−");
    return { name, wdl, n, tick: i === 0 || i === end || (i - 1) % 5 ? undefined : String(from).replace("-", "−") };
  });
  const kinds = [[say`Won`, "var(--s1)"], [say`Drawn`, "var(--axis)"], [say`Lost`, "var(--s2)"]];
  const spread = bands.map((b) => ({ ...b, parts: [[b.n, "var(--s1)"]], tip: say`<b>${whole(b.n)} positions</b> (${percent(b.n, f.labelled)})<br>score ${b.name}` }));
  const result = bands.map((b) => ({ ...b, parts: b.wdl.map((v, k) => [b.n ? v / b.n : 0, kinds[k][1]]), tip: `${say`score ${b.name}`}<br>${kinds.map(([k], j) => `<b>${b.n ? percent(b.wdl[j], b.n) : "—"}</b> ${k.toLowerCase()}`).join("<br>")}` }));
  const lines = f.lines.length > 2;
  const quality = lot.quality, played = quality.top_line_is_not_the_move_played;
  const absent = `<b>${say`Not in the manifest`}</b>`;
  return `<div class="tiles">
      ${tile(say`Labelled`, percent(f.labelled, lot.counts.positions), say`the random opening plies have no label`)}
      ${tile(say`Close to level`, percent(f.level, f.labelled), say`score within ${step} centipawns of 0`)}
      ${lines ? tile(say`All ${f.lines.length - 1} candidates present`, percent(f.lines.at(-1), f.labelled), say`fewer when there are few legal moves, or the search was cut off`) : ""}
      ${played === undefined ? "" : tile(say`Top line not played`, percent(played, f.labelled), say`the engine's final choice was another move`)}
    </div>
    <div class="two">
      ${chart(say`Teacher's score`, say`Centipawns, for the side to move. The outer bars hold everything beyond ±${edge}, forced mates included.`, histogram(say`Teacher's score`, say`score`, spread), [say`Score`, say`Positions`], bands.map((b) => [b.name, whole(b.n)]))}
      ${chart(say`Does the score foretell the result?`, say`How the game ended for the side to move. Both sides are the teacher itself, and positions of one game are not independent.`, legend(kinds) + histogram(say`Does the score foretell the result?`, say`score`, result, (v) => `${Math.round(100 * v)}%`), [say`Score`, ...kinds.map(([k]) => k)], bands.map((b) => [b.name, ...b.wdl.map((v) => b.n ? percent(v, b.n) : "—")]))}
    </div>
    <h3>${say`What is known about quality`}</h3>
    ${facts([
      [say`Duplicates`, say`${percent(quality.duplicate_rate, 1)} of positions`],
      [say`Overlap with evaluation`, esc(lot.leakage_check)],
      [say`Label noise`, `${absent}; ${say`small trials are in the notes below`}`],
      [say`Teacher's Elo at this setting`, absent],
      [say`Yield: strength of a model trained on it`, absent],
    ])}
    <p class="note">${say`Yield is the measure that counts here (<a href="/doc/docs/COMPUTE.md">docs/COMPUTE.md</a>, section 8); the others only explain it.`}</p>
    <details><summary>${say`Open question Q-003: trials on these labels`}</summary><div class="prose">${data.datasets.notes}</div></details>`;
}

function showLotGames(view, lot) {
  const count = lot.counts.games;
  view.innerHTML = `<form class="controls"><label>${say`Game, 1 to ${whole(count)}`}<input type="number" name="game" min="1" max="${count}" value="1" required></label>
    <button type="submit">${say`Show`}</button><button type="button" name="any">${say`Random game`}</button></form>
    <p class="note" role="status"></p><div></div>`;
  const form = view.querySelector("form"), note = view.querySelector(".note"), input = form.elements.game;
  const score = (v) => Math.abs(v) > 31000 ? (v > 0 ? say`forced mate, winning` : say`forced mate, losing`) : `${v > 0 ? "+" : ""}${v}`.replace("-", "−");
  const show = replayer(view.lastElementChild, (g, n) => {
    if (n === g.moves.length) return `<p class="note">${say`End of the game.`} ${esc(saidEach(g.ending, ": "))}.</p>`;
    if (!g.lines[n].length) return `<p class="note">${say`Next: ${g.played[n]}, with no label.`}</p>`;
    return `<h3>${say`Teacher's label here`}</h3><table><tr><th>${say`Move`}</th><th>${say`Score for the side to move`}</th></tr>${g.lines[n].map((l) => `<tr><td>${l.move ?? "—"}${l.move === g.played[n] ? ` (${say`played`})` : ""}</td><td>${score(l.score)}</td></tr>`).join("")}</table>`;
  });
  let turn = 0;
  const load = async () => {
    const mine = ++turn;
    try {
      const game = await get(`/api/lot_game?id=${lot.id}&game=${Number(input.value) - 1}`);
      if (mine !== turn) return;
      note.textContent = `${saidEach(game.ending, ": ")}, ${say`${game.moves.length} plies`}.`;
      show(game);
    } catch (error) { note.textContent = say`This game cannot be shown: ${error.message}`; }
  };
  form.onsubmit = (e) => { e.preventDefault(); load(); };
  form.elements.any.onclick = () => { input.value = 1 + Math.floor(Math.random() * count); load(); };
  load();
}

// ---- the machine: the server samples it all the time, the page asks for what is new while in view
let samples = [], memoryTotal = null, sampleEvery = 2, cores = [];  // cores: name and place in a sample
let pointed = null;  // where the pointer rests on the charts, kept across redraws
const GB = 2 ** 30;
const METERS = {  // name, colour, value of a sample, how a value reads, top of the axis
  cpu: ["CPU", "var(--s1)", (s) => s.cpu, (v) => `${v.toFixed(0)}%`, () => 100],
  gpu: ["GPU", "var(--s2)", (s) => s.gpu, (v) => `${v.toFixed(0)}%`, () => 100],
  memory: [say`Memory`, "var(--s3)", (s) => s.memory === null ? null : s.memory / GB, (v) => `${v.toFixed(1)} GB`, () => memoryTotal / GB],
};
const clock = (t, seconds) => new Date(t * 1000).toLocaleTimeString("en-GB", seconds ? {} : { hour: "2-digit", minute: "2-digit" });

function showBusy() {
  const now = samples.at(-1);
  $("busy").hidden = !now;
  if (!now) return;
  $("busy").innerHTML = Object.values(METERS).map(([name, , value, , top]) => {
    const part = value(now) === null || !top() ? null : Math.round(100 * value(now) / top());
    return `<span>${name} <b>${part === null ? "–" : part + "%"}</b><i style="--busy:${part ?? 0}%"></i></span>`;
  }).join("");
}

function drawMachine() {
  const root = $("machine-charts"), last = samples.at(-1);
  if (!last) { root.innerHTML = `<p class="note">${say`Waiting for the first sample.`}</p>`; return; }
  const span = Number($("span").value), x1 = last.time, x0 = x1 - span;
  const W = Math.max(320, root.clientWidth - 34), H = 170, L = 52, R = 12, T = 8, B = 24;
  const x = (t) => L + (W - L - R) * (t - x0) / span;
  const step = Math.max(sampleEvery, span / 450);  // seconds per drawn point
  const every = [60, 300, 600, 1800, 3600].find((s) => (W - L - R) * s / span >= 70) ?? 7200;
  const offset = new Date(x1 * 1000).getTimezoneOffset() * 60, times = [];  // round times on the local clock
  for (let t = Math.ceil((x0 - offset) / every) * every + offset; t <= x1; t += every) times.push(t);
  const shown = samples.filter((s) => s.time >= x0);
  root.innerHTML = Object.entries(METERS).map(([id, [name, colour, value, read, top]]) => {
    const good = shown.filter((s) => value(s) !== null);
    if (!good.length || !top()) return `<figure class="card"><figcaption>${name}</figcaption><p class="note">${say`Cannot be read on this machine.`}</p></figure>`;
    const buckets = new Map();
    for (const s of good) {
      const k = Math.floor(s.time / step), at = buckets.get(k) ?? { time: 0, sum: 0, n: 0 };
      buckets.set(k, { time: at.time + s.time, sum: at.sum + value(s), n: at.n + 1 });
    }
    const points = [...buckets.values()].map((p) => [p.time / p.n, p.sum / p.n]);
    const y = (v) => T + (H - T - B) * (1 - v / top());
    // a gap in the samples, when the machine slept, is left open
    const lines = [[]];
    points.forEach((p, i) => { if (i && p[0] - points[i - 1][0] > 3 * step + 4) lines.push([]); lines.at(-1).push(p); });
    const path = (l) => l.map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    const all = good.map(value), mean = all.reduce((a, b) => a + b, 0) / all.length;
    const extra = id === "memory" ? `${say` of ${(top()).toFixed(0)} GB`}${last.swap === null ? "" : ` · ${say`swap ${(last.swap / GB).toFixed(1)} GB`}`}` : "";
    return `<figure class="card" data-meter="${id}"><figcaption>${name} <span class="note">${say`now ${value(last) === null ? "–" : read(value(last))}`}${extra} · ${say`average ${read(mean)}`} · ${say`highest ${read(Math.max(...all))}`}</span></figcaption>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${say`${name} over time`}">
      ${[0, .25, .5, .75, 1].map((f) => f * top()).map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(${v ? "--grid" : "--axis"})"/><text class="soft" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${id === "memory" ? `${Number(v.toFixed(1))} GB` : `${v}%`}</text>`).join("")}
      ${times.map((t) => `<text class="soft" x="${x(t)}" y="${H - 5}" text-anchor="${x(t) > W - R - 18 ? "end" : x(t) < L + 18 ? "start" : "middle"}">${clock(t)}</text>`).join("")}
      ${lines.map((l) => l.length === 1 ? `<circle cx="${x(l[0][0])}" cy="${y(l[0][1])}" r="2" fill="${colour}"/>` : `<polygon points="${x(l[0][0])},${y(0)} ${path(l)} ${x(l.at(-1)[0])},${y(0)}" fill="${colour}" opacity=".1"/><polyline points="${path(l)}" fill="none" stroke="${colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`).join("")}
      <line class="cross" y1="${T}" y2="${H - B}" stroke="var(--ink-2)" visibility="hidden"/></svg></figure>`;
  }).join("");
  root.querySelector('[data-meter="cpu"]')?.insertAdjacentHTML("afterend", coreMap(shown, { W, L, R, x, span, times }));
  if (pointed) pointAt(pointed);
  function pointAt([px, py]) {
    const svg = document.elementFromPoint(px, py)?.closest?.("#machine-charts svg");
    if (!svg) { pointed = null; tip.hidden = true; return; }
    const box = svg.getBoundingClientRect(), t = x0 + ((px - box.left) * W / box.width - L) / (W - L - R) * span;
    const near = shown.reduce((a, b) => Math.abs(b.time - t) < Math.abs(a.time - t) ? b : a);
    for (const line of root.querySelectorAll(".cross")) {
      line.setAttribute("x1", x(near.time)); line.setAttribute("x2", x(near.time)); line.setAttribute("visibility", "visible");
    }
    const core = svg.dataset.rows && cores[Math.floor(((py - box.top) * W / box.width - CORE_TOP) / CORE_ROW)];
    showTip(`${clock(near.time, true)}<br>${core ? `${say`core ${core.name}`} <b>${near.cores[core.at].toFixed(0)}%</b><br>` : ""}${Object.values(METERS).map(([name, colour, value, read]) =>
      `<i class="key" style="background:${colour}"></i>${name} <b>${value(near) === null ? "–" : read(value(near))}</b>`).join("<br>")}`, px, py);
  }
  root.onpointermove = (e) => { pointed = [e.clientX, e.clientY]; pointAt(pointed); };
  root.onpointerleave = () => {
    pointed = null; tip.hidden = true;
    for (const line of root.querySelectorAll(".cross")) line.setAttribute("visibility", "hidden");
  };
}
$("span").addEventListener("change", drawMachine);

// every core a row, time to the right, darker is busier
const CORE_ROW = 20, CORE_TOP = 4;
function coreMap(shown, { W, L, R, x, span, times }) {
  if (!cores.length) return "";
  const H = CORE_TOP + cores.length * CORE_ROW + 24, last = shown.at(-1).cores;
  const step = Math.max(2 * sampleEvery, span / 150), columns = new Map();
  for (const s of shown) {
    const k = Math.floor(s.time / step);
    columns.set(k, [...(columns.get(k) ?? []), s.cores]);
  }
  const wide = (W - L - R) * step / span;
  const cells = [...columns].flatMap(([k, all]) => cores.map((c, row) => {
    const busy = all.reduce((sum, one) => sum + one[c.at], 0) / all.length;
    const left = Math.max(L, x(k * step)), right = Math.min(W - R, x(k * step) + wide);
    return `<rect x="${left.toFixed(1)}" y="${CORE_TOP + row * CORE_ROW + 1}" width="${(right - left).toFixed(1)}" height="${CORE_ROW - 2}" fill="var(--s1)" opacity="${(busy / 100).toFixed(2)}"/>`;
  }));
  const kinds = cores.some((c) => c.kind) ? ` · ${say`P: performance core, E: efficiency core`}` : "";
  return `<figure class="card" data-meter="cores"><figcaption>${say`CPU cores`} <span class="note">${say`darker is busier; the number is now`}${kinds}</span></figcaption>
    <svg data-rows="1" viewBox="0 0 ${W} ${H}" role="img" aria-label="${say`Use of every CPU core over time`}">
    <rect x="${L}" y="${CORE_TOP}" width="${W - L - R}" height="${cores.length * CORE_ROW}" fill="var(--plane)"/>${cells.join("")}
    ${cores.map((c, row) => `<text class="soft" x="0" y="${CORE_TOP + row * CORE_ROW + 14}">${c.name}</text><text x="${L - 6}" y="${CORE_TOP + row * CORE_ROW + 14}" text-anchor="end">${last[c.at].toFixed(0)}</text>`).join("")}
    ${times.map((t) => `<text class="soft" x="${x(t)}" y="${H - 5}" text-anchor="${x(t) > W - R - 18 ? "end" : x(t) < L + 18 ? "start" : "middle"}">${clock(t)}</text>`).join("")}
    <line class="cross" y1="${CORE_TOP}" y2="${H - 24}" stroke="var(--ink-2)" visibility="hidden"/></svg></figure>`;
}

async function followMachine() {
  if (!document.hidden) {
    const fresh = await get(`/api/machine?since=${samples.at(-1)?.time ?? 0}`).catch(() => null);
    if (fresh) {
      memoryTotal = fresh.memory_total; sampleEvery = fresh.every;
      const kinds = fresh.core_kinds, count = {};
      if (fresh.samples.length) cores = fresh.samples[0].cores.map((_, at) => ({ at, kind: kinds[at] ?? "" }))
        .sort((a, b) => b.kind.localeCompare(a.kind) || a.at - b.at)  // performance cores first
        .map((c) => ({ ...c, name: `${c.kind || "#"}${count[c.kind] = (count[c.kind] ?? 0) + 1}` }));
      samples = [...samples, ...fresh.samples].slice(-6 * 3600 / sampleEvery);
      showBusy();
      if (shownPage === "machine" && fresh.samples.length) drawMachine();
    } else $("busy").hidden = true;  // server stopped: an old number would read as a new one
  }
  setTimeout(followMachine, 2000);
}
followMachine();

// ---- one section at a time, named by the address: #runs, #data/LOT-001/labels
const PARTS = {  // part of the site -> its pages, by section id
  overview: { overview: say`Overview` },
  model: { model: say`Architecture`, data: say`Data`, runs: say`Runs` },
  experiment: { experiment: say`Plans`, ideas: say`Proposed improvements`, arena: say`Match results` },
  play: { play: say`Play` },
  machine: { machine: say`Machine` },
};
let shownPage = null;
function route() {
  const [asked, ...rest] = location.hash.slice(1).split("/");
  const [part, pages] = Object.entries(PARTS).find(([, inside]) => asked in inside)
    ?? Object.entries(PARTS)[asked === "position" ? 1 : 0];  // #position is now in the model's page
  const page = asked in pages ? asked : part;
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== page;
  for (const a of document.querySelectorAll(".bar nav a"))
    a.hash === `#${part}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  $("pages").hidden = Object.keys(pages).length < 2;
  $("pages").innerHTML = Object.entries(pages).map(([id, name]) =>
    `<a href="#${id}"${id === page ? ' aria-current="page"' : ""}>${name}</a>`).join("");
  $("version").hidden = !["model", "ideas"].includes(page);
  if (page !== shownPage) scrollTo(0, 0);
  shownPage = page;
  if (page === "data" && data) showLot(...rest);
  if (page === "machine") drawMachine();
}
addEventListener("hashchange", route);
route();

// ---- start, then look for new runs while the page is in view
$("version").addEventListener("change", (e) => {
  version = data.versions.find((v) => v.ref === e.target.value);
  showVersion();
});
async function start() {
  data = await get("/api/snapshot");
  version = data.versions[data.versions.length - 1];
  $("version").innerHTML = data.versions.map((v) => `<option${v === version ? " selected" : ""}>${esc(v.ref)}</option>`).join("");
  data.runs.filter((r) => r.kind === "train").slice(0, 3).forEach((r, i) => slots.set(r.run_id, i + 1));
  route();
  showOverview();
  showVersion();
  showExperiments();
  showRuns();
  showSetup();
  newGame();
  showArena();
  await Promise.all([showDetail(), loadPosition()]);
}
setInterval(async () => {
  if (document.hidden || !data) return;
  const fresh = await get("/api/snapshot").catch(() => null);  // server stopped: keep what is shown
  if (!fresh) return;
  const live = fresh.runs.some((r) => r.status === "running" && slots.has(r.run_id));
  if (!live && JSON.stringify(fresh.runs) === JSON.stringify(data.runs)) return;
  Object.assign(data, { runs: fresh.runs, models: fresh.models });
  showOverview();
  showModelRuns();
  showArena();
  showRuns();
  showDetail();
}, 15000);

start().catch((error) => { $("standing").textContent = say`Could not load: ${error.message}`; });
