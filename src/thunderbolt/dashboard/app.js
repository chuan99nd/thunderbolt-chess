"use strict";
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const whole = (v) => v.toLocaleString("en-US");
const short = (v) => {
  for (const [size, unit] of [[1e9, " G"], [1e6, " M"], [1e3, " K"]])
    if (Math.abs(v) >= size) return Number((v / size).toPrecision(3)) + unit;
  return String(Number(v.toPrecision(4)));
};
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
  "layers.attention": ["Attention", "var(--s1)"],
  "layers.feed_forward": ["Feed-forward", "var(--s2)"],
  policy: ["Policy head", "var(--s3)"],
  value: ["Value head", "var(--s4)"],
  embedding: ["Embedding", "var(--s5)"],
  norms: ["Layer norms", "var(--axis)"],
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

function showVersion() {
  const m = version.metadata, h = m.hyperparameters;
  const trained = data.models.filter((x) => x.model === version.ref).length;
  $("model-name").textContent = `${m.name} ${m.version}`;
  const state = !m.code_hash ? "Specified, no code yet."
    : trained ? `Built; ${trained} registered training${trained > 1 ? "s" : ""}.` : "Built, not trained.";
  $("model-summary").textContent = `${m.summary.trim()} ${state}`;
  shape = { layers: h.layers, width: h.width, heads: h.heads, ratio: h.feed_forward / h.width };
  card = m.budget.measured;
  const choices = {
    layers: ["Layers", [1, 2, 4, 6, 8, 10, 12, 15]],
    width: ["Width", [32, 64, 96, 128, 192, 256, 384, 512]],
    heads: ["Heads", [1, 2, 4, 8, 16]],
    ratio: ["Feed-forward ÷ width", [1, 2, 3, 4]],
  };
  $("shape").innerHTML = Object.entries(choices).map(([name, [text, values]]) => {
    const all = [...new Set([...values, shape[name]])].sort((a, b) => a - b);
    return `<label>${text}<select name="${name}">${all.map((v) =>
      `<option${v === shape[name] ? " selected" : ""}>${v}</option>`).join("")}</select></label>`;
  }).join("") + `<button type="reset">Back to ${esc(m.version)}</button>`;
  $("design").innerHTML = `
    <h3>What it cannot do</h3>${version.sections.limits}
    <h3>Changes already in mind</h3>${version.sections.next}
    <h3>What others found</h3>
    <details><summary>Research notes on board transformers for chess</summary>${data.research}</details>
    <h3>Why it is built this way</h3>${version.sections.reasons}
    <h3>What is expected of it</h3>${version.sections.expected}
    <p>Full text: <a href="/doc/${version.readme}">${esc(version.readme)}</a></p>`;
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
  } catch (error) { $("shape-note").textContent = `Cannot be built: ${error.message}`; }
});
$("shape").addEventListener("reset", (e) => { e.preventDefault(); showVersion(); });

function drawModel() {
  const base = version.metadata.budget.measured, estimated = version.metadata.budget.estimated;
  if (!card) { $("tiles").textContent = "Not measured yet."; return; }
  const times = (now, was) => now === was ? "" : `${Number((now / was).toPrecision(3))} × ${version.metadata.version}`;
  const tile = (name, value, sub) => `<div class="card"><span>${name}</span><b>${value}</b><span>${sub}</span></div>`;
  $("tiles").innerHTML =
    tile("Parameters", short(card.parameters), times(card.parameters, base.parameters) || `estimated ${short(estimated.parameters)}`) +
    tile("FLOPs per evaluation", short(card.flops_per_evaluation), times(card.flops_per_evaluation, base.flops_per_evaluation) || `estimated ${short(Number(estimated.flops_per_evaluation))}`) +
    tile("Size at float32", `${short(card.bytes_float32)}B`, "weights only") +
    tile("FLOPs per training sample", short(3 * card.flops_per_evaluation), "estimate: 3 × one evaluation");
  $("shape-note").textContent = card === base
    ? "Change the shape to see what another design would cost before proposing it."
    : "Not a registered version. A new shape is a new MINOR version with its own prediction; this shows its cost, not its strength.";
  $("diagram").innerHTML = version.metadata.name === "board-transformer" ? diagram()
    : `No drawing for this family; see <a href="/doc/${version.readme}">its README</a>.`;
  const now = grouped(card.blocks), was = grouped(base.blocks);
  $("flops").innerHTML = bars(now, was, "flops");
  $("parameters").innerHTML = bars(now, was, "parameters");
  $("blocks").innerHTML = `<table><tr><th>Block</th><th class="num">Parameters</th><th class="num">Share</th><th class="num">FLOPs</th><th class="num">Share</th></tr>${
    Object.entries(card.blocks).map(([name, c]) => `<tr><td>${esc(name)}</td><td class="num">${whole(c.parameters)}</td><td class="num">${share(c.parameters, card.parameters)}</td><td class="num">${whole(c.flops)}</td><td class="num">${share(c.flops, card.flops_per_evaluation)}</td></tr>`).join("")
  }<tr><td>All</td><td class="num">${whole(card.parameters)}</td><td></td><td class="num">${whole(card.flops_per_evaluation)}</td><td></td></tr></table>`;
}
const share = (part, all) => { const p = 100 * part / all; return p > 0 && p < 0.1 ? "<0.1%" : `${p.toFixed(1)}%`; };

function costTip(name) {
  const c = grouped(card.blocks)[name];
  return esc(`<b>${label(name)}</b><br>${whole(c.parameters)} parameters (${share(c.parameters, card.parameters).replace("<", "under ")})<br>${whole(c.flops)} FLOPs (${share(c.flops, card.flops_per_evaluation).replace("<", "under ")})`);
}

function bars(now, was, what) {
  const names = Object.keys(now), most = Math.max(...names.flatMap((n) => [now[n][what], was[n]?.[what] ?? 0]));
  const W = 480, left = 96, room = W - left - 64, row = 30;
  const x = (v) => left + room * v / most;
  return `<svg viewBox="0 0 ${W} ${names.length * row + 4}" role="img" aria-label="${what} by block">` + names.map((name, i) => {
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
  return `<svg class="diagram" viewBox="0 36 1100 320" role="img" aria-label="Architecture: ${layers} pre-LN layers of width ${d}, a from-to policy and a win, draw, loss value">
    <defs><marker id="head" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--ink-2)"/></marker></defs>
    <rect x="330" y="78" width="436" height="200" rx="10" fill="none" stroke="var(--axis)"/>
    <text x="346" y="100" font-weight="600">${layers} × layer</text>
    <rect x="10" y="150" width="124" height="100" rx="7" fill="var(--plane)" stroke="var(--axis)"/>
    <text x="72" y="187" text-anchor="middle" font-weight="600">Position</text>${note(72, 205, "mover's view")}${note(72, 223, `${T} codes, 0–${h.piece_codes - 1}`)}
    ${wire("M134 200H164")}
    ${box("embedding", 166, 150, 124, 100, ["Embedding", `piece ${h.piece_codes} × ${d}`, `+ point ${T} × ${d}`])}
    ${wire("M290 200H350")}
    ${wire("M340 200V136H538V188")}
    ${box("norms", 352, 178, 40, 44, ["LN"])}${wire("M392 200H404")}
    ${box("layers.attention", 406, 160, 110, 80, ["Attention", `${heads} head${heads > 1 ? "s" : ""} of ${d / heads}`, `${T} × ${T} each`])}
    ${wire("M516 200H526")}${plus(538)}
    ${wire("M548 200H566")}${wire("M557 200V136H742V188")}
    ${box("norms", 568, 178, 40, 44, ["LN"])}${wire("M608 200H614")}
    ${box("layers.feed_forward", 616, 160, 106, 80, ["Feed-fwd", `${d}→${ff}→${d}`, h.activation.toUpperCase()])}
    ${wire("M722 200H730")}${plus(742)}
    ${wire("M752 200H780")}
    ${box("norms", 782, 178, 40, 44, ["LN"])}
    ${note(802, 246, `${T} × ${d}`)}
    ${wire("M822 200H844V110H866")}${wire("M844 200V290H866")}
    ${box("policy", 868, 50, 222, 120, ["Policy", `from · to ÷ √${d}`, `${T} × ${T} = ${whole(T * T)} logits`, "softmax over legal moves"])}
    ${box("value", 868, 240, 222, 100, ["Value", `mean of ${T} tokens`, "win · draw · loss"])}
    ${note(542, 306, "A layer reads its input through a norm (pre-LN) and adds its answer back to the stream.")}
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
  $("game").innerHTML = drawBoard(view.board, { act: true, chosen: picked, marks: from(view.legal, picked), name: "The game" });
  $("seen").innerHTML = drawBoard(view.tokens, { codes: true, chosen: seenAt, marks: from(view.legal_seen, seenAt), name: "Network input" });
  $("game-caption").textContent = view.over ? "Game over" : `Game: ${view.turn ? "Black" : "Red"} to move`;
  $("mask").textContent = `The policy gives ${whole(8100)} logits; ${view.legal.length} of them are legal moves here (${(view.legal.length / 81).toFixed(2)}%) and share the softmax. Codes 1–7 are the mover's pieces, 8–14 the opponent's, 0 is empty. ${view.played.length ? `Played: ${view.played.join(" ")}.` : ""}`;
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
    pick("opponent", "Opponent", data.opponents.map((o) => [o.id, o.name])) +
    pick("human", "You play", [["0", "Red, moves first"], ["1", "Black"]], "0") +
    pick("level", "Difficulty", [["easy", "Easy"], ["medium", "Medium"], ["hard", "Hard"]], "medium") +
    pick("nodes", "Compute per move", NODES.map((n) => [String(n), `${whole(n)} nodes`]), "5000") +
    `<button type="submit">New game</button>`;
  showRival();
}
function showRival() {
  const o = rival();
  field("level").disabled = !o.levels;
  field("nodes").disabled = !o.nodes;
  $("opponent-note").textContent = `${o.note}${o.levels ? " Easier levels choose lesser moves more often; no level has a measured Elo." : ""} Changes take effect with a new game.`;
}
$("setup").addEventListener("change", showRival);
$("setup").addEventListener("submit", (e) => { e.preventDefault(); newGame(); });
function newGame() {
  match = { opponent: field("opponent").value, name: rival().name, level: field("level").value,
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
  if (!v) { $("play-status").textContent = g.error ? `The game stopped: ${g.error}` : "Setting up…"; return; }
  const last = g.moves.at(-1);
  const marks = new Set(v.legal.filter((m) => Math.floor(m / 90) === g.picked).map((m) => m % 90));
  $("play-board").innerHTML = drawBoard(g.shown ?? v.board, { act: true, flip: g.human === 1, chosen: g.picked, marks, name: "Your game", last: last === undefined ? [] : [Math.floor(last / 90), last % 90] });
  $("play-status").textContent = g.error ? `The game stopped: ${g.error}` : waiting ? "The machine is thinking…"
    : v.ending ? v.ending : `Your move${v.check ? ": you are in check" : ""}`;
  $("play-cost").textContent = v.reply && !waiting
    ? `${g.name}: ${short(v.reply.ms)} ms for its last move${v.reply.evaluations ? `, ${v.reply.evaluations} evaluation, ${short(v.reply.flops)}FLOP` : ""}.` : "";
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
  $("experiments").innerHTML = data.experiments.map((x) => `
    <h2>${esc(x.title)}</h2>
    <p class="lead">Status: ${esc(x.status)}. Pre-flight: ${x.checks.done} of ${x.checks.all} boxes ticked. <a href="/doc/${x.plan}">Full plan</a></p>
    <div class="prose">
      <details><summary>Question</summary>${x.sections.question}</details>
      <h3>Predictions</h3>${x.sections.predictions}
      <details><summary>Decision rule</summary>${x.sections.decision}</details>
      <details open><summary>Pre-flight</summary>${x.sections.checks}</details>
    </div>`).join("");
}

// ---- runs
const slots = new Map();  // run ID -> colour slot; a run keeps its colour while it is shown
const curveCache = new Map();
const time = (t) => t ? t.slice(0, 16).replace("T", " ") : "—";
const nice = (v) => v === null || v === undefined ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v);

function showRuns() {
  const trained = data.runs.filter((r) => r.kind === "train");
  const empty = trained.length ? "" : `<div class="card"><b>No training run yet.</b> Once one has started, tick it below to see its loss, accuracy, learning rate and speed against steps, beside any other run.</div>`;
  if (!data.runs.length) { $("run-list").innerHTML = empty; $("run-detail").innerHTML = ""; return; }
  $("run-list").innerHTML = `${empty}<div class="scroll"><table><tr><th>Show</th><th>Run</th><th>Kind</th><th>Experiment</th><th>Status</th><th>Started (UTC)</th><th>Machine</th><th>Record</th></tr>${
    data.runs.map((r) => `<tr><td><input type="checkbox" value="${esc(r.run_id)}" aria-label="Show ${esc(r.run_id)}"${slots.has(r.run_id) ? " checked" : ""}></td>
      <td>${slots.has(r.run_id) ? key(r.run_id) : ""}${esc(r.run_id)}</td><td>${esc(r.kind)}</td><td>${esc(r.experiment ?? "—")}</td>
      <td>${esc(r.status)}${r.debug ? ", debug" : r.exploratory ? ", exploratory" : ""}</td><td>${time(r.started)}</td><td>${esc(r.hardware.cpu)}</td><td>${r.source}</td></tr>`).join("")}</table></div>
    <p class="note">Published records are in git, under each experiment's results/. Local ones exist on this machine only until <code>scripts/publish_run.py</code> copies them there.</p>`;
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
  const heads = runs.map((r) => `<th>${key(r.run_id)}${esc(r.run_id)}</th>`).join("");
  const factors = Object.keys(runs[0].factors).map((name) => {
    const values = runs.map((r) => nice(r.factors[name])), differs = new Set(values).size > 1;
    return `<tr${differs ? ' class="differs"' : ""}><td>${esc(name)}${differs ? " (differs)" : ""}</td>${values.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`;
  }).join("");
  const headline = [...new Set(runs.flatMap((r) => Object.keys(r.summary)))].sort().map((name) =>
    `<tr><td>${esc(name)}</td>${runs.map((r) => {
      const s = r.summary[name];
      return `<td>${s ? `${short(s.value)}${s.interval ? ` [${s.interval.map(short).join(", ")}]` : ""}, n = ${whole(s.n)}` : "—"}</td>`;
    }).join("")}</tr>`).join("");
  const metrics = [...new Set(runs.flatMap((r) => Object.keys(curveCache.get(r.run_id))))].sort();
  $("run-detail").innerHTML = `
    <h3>Curves</h3>
    ${metrics.length ? `<p class="note">${runs.map((r) => `${key(r.run_id)}${esc(r.run_id)}`).join(" &nbsp; ")}</p><div class="two">${metrics.map((_, i) => `<figure class="card" data-chart="${i}"></figure>`).join("")}</div>` : `<p class="note">These runs logged no metrics, or left them out of git.</p>`}
    <h3>Headline numbers</h3><p class="note">Brackets hold the 95% interval.</p>
    <div class="scroll"><table><tr><th>Metric</th>${heads}</tr>${headline}</table></div>
    <h3>Factors</h3><p class="note">Two runs show the effect of a change only if that change is the one factor that differs.</p>
    <div class="scroll"><table><tr><th>Factor</th>${heads}</tr>${factors}</table></div>`;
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
  const title = `<figcaption>${esc(name)}</figcaption>${bad ? `<p class="note">⚠ ${whole(bad)} samples were NaN or infinite and are not drawn.</p>` : ""}`;
  if (!all.length) { figure.innerHTML = `${title}<p class="note">No finite samples.</p>`; return; }
  const W = 480, H = 230, L = 56, R = 12, T = 8, B = 36;
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const [a, b] of all) { x0 = Math.min(x0, a); x1 = Math.max(x1, a); y0 = Math.min(y0, b); y1 = Math.max(y1, b); }
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  const pad = (y1 - y0) * 0.05 || Math.abs(y1) * 0.05 || 1;
  y0 -= pad; y1 += pad;
  const x = (v) => L + (W - L - R) * (v - x0) / (x1 - x0), y = (v) => T + (H - T - B) * (y1 - v) / (y1 - y0);
  figure.innerHTML = `${title}<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(name)} against step">
    ${ticks(y0, y1).map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text class="soft" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${short(v)}</text>`).join("")}
    ${ticks(x0, x1).filter(Number.isInteger).map((v) => `<text class="soft" x="${x(v)}" y="${H - B + 16}" text-anchor="middle">${short(v)}</text>`).join("")}
    <text class="soft" x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">step</text>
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
    showTip(rows.map(([p, id]) => `${key(id)}<b>${short(p[1])}</b> at step ${whole(p[0])}`).join("<br>"), e.clientX, e.clientY);
  };
  svg.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
}

// ---- arena results, by player
// Registered weights are one player whatever the match; anything else is its full identity.
const who = (identity) => identity.match(/^MDL-\d{3}/)?.[0] ?? identity;
// An engine's file and memory settings are left out where names are shown; the record has them.
const brief = (identity) => identity.replace(/^uci:/, "").replace(/:nodes=(\d+)/, ", $1 nodes").replace(/:[A-Z]\w*=[^:]*/, "");
let shownMatch = null;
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
  $("who").innerHTML = `<option value="">Every player</option>` + players.map((p) => `<option value="${esc(p)}"${p === chosen ? " selected" : ""}>${esc(brief(p))}</option>`).join("");
  if (!all.length) {
    $("results").innerHTML = `<div class="card"><b>No match recorded yet.</b> Each match played with <code>scripts/play_match.py</code> appears here under both its players: score, Elo difference, and every game to replay.</div>`;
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
    <div class="scroll"><table><tr><th>Player</th><th>Against</th><th>Score</th><th>Elo difference</th><th class="num">Pairs</th><th>Experiment</th><th>Played (UTC)</th><th>Record</th><th></th></tr>${rows.map((r) => `<tr>
      <td title="${esc(r.us)}">${esc(brief(r.us))}</td><td title="${esc(r.them)}">${esc(brief(r.them))}</td><td>${range(r.score, 3)}</td><td>${r.elo ? range(r.elo, 0) : "not bounded"}</td><td class="num">${r.score.n}</td>
      <td>${esc(r.run.experiment ?? "—")}${r.run.exploratory ? ", exploratory" : ""}</td><td>${time(r.run.started)}</td><td>${r.run.source}</td>
      <td><button type="button" data-match="${esc(r.run.run_id)}" data-pair="${r.a},${r.b}">Games</button></td></tr>`).join("")}</table></div>
    <p class="note">Brackets hold the 95% interval; a pair is one opening played with both colours. A one-sided score bounds no Elo difference. Exploratory matches support no claim.</p>`;
}
function eloChart(rows, chosen) {
  if (!chosen || !rows.length) return "";
  const W = 720, L = 260, R = 60, row = 30, H = rows.length * row + 40;
  const reach = Math.max(50, ...rows.flatMap((r) => (r.elo.interval ?? [r.elo.value]).map(Math.abs))) * 1.08;
  const x = (v) => L + (W - L - R) * (v + reach) / (2 * reach);
  return `<figure class="card"><figcaption>Elo difference of ${esc(brief(chosen))} to each opponent, with 95% interval</figcaption>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Elo differences">${ticks(-reach, reach).map((v) => `<line x1="${x(v)}" x2="${x(v)}" y1="0" y2="${H - 34}" stroke="var(${v ? "--grid" : "--axis"})"/><text class="soft" x="${x(v)}" y="${H - 18}" text-anchor="middle">${v}</text>`).join("")}
    ${rows.map((r, i) => {
      const y = i * row + 15, full = brief(r.them), name = full.length > 38 ? full.slice(0, 37) + "…" : full;
      const [low, high] = r.elo.interval ?? [r.elo.value, r.elo.value];
      return `<g data-tip="${esc(`<b>${esc(r.them)}</b><br>${r.elo.value.toFixed(0)} Elo [${low.toFixed(0)}, ${high.toFixed(0)}], ${r.score.n} pairs`)}"><rect x="0" y="${y - 15}" width="${W}" height="${row}" fill="transparent"/><text x="${L - 10}" y="${y + 4}" text-anchor="end">${esc(name)}</text>
        <line x1="${x(low)}" x2="${x(high)}" y1="${y}" y2="${y}" stroke="var(--s1)" stroke-width="2"/><circle cx="${x(r.elo.value)}" cy="${y}" r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2"/></g>`;
    }).join("")}<text class="soft" x="${x(0)}" y="${H - 3}" text-anchor="middle">Elo; right of 0 is better</text></svg></figure>`;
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
    $("replay").innerHTML = `<h3>${esc(brief(names[a]))} against ${esc(brief(names[b]))}</h3>
      <p>${games.length} games: ${count((g) => won(a, g))} won, ${count((g) => g.outcome === 3)} drawn, ${count((g) => won(b, g))} lost by the first. Red scored ${(100 * (count((g) => g.outcome === 1) + count((g) => g.outcome === 3) / 2) / games.length).toFixed(0)}%. ${Object.entries(reasons).map(([k, n]) => `${esc(k)} ${n}`).join("; ")}.</p>
      <div class="controls"><label>Game<select id="game-pick">${games.map((g) => `<option value="${g.i}">${g.i + 1}: opening ${g.opening + 1}, ${g.red === a ? "first" : "second"} player Red, ${esc(g.ending)}, ${g.plies} plies</option>`).join("")}</select></label></div>
      <div class="table"><div class="card" id="replay-board"></div><div>
        <p id="replay-note" class="status" role="status"></p>
        <label class="note">Ply <input id="ply" type="range" min="0" value="0" style="width:100%"></label>
        <div class="controls"><button type="button" id="ply-back">Back</button><button type="button" id="ply-on">Forward</button></div></div></div>`;
    const load = async () => {
      shownMatch = await get(`/api/game?run=${run.run_id}&game=${$("game-pick").value}`);
      $("ply").max = shownMatch.moves.length;
      $("ply").value = shownMatch.opening_plies;
      step(0);
    };
    const step = (by) => {
      $("ply").value = Number($("ply").value) + by;
      const n = Number($("ply").value), m = shownMatch.moves[n - 1];
      $("replay-board").innerHTML = drawBoard(shownMatch.boards[n], { name: "Replay", marks: new Set(), last: n ? [Math.floor(m / 90), m % 90] : [] });
      $("replay-note").textContent = `Ply ${n} of ${shownMatch.moves.length}${n ? `: ${n % 2 ? "Red" : "Black"} played ${shownMatch.played[n - 1]}` : ""}${n && n <= shownMatch.opening_plies ? " (opening)" : ""}`;
    };
    $("game-pick").onchange = load;
    $("ply").oninput = () => step(0);
    $("ply-back").onclick = () => step(-1);
    $("ply-on").onclick = () => step(1);
    await load();
  } catch (error) { $("replay").innerHTML = `<p class="note">These games cannot be shown: ${esc(error.message)}</p>`; }
});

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
  data.runs = fresh.runs;
  showArena();
  showRuns();
  showDetail();
}, 15000);
start().catch((error) => { $("model-summary").textContent = `Could not load: ${error.message}`; });
