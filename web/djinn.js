// DJINN 20 Questions on the web: the TI-Nspire version's engine and screens, drawn at the
// calculator's 318x212 with hard pixel edges and scaled up, but animated every display frame.
// Keys: Y yes, N no, S (or ?) skip, U undo, Enter new game, Esc title screen. The key caps
// on screen can be clicked or tapped too.
'use strict';

(() => {

// ------------------------------------------------------------------------------- the engine
// The same as firmware/game.h: every object keeps a log-likelihood score, each answer adds
// log P(answer | object) from the calibrated matrix, questions are chosen by expected
// information gain, and the djinn guesses once its leader holds GUESS_CONFIDENCE of the posterior.

const { log, exp, floor, min, max, sin, cos, abs, sqrt, round, PI: pi } = Math;
const D = DJINN_DATA;
const N = D.objects.length, Q = D.questions.length;
const MAX_QUESTIONS = 40;       // moves (questions + wrong guesses) before the final guess
const GUESS_CONFIDENCE = 0.6;   // posterior share of the leader needed to guess
const SPAN = 13 * Math.LN2;     // objects this far behind the leader carry no weight
const MASS = 0.999;             // questions are scored on the objects holding this much of the posterior

function entropy(p) {
  if (p <= 0 || p >= 1) return 0;
  return -(p * log(p) + (1 - p) * log(1 - p)) / Math.LN2;
}

// Per level: P(yes), log P(yes), log P(no), and the answer's entropy in bits.
const P = D.levels, LY = P.map(log), LN = P.map(p => log(1 - p)), HC = P.map(entropy);

// cells[o * Q + q] is the level of object o's answer to question q.
const cells = new Uint8Array(N * Q);
{
  const level = new Uint8Array(128);
  for (let i = 0; i < D.alphabet.length; i++) level[D.alphabet.charCodeAt(i)] = i;
  D.cols.forEach((col, o) => {
    for (let q = 0; q < Q; q++) cells[o * Q + q] = level[col.charCodeAt(q)];
  });
}

const scores = new Float64Array(N), eliminated = new Uint8Array(N), asked = new Uint8Array(Q);
let history = [], numAsked = 0;

function resetGame() {
  scores.fill(0);
  eliminated.fill(0);
  asked.fill(0);
  history = [];
  numAsked = 0;
}

function topObject() {
  let best = -Infinity, idx = 0;
  for (let o = 0; o < N; o++) {
    if (!eliminated[o] && scores[o] > best) { best = scores[o]; idx = o; }
  }
  return idx;
}

// Objects that still carry posterior weight, their weights (the leader's is 1), and the total.
function collectActive() {
  const best = scores[topObject()], act = [], w = [];
  let total = 0;
  for (let o = 0; o < N; o++) {
    const gap = best - scores[o];
    if (!eliminated[o] && gap < SPAN) {
      const x = exp(-gap);
      act.push(o);
      w.push(x);
      total += x;
    }
  }
  return { act, w, total };
}

// The objects holding MASS of the posterior: drop the faintest half-nat bands below the leader
// for as long as they add up to less than the rest.
function focus({ act, w, total }) {
  const nb = floor(SPAN * 2) + 1, bins = new Float64Array(nb + 1), band = [];
  for (let i = 0; i < act.length; i++) {
    const b = floor(-log(w[i]) * 2) + 1;
    band.push(b);
    bins[b] += w[i];
  }
  let cut = nb + 1, dropped = 0;
  while (cut > 1 && dropped + bins[cut - 1] <= (1 - MASS) * total) {
    cut--;
    dropped += bins[cut];
  }
  const objects = [], weights = [];
  let sum = 0;
  for (let i = 0; i < act.length; i++) {
    if (band[i] < cut) { objects.push(act[i]); weights.push(w[i]); sum += w[i]; }
  }
  return { objects, weights, total: sum };
}

// The question whose answer is expected to tell us the most:
// I(answer; object) = H(P(yes)) - sum_o P(o) H(P(yes | o)).
function pickQuestion() {
  const { objects, weights, total } = focus(collectActive());
  let best = 0, bestGain = -Infinity;
  for (let q = 0; q < Q; q++) {
    if (asked[q]) continue;
    let yes = 0, cond = 0;
    for (let i = 0; i < objects.length; i++) {
      const c = cells[objects[i] * Q + q], wi = weights[i];
      yes += wi * P[c];
      cond += wi * HC[c];
    }
    const gain = entropy(yes / total) - cond / total;
    if (gain > bestGain) { best = q; bestGain = gain; }
  }
  return best;
}

function scoreAnswer(q, yes, sign) {
  const t = yes ? LY : LN;
  for (let o = 0; o < N; o++) scores[o] += sign * t[cells[o * Q + q]];
}

function applyAnswer(q, yes) {
  scoreAnswer(q, yes, 1);
  asked[q] = 1;
  numAsked++;
  history.push({ kind: 'answer', id: q, yes });
}

function skipQuestion(q) {
  asked[q] = 1;
  history.push({ kind: 'skip', id: q });
}

function rejectGuess(o) {
  eliminated[o] = 1;
  numAsked++;
  history.push({ kind: 'guess', id: o });
}

// Take back the last answer, skip or "no" to a guess. Returns false if there is nothing to undo.
function undoMove() {
  const m = history.pop();
  if (!m) return false;
  if (m.kind === 'answer') {
    scoreAnswer(m.id, m.yes, -1);
    asked[m.id] = 0;
    numAsked--;
  } else if (m.kind === 'skip') {
    asked[m.id] = 0;
  } else {
    eliminated[m.id] = 0;
    numAsked--;
  }
  return true;
}

// Guess when out of moves or questions, or when the leader's share of the posterior is high enough.
function shouldGuess(total) {
  if (numAsked >= MAX_QUESTIONS) return true;
  if (asked.every(a => a)) return true;
  return 1 / total >= GUESS_CONFIDENCE;
}

// The posterior's total weight (the leader's is 1) and its perplexity: how many equally likely
// things it is worth.
function spread() {
  const best = scores[topObject()];
  let total = 0, s = 0;
  for (let o = 0; o < N; o++) {
    const gap = best - scores[o];
    if (!eliminated[o] && gap < SPAN) {
      const x = exp(-gap);
      total += x;
      s += x * gap;
    }
  }
  return { total, neff: exp(log(total) + s / total) };
}

// How likely the djinn thinks a yes to question q is.
function predict(q) {
  const best = scores[topObject()];
  let total = 0, yes = 0;
  for (let o = 0; o < N; o++) {
    const gap = best - scores[o];
    if (!eliminated[o] && gap < SPAN) {
      const x = exp(-gap);
      total += x;
      yes += x * P[cells[o * Q + q]];
    }
  }
  return yes / total;
}

// 0 while every object is equally likely, 1 once only one is left.
function closeness(n) { return 1 - log(max(n, 1)) / log(N); }

// ------------------------------------------------------------------------------- the pixels
// Shapes are filled into a 318x212 buffer by pixel centre, with no anti-aliasing, like the
// calculator's screen. Text goes on top at twice that resolution, so it reads a little sharper
// than the art around it.

const W = 318, H = 212, TS = 2;
const canvas = document.getElementById('screen');
canvas.width = W * TS;
canvas.height = H * TS;
const ctx = canvas.getContext('2d');
const image = ctx.createImageData(W * TS, H * TS);
const upscaled = new Uint32Array(image.data.buffer);
const pixels = new Uint32Array(W * H);
let ink = 0xff000000, inkCss = 'rgb(0,0,0)';

const byte = v => (v < 0 ? 0 : v > 255 ? 255 : round(v));
const clamp = (v, lo = -1, hi = 1) => (v < lo ? lo : v > hi ? hi : v);

function color(c) {
  const r = byte(c[0]), g = byte(c[1]), b = byte(c[2]);
  ink = (0xff000000 | (b << 16) | (g << 8) | r) >>> 0;
  inkCss = `rgb(${r},${g},${b})`;
}

// Fill row y wherever pixel centres lie in [x0, x1).
function span(y, x0, x1) {
  if (y < 0 || y >= H) return;
  const a = max(0, Math.ceil(x0 - 0.5)), b = min(W, Math.ceil(x1 - 0.5));
  if (b > a) pixels.fill(ink, y * W + a, y * W + b);
}

function rect(x, y, w, h) {
  const x0 = round(x), x1 = round(x + w);
  for (let yy = max(0, round(y)); yy < min(H, round(y + h)); yy++) span(yy, x0 + 0.5, x1 + 0.5);
}

// A polygon from a flat list of points.
function poly(pts) {
  const n = pts.length / 2;
  let top = Infinity, bottom = -Infinity;
  for (let i = 1; i < pts.length; i += 2) { top = min(top, pts[i]); bottom = max(bottom, pts[i]); }
  const xs = [];
  for (let y = max(0, Math.ceil(top - 0.5)); y <= min(H - 1, floor(bottom - 0.5)); y++) {
    const sy = y + 0.5;
    xs.length = 0;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const yi = pts[2 * i + 1], yj = pts[2 * j + 1];
      if ((yi <= sy) !== (yj <= sy)) xs.push(pts[2 * i] + (sy - yi) * (pts[2 * j] - pts[2 * i]) / (yj - yi));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) span(y, xs[k], xs[k + 1]);
  }
}

// An ellipse, or with `upper` only the half above its centre.
function oval(cx, cy, rx, ry, upper) {
  if (rx <= 0 || ry <= 0) return;
  for (let y = max(0, Math.ceil(cy - ry - 0.5)); y <= min(H - 1, floor(cy + ry - 0.5)); y++) {
    const dy = (y + 0.5 - cy) / ry;
    if (dy >= 1 || (upper && dy >= 0)) continue;
    const half = rx * sqrt(1 - dy * dy);
    span(y, cx - half, cx + half);
  }
}

function disc(x, y, r) { oval(x, y, r, r); }

function rounded(x, y, w, h, r) {
  r = min(r, w / 2, h / 2);
  rect(x + r, y, w - 2 * r, h);
  rect(x, y + r, w, h - 2 * r);
  disc(x + r, y + r, r);
  disc(x + w - r, y + r, r);
  disc(x + r, y + h - r, r);
  disc(x + w - r, y + h - r, r);
}

function sparkle(x, y, size) {
  const k = size * 0.28;
  poly([x, y - size, x + k, y - k, x + size, y, x + k, y + k, x, y + size, x - k, y + k, x - size, y, x - k, y - k]);
}

// A pill from its centre, length, radius and tilt (radians clockwise from upright).
function pill(x, y, len, r, a) {
  const l = max(0, len / 2 - r);
  const dx = sin(a) * l, dy = -cos(a) * l, px = cos(a) * r, py = sin(a) * r;
  disc(x + dx, y + dy, r);
  disc(x - dx, y - dy, r);
  if (l > 0) poly([x + dx + px, y + dy + py, x - dx + px, y - dy + py, x - dx - px, y - dy - py, x + dx - px, y + dy - py]);
}

// Text is queued while the shapes are drawn and painted over them at the end of the frame.
const FAMILY = 'Arial, Helvetica, sans-serif';
let font = `9px ${FAMILY}`;
const texts = [], widths = new Map();

function setFont(style, size) {
  font = `${style === 'b' ? 'bold ' : style === 'i' ? 'italic ' : ''}${size}px ${FAMILY}`;
}

function textWidth(s) {
  const key = font + '|' + s;
  let w = widths.get(key);
  if (w === undefined) {
    ctx.font = font;
    w = ctx.measureText(s).width;
    if (widths.size > 4000) widths.clear();
    widths.set(key, w);
  }
  return w;
}

function text(s, x, y) { if (s) texts.push([s, round(x * TS) / TS, round(y * TS) / TS, font, inkCss]); }

function centered(s, cx, y) { text(s, cx - textWidth(s) / 2, y); }

// Text wrapped to a width; returns the lines.
function wrap(s, width) {
  const lines = [];
  let line = '';
  for (const word of s.split(/\s+/)) {
    if (!word) continue;
    const attempt = line ? line + ' ' + word : word;
    if (textWidth(attempt) > width && line) { lines.push(line); line = word; } else line = attempt;
  }
  if (line) lines.push(line);
  return lines;
}

function flush() {
  const w = W * TS;
  for (let y = 0; y < H; y++) {
    const row = y * TS * w;
    for (let x = 0, i = row; x < W; x++) {
      const v = pixels[y * W + x];
      for (let k = 0; k < TS; k++) upscaled[i++] = v;
    }
    for (let k = 1; k < TS; k++) upscaled.copyWithin(row + k * w, row, row + w);
  }
  ctx.putImageData(image, 0, 0);
  ctx.setTransform(TS, 0, 0, TS, 0, 0);
  ctx.textBaseline = 'top';
  for (const [s, x, y, f, css] of texts) {
    ctx.font = f;
    ctx.fillStyle = css;
    ctx.fillText(s, x, y);
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

// ------------------------------------------------------------------------------- the look

const lerp = (a, b, s) => a + (b - a) * s;
const mix = (a, b, s) => [lerp(a[0], b[0], s), lerp(a[1], b[1], s), lerp(a[2], b[2], s)];
const easeOut = s => 1 - (1 - s) ** 3;
const easeBack = s => 1 + 2.70158 * (s - 1) ** 3 + 1.70158 * (s - 1) ** 2;
const ramp = (e, from, dur) => min(1, max(0, (e - from) / dur));

const BG = [243, 244, 246], SHADOW = [224, 227, 233], TRACK = [225, 228, 234], FLOOR = [232, 234, 238];
const INK = [28, 30, 38], SUB = [130, 136, 150], WHITE = [255, 255, 255];
const BLUE = [17, 133, 254], PURPLE = [149, 92, 255], PINK = [255, 51, 153], ORANGE = [255, 102, 0];
const AMBER = [255, 153, 0], TEAL = [0, 187, 167], BROWN = [151, 107, 65], GRAY = [119, 119, 119], BLACK = [0, 0, 0];
const KIN = [ORANGE, AMBER, TEAL, PURPLE, BLUE, PINK, BROWN, GRAY, BLACK];
const HEAT = [BLUE, PURPLE, PINK, ORANGE];  // the djinn's colour, from cold to hot

function heat(c) {
  c = min(1, max(0, c)) * (HEAT.length - 1);
  const i = min(HEAT.length - 2, floor(c));
  return mix(HEAT[i], HEAT[i + 1], c - i);
}

const start = performance.now();
const now = () => (performance.now() - start) / 1000;

let seed = 11;
function random() {  // mulberry32, so the pile comes out the same every time
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const randint = (a, b) => a + floor(random() * (b - a + 1));

// Where the pointer is, in game pixels, for hovering over key caps and booping the djinn.
const pointer = { x: 0, y: 0, inside: false };

// The "~N things left" counter rolls from one value to the next.
let counter = { from: N, to: N, t0: -10 };

function counted() {
  const s = min(1, (now() - counter.t0) / 0.8);
  return counter.from * (counter.to / counter.from) ** easeOut(s);
}

function countTo(n) { counter = { from: counted(), to: n, t0: now() }; }

// the pile ---------------------------------------------------------------------------------

// One little blob for every half bit of uncertainty left: 22 to start, and an answer that halves
// the possibilities knocks two off the top. Surprises put some back.
const SHAPES = [
  () => 1,                                                    // round
  a => 0.95 / (cos(a) ** 4 + sin(a) ** 4) ** 0.25,            // squarish
  a => 1 + 0.2 * cos(3 * a),                                  // triangle
  a => 1 + 0.1 * cos(5 * a),                                  // cloud
  a => 1 / sqrt((cos(a) / 1.2) ** 2 + (sin(a) / 0.82) ** 2),  // egg
];

const SLOTS = [];
[8, 7, 5, 2].forEach((count, row) => {
  for (let j = 0; j < count; j++) {
    const s = 4.6 + random() * 1.5, rot = random() * 2 * pi, f = SHAPES[randint(0, SHAPES.length - 1)];
    const outline = [];
    for (let k = 0; k < 12; k++) {
      const a = k * pi / 6, r = s * f(a - rot);
      outline.push(cos(a) * r, sin(a) * r);
    }
    SLOTS.push({
      x: (8 - count) * 5.5 + j * 11 + randint(-8, 8) / 10, y: -row * 9 + randint(-8, 8) / 10, s, outline,
      color: KIN[(SLOTS.length * 4 + randint(0, 1)) % KIN.length], look: randint(-10, 10) / 20, phase: random() * 40,
    });
  }
});

let pile = { n: 0, born: [], gone: [], changed: -10 };

function pileSize(n) {
  return min(SLOTS.length, max(1, floor(log(max(n, 1)) / Math.LN2 * 2 + 0.5)));
}

// Blobs leave from the top of the pile and land back on it, one after another.
function setPile(n, gap = 0.05) {
  const t = now();
  if (n < pile.n) {
    for (let i = pile.n - 1; i >= n; i--) { pile.gone[i] = t + (pile.n - 1 - i) * gap; pile.born[i] = null; }
  } else {
    for (let i = pile.n; i < n; i++) { pile.born[i] = t + (i - pile.n) * gap; pile.gone[i] = null; }
  }
  if (n !== pile.n) pile.changed = t;
  pile.n = n;
}

// A little blob, its eyes on (tx, ty); `scared` makes them round.
function mini(x, y, sl, k, t, tx, ty, scared) {
  const o = sl.outline, pts = [];
  for (let i = 0; i < o.length; i += 2) pts.push(x + o[i] * k, y + o[i + 1] * k);
  color(sl.color);
  poly(pts);
  if (k < 0.7 || (t + sl.phase) % 4.7 < 0.15) return;
  color(WHITE);
  const lx = clamp(round((tx - x) / 26 + sl.look)), ly = ty < y - 14 ? -1 : ty > y + 14 ? 1 : 0;
  const ew = sl.s > 5.3 || scared ? 2 : 1, ex = floor(x) + lx, ey = floor(y - sl.s * 0.3) + ly;
  rect(ex - 1 - ew, ey - 1, ew, scared ? 2 : ew + 1);
  rect(ex + 1, ey - 1, ew, scared ? 2 : ew + 1);
}

function drawPile(px, py, t, tx, ty, cheer) {
  color(FLOOR);
  oval(px + 40, py + 7, 50, 3);
  SLOTS.forEach((sl, i) => {
    const x = px + sl.x, y = py + sl.y, born = pile.born[i], gone = pile.gone[i];
    if (gone != null) {
      const e = t - gone;
      if (e < 0) {
        mini(x, y, sl, 1, t, tx, ty, e > -0.25);  // sees it coming
      } else if (e < 0.35) {                      // hops up and pops into a puff
        const s = e / 0.35;
        mini(x, y - 9 * s, sl, 1 - s, t, tx, ty);
        for (let p = 0; p < 5; p++) {
          const a = p * 2 * pi / 5 + i;
          disc(x + cos(a) * (4 + 11 * s), y - 9 * s + sin(a) * (4 + 11 * s), 1.8 * (1 - s));
        }
      }
    } else if (i < pile.n && !(born != null && t < born)) {
      const hop = ((t + sl.phase) % 11) / 0.32;   // now and then one hops on the spot
      let dy = cheer ? -abs(sin(t * 7 + i * 0.7)) * 4 : hop < 1 ? -sin(hop * pi) * 2 : 0;
      if (born != null && t - born < 0.4) {       // drops in with a little bounce
        const s = (t - born) / 0.4;
        dy = s < 0.7 ? -46 * (1 - s / 0.7) ** 2 : -3 * sin((s - 0.7) / 0.3 * pi);
      }
      mini(x, y + dy, sl, 1, t, tx, ty);
    }
  });
}

// the djinn ---------------------------------------------------------------------------------

// The djinn is a shapeshifter. Each form is its outline's radius at SAMPLES angles, and it melts
// from one form into the next: a soft square while it asks, a cloud while it thinks, a peak when
// something surprises it, a diamond when it guesses, round when it wins, a puddle when it loses.
const R = 22, SAMPLES = 48;

function outline(f) {
  return Array.from({ length: SAMPLES }, (_, k) => f(k * 2 * pi / SAMPLES));
}

function squircle(p, rot, size) {
  return a => size / (abs(cos(a - rot)) ** p + abs(sin(a - rot)) ** p) ** (1 / p);
}

const FORMS = {
  blob: outline(squircle(3, -0.15, 0.93)),
  cloud: outline(a => 0.97 + 0.09 * cos(5 * a + pi / 2)),
  round: outline(() => 1),
  peak: outline(a => 1 + 0.15 * cos(3 * (a + pi / 2))),
  diamond: outline(squircle(2.6, pi / 4 - 0.1, 0.95)),
  puddle: outline(a => 1 / sqrt((cos(a) / 1.3) ** 2 + (sin(a) / 0.7) ** 2)),
};
const form = outline(() => 1);

// Its eyes are springs: they glide after whatever it looks at, with a little dart now and then,
// blink, and ease from one shape to another. Happy arcs swap in behind a blink.
const EYES = {  // length, radius, tilt with the gaze, tilt per side, drop
  open: [12, 3.2, 0.35, 0, 0],
  round: [10, 5, 0, 0, -0.5],
  sad: [9, 2.7, 0, -0.45, 2],
};
const gaze = { x: 0.6, y: -0.15, vx: 0, vy: 0, dx: 0, dy: 0, next: 0 };
const eye = { len: 12, r: 3.2, lean: 0.35, mirror: 0, drop: 0, happy: false };
const blink = { start: -10, next: 2 };
const BLINK = 0.16;

function lid(t) {
  const p = (t - blink.start) / BLINK;
  return p < 0 || p > 1 ? 1 : 1 - 0.92 * sin(p * pi);
}

function moveEyes(t, dt, kind, lx, ly) {
  if (t > gaze.next) {
    gaze.dx = (random() - 0.5) * 0.3;
    gaze.dy = (random() - 0.5) * 0.2;
    gaze.next = t + 0.4 + random() * 1.4;
  }
  const k = 300, c = 2 * sqrt(k) * 0.72;   // a touch under critical damping, so it settles with a hint of overshoot
  gaze.vx += (k * (lx + gaze.dx - gaze.x) - c * gaze.vx) * dt;
  gaze.vy += (k * (ly + gaze.dy - gaze.y) - c * gaze.vy) * dt;
  gaze.x += gaze.vx * dt;
  gaze.y += gaze.vy * dt;
  if (t > blink.next) {
    blink.start = t;
    blink.next = t + (random() < 0.2 ? 0.28 : 1.8 + random() * 3.4);   // sometimes a double blink
  }
  if ((kind === 'happy') !== eye.happy) {
    if (t - blink.start > BLINK) blink.start = t;
    if (t - blink.start >= BLINK / 2) eye.happy = kind === 'happy';
  }
  const goal = EYES[kind] ?? EYES.open, s = 1 - exp(-dt * 14);
  eye.len = lerp(eye.len, goal[0], s);
  eye.r = lerp(eye.r, goal[1], s);
  eye.lean = lerp(eye.lean, goal[2], s);
  eye.mirror = lerp(eye.mirror, goal[3], s);
  eye.drop = lerp(eye.drop, goal[4], s);
}

// o.form: its shape; o.eyes: open, round, happy, sad; o.sx and o.sy: squash and stretch.
// The eyes have to be moved first, with moveEyes.
function djinn(x, y, t, dt, o) {
  const sx = o.sx ?? 1, sy = o.sy ?? 1, col = o.color, size = min(1, sx, sy);
  x += clamp(gaze.x) * 1.5;                  // it leans a little towards what it looks at
  y += clamp(gaze.y);
  const s = 1 - exp(-dt * 9), goal = FORMS[o.form ?? 'blob'];
  for (let k = 0; k < SAMPLES; k++) form[k] = lerp(form[k], goal[k], s);
  const pts = [];
  for (let k = 0; k < SAMPLES; k++) {
    const a = k * 2 * pi / SAMPLES;
    const r = R * form[k] * (1 + 0.03 * sin(3 * a + t * 2.3) + 0.02 * sin(2 * a - t * 1.7));
    pts.push(x + cos(a) * r * sx, y + sin(a) * r * sy);
  }
  color(col);
  poly(pts);
  const l = lid(t), gx = clamp(gaze.x), gy = clamp(gaze.y);   // the springs overshoot; the eyes stay on its face
  for (const side of [-1, 1]) {
    const ex = floor(x + (side * 8 + gx * 5) * sx) + 0.5, ey = floor(y + (-3 + gy * 4 + eye.drop) * sy) + 0.5;
    color(WHITE);
    if (eye.happy) {
      oval(ex, ey + 2, 5 * size, 5 * size * l, true);
      color(col);
      oval(ex, ey + 2.5, 2.5 * size, 3 * size * l, true);
    } else {
      const len = eye.len * size, r = eye.r * size, h = len * l;
      if (h >= 2 * r) pill(ex, ey, h, r, gx * eye.lean + side * eye.mirror);
      else oval(ex, ey + (len - h) * 0.3, r, max(0.7, h / 2));
    }
  }
}

// "!" over its head, popping in at size k.
function bang(x, y, k, a) {
  color(PINK);
  pill(x, y - 5 * k, 11 * k, 2.4 * k, a);
  disc(x - sin(a) * 6 * k, y + 5 * k, 2.4 * k);
}

// How a passing reaction poses the djinn; returns its offset.
function reactPose(o, m, e) {
  if (!m) return [0, 0];
  if (m.kind === 'surprised' || m.kind === 'shocked') {
    const s = sin(min(1, e / 0.45) * pi);
    Object.assign(o, { form: 'peak', eyes: 'round', sx: 1 - 0.08 * s, sy: 1 + 0.16 * s, lx: 0, ly: -0.2 });
    return [m.kind === 'shocked' ? sin(e * 45) * 2.5 * max(0, 1 - e / 0.9) : 0, -12 * s];
  }
  if (m.kind === 'wow') {
    Object.assign(o, { form: 'round', eyes: 'happy' });
    return [0, -abs(sin(e * 8)) * 7 * max(0, 1 - e / 1.1)];
  }
  if (m.kind === 'knew') {
    Object.assign(o, { form: 'round', eyes: 'happy' });
    return [0, sin(min(1, e / 0.5) * pi) * 3];
  }
  if (m.kind === 'shrug') Object.assign(o, { lx: -0.8, ly: -0.4, sx: 1.05, sy: 0.95 });
  if (m.kind === 'boop') {
    const s = exp(-e * 6) * cos(e * 22);
    Object.assign(o, { eyes: 'happy', sx: 1 + 0.14 * s, sy: 1 - 0.18 * s });
  }
  return [0, 0];
}

function reactMarks(m, e, x, y) {
  if (!m) return;
  const pop = min(1, e / 0.15) * (1 + 0.35 * sin(min(1, e / 0.35) * pi));
  if (m.kind === 'surprised') {
    bang(x + 22, y - 28, pop, 0.2);
  } else if (m.kind === 'shocked') {
    bang(x + 16, y - 31, pop * 0.9, -0.1);
    bang(x + 28, y - 27, pop * 0.9, 0.35);
  } else if (m.kind === 'wow') {
    burst(x, y, e, 24, 26, 1.1);
  } else if (m.kind === 'boop') {
    heart(x + 20, y - 28 - e * 16, min(1, e / 0.12) * max(0, 1 - e / 0.9));
  }
}

function heart(x, y, k) {
  if (k <= 0) return;
  color(PINK);
  disc(x - 2.2 * k, y - k, 2.6 * k);
  disc(x + 2.2 * k, y - k, 2.6 * k);
  poly([x - 4.7 * k, y - 0.3 * k, x + 4.7 * k, y - 0.3 * k, x, y + 5 * k]);
}

// Sparkles flying out from (x, y).
function burst(x, y, e, from, speed, life) {
  color(AMBER);
  for (let i = 1; i <= 6; i++) {
    const a = i * pi / 3 + e * 2, r = from + e * speed;
    sparkle(x + cos(a) * r, y + sin(a) * r * 0.8, 3.5 * max(0, 1 - e / life));
  }
}

// Sparkles circling the djinn once it is getting warm.
function warmSparkles(x, y, t, c) {
  if (c < 0.7) return;
  const k = (c - 0.7) / 0.3;
  for (let i = 1; i <= 3; i++) {
    const a = t * 1.3 + i * 2.1, tw = (sin(t * 5 + i * 2) + 1) / 2;
    color(mix(BG, AMBER, k * (0.4 + 0.6 * tw)));
    sparkle(x + cos(a) * 31, y + sin(a) * 25, 1.5 + 2.5 * tw * k);
  }
}

// furniture ----------------------------------------------------------------------------------

// A speech bubble with its tail pointing at (tx, ty), grown from the tail by k.
function bubble(x, y, w, h, tx, ty, k = 1) {
  x = tx + (x - tx) * k;
  y = ty + (y - ty) * k;
  w *= k;
  h *= k;
  color(SHADOW);
  rounded(x, y + 2, w, h, 12 * k);
  color(WHITE);
  poly([x + 4 * k, y + h * 0.5 - 7 * k, x + 4 * k, y + h * 0.5 + 7 * k, tx, ty]);
  rounded(x, y, w, h, 12 * k);
}

// A small bubble of bouncing dots while it thinks.
function typing(x, y, t, k) {
  if (k <= 0) return;
  const X = x + 23 - 23 * k, Y = y + 12 - 12 * k;
  color(SHADOW);
  rounded(X, Y + 2, 46 * k, 24 * k, 12 * k);
  color(WHITE);
  rounded(X, Y, 46 * k, 24 * k, 12 * k);
  disc(x - 6, y + 27, 3.5 * min(1, k * 2));
  disc(x - 14, y + 33, 2 * min(1, k * 3));
  if (k < 0.9) return;
  color(SUB);
  for (let i = 0; i < 3; i++) disc(x + 13 + i * 10, y + 12 - max(0, sin(t * 7 - i * 0.9)) * 3, 2.6);
}

// Text typed out a character at a time: `lines` of [string, x, y], `shown` characters of them.
function typeOut(lines, shown) {
  for (const [s, x, y] of lines) {
    if (shown <= 0) return;
    text(s.slice(0, shown), x, y);
    shown -= s.length + 1;
  }
}

// Key caps along the bottom, e.g. [['Y', 'yes', TEAL, 'y'], ...]; each one is also a button
// that lifts under the pointer and sinks when pressed.
let buttons = [];
let pressed = { key: null, t: -10 };
let lastBubble = null;   // the bubble on screen before it started thinking, to shrink away

function keys(list, y, t) {
  let total = 0;
  const caps = list.map(k => {
    setFont('b', 9);
    const cap = max(14, textWidth(k[0]) + 8);
    setFont('r', 9);
    total += cap + 4 + textWidth(k[1]) + 12;
    return cap;
  });
  let x = (W - total + 12) / 2;
  list.forEach((k, i) => {
    const cap = caps[i];
    setFont('r', 9);
    const label = textWidth(k[1]), b = { x: x - 3, y: y - 3, w: cap + 4 + label + 6, h: 20, key: k[3] };
    buttons.push(b);
    const down = pressed.key === k[3] && t - pressed.t < 0.15;
    const over = !down && pointer.inside && pointer.x >= b.x && pointer.x < b.x + b.w && pointer.y >= b.y && pointer.y < b.y + b.h;
    const dy = down ? 1 : over ? -1 : 0;
    if (over) {
      color(SHADOW);
      rounded(x, y + 1, cap, 14, 4);
    }
    color(down ? mix(k[2], INK, 0.25) : over ? mix(k[2], WHITE, 0.15) : k[2]);
    rounded(x, y + dy, cap, 14, 4);
    setFont('b', 9);
    color(WHITE);
    centered(k[0], x + cap / 2, y + 1.5 + dy);
    setFont('r', 9);
    color(over ? INK : SUB);
    text(k[1], x + cap + 4, y + 1.5);
    x += cap + 4 + label + 12;
  });
}

function formatFactor(f) {
  if (f >= 9.5) return String(round(f));
  return f.toFixed(1).replace(/\.0$/, '');
}

// The "÷4" from the last answer, floating up off the top of the pile and fading.
let popup = null;

function drawPopup(px, py, t) {
  if (!popup) return;
  const e = t - popup.t0;
  if (e > 1.4) { popup = null; return; }
  const top = SLOTS[max(0, pile.n - 1)];
  color(mix(popup.color, BG, max(0, (e - 0.8) / 0.6)));
  setFont('b', popup.big ? 16 : 12);
  centered(popup.text, px + top.x + 36, py + top.y - 16 - easeBack(min(1, e / 0.45)) * 14);
}

// How the possibilities narrowed, one bar per move on a log scale, coloured from cold to hot.
// Pink dots mark the answers that knocked out its favourites.
function chart(x, y, w, h, solved, e) {
  const n = history.length, bars = n + 1 + (solved ? 1 : 0);
  const bw = min(10, floor((w - bars + 1) / bars));
  const x0 = floor(x + (w - bars * (bw + 1) + 1) / 2), top = log(N);
  let last = N;
  for (let i = 0; i < bars; i++) {
    const v = i > n ? 1 : trail[i] ?? last;
    const grow = easeBack(ramp(e, i * 0.04, 0.3));
    const frac = log(max(v, 1)) / top, bh = round((2 + (h - 2) * frac) * grow), bx = x0 + i * (bw + 1);
    if (bh > 0) {
      color(heat(1 - frac));
      rect(bx, y + h - bh, bw, bh);
      if (i > 0 && v > last * 1.25) {
        color(PINK);
        disc(bx + bw / 2, y + h - bh - 4, 1.6 * min(1, grow));
      }
    }
    last = v;
  }
}

function confetti(t, e) {
  for (let i = 1; i <= 22; i++) {
    const speed = 46 + (i % 4) * 14, fall = e * speed - ((i * 37) % 110);
    const x = (i * 57) % W + sin(t * 2 + i) * 8, y = ((fall - 10) % (H + 20) + (H + 20)) % (H + 20) - 10;
    if (fall <= 0 || y <= 20) continue;
    color(KIN[i % KIN.length]);
    if (i % 3 === 0) {
      disc(x, y, 2.2);
    } else {
      const a = t * 4 + i, c = cos(a) * 2.6, s = sin(a) * 2.6 * (0.4 + 0.6 * abs(sin(t * 3 + i)));  // tumbling
      poly([x + c, y + s, x - s, y + c, x - c, y - s, x + s, y - c]);
    }
  }
}

// ------------------------------------------------------------------------------- the game

let state = 'title', stateSince = 0;   // title, thinking, question, guess, won, lost
let currentQ = 0, currentGuess = 0, nextQ = null, conf = 0, thinkStarted = 0;
let note = null, noteColor = SUB;      // a line above the next question
let neff = N, trail = [];              // how many equally likely things the posterior is worth, after each move
let mood = null, gesture = null;       // a passing reaction, and a nod or a shake for your answer
let saidClose = false;

function setState(s) {
  state = s;
  stateSince = now();
}

function statusBar(n, t) {
  let label, sub;
  if (state === 'guess') label = 'My guess';
  else if (state === 'won') label = 'Solved!';
  else if (state === 'lost') label = 'Stumped';
  else { label = `Question ${numAsked + 1}`; sub = `of ${MAX_QUESTIONS}`; }
  setFont('b', 9);
  color(INK);
  text(label, 8, 5);
  if (sub) {
    const x = 8 + textWidth(label) + 4;
    setFont('r', 9);
    color(SUB);
    text(sub, x, 5);
  }
  // how close it is: what's left, and a meter from cold to hot with a little blob riding it
  const c = closeness(n), mx = W - 60, mw = 50, fx = mx + 4 + (mw - 8) * c;
  color(TRACK);
  rounded(mx, 8, mw, 7, 3);
  color(heat(c));
  rounded(mx, 8, fx - mx + 3, 7, 3);
  disc(fx, 11.5, 6);
  color(WHITE);
  const blinking = (t + 1.3) % 4.3 < 0.12;
  rect(floor(fx) - 3, blinking ? 10 : 8, 1, blinking ? 1 : 3);
  rect(floor(fx) + 2, blinking ? 10 : 8, 1, blinking ? 1 : 3);
  const k = round(n), left = `~${k} thing${k === 1 ? '' : 's'} left`;
  setFont('b', 9);
  color(INK);
  text(left, mx - 14 - textWidth(left), 5);
}

function think() {
  setState('thinking');
  thinkStarted = now();
  const s = spread();
  neff = s.neff;
  conf = 1 / s.total;
  trail[history.length] = neff;
  countTo(neff);
  setPile(pileSize(neff));
  nextQ = shouldGuess(s.total) ? null : pickQuestion();
}

function react(kind, seconds) { mood = { kind, t0: now(), till: now() + seconds }; }

// Float up how much the last move cut the possibilities by (or grew them, in pink).
function showChange(before) {
  const f = before / neff;
  if (f >= 1.05) popup = { text: '÷' + formatFactor(f), color: TEAL, t0: now(), big: f >= 4 };
  else if (f <= 1 / 1.05) popup = { text: '×' + formatFactor(1 / f), color: PINK, t0: now(), big: f <= 1 / 4 };
  else popup = null;
  return f;
}

function title() {
  setState('title');
  pile = { n: 0, born: [], gone: [], changed: now() };
  setPile(SLOTS.length, 0.06);
  countTo(N);
}

function newGame() {
  resetGame();
  lastBubble = null;
  note = null;
  mood = null;
  popup = null;
  saidClose = false;
  trail = [];
  think();
}

function answer(yes) {
  const p = predict(currentQ), expected = yes ? p : 1 - p, before = neff;
  gesture = { kind: yes ? 'nod' : 'shake', t0: now() };
  applyAnswer(currentQ, yes);
  think();
  const f = showChange(before);
  if (f < 1 / 1.25) {                  // it knocked out the favourites
    react('shocked', 1.5);
    note = 'Wait, really?!'; noteColor = PINK;
  } else if (expected < 0.2) {
    react('surprised', 1.2);
    note = "Oh! Didn't expect that."; noteColor = PINK;
  } else if (f >= 4) {
    react('wow', 1.1);
    note = 'Ooh, that narrows it down!'; noteColor = TEAL;
  } else if (expected > 0.93) {
    react('knew', 0.9);
  }
  if (!note && neff < 6 && !saidClose) {
    note = "I'm getting close..."; noteColor = ORANGE; saidClose = true;
  }
}

function undo() {
  note = undoMove() ? 'Undone.' : 'Nothing to undo.';
  noteColor = SUB;
  think();
}

function press(key) {
  pressed = { key, t: now() };
  if (key === 'escape') {
    if (state !== 'thinking' && state !== 'title') title();
  } else if (state === 'question') {
    note = null;
    if (key === 'y' || key === 'n') {
      answer(key === 'y');
    } else if (key === 's') {
      skipQuestion(currentQ);
      think();
      note = 'Skipped that one.'; noteColor = SUB;
      react('shrug', 1);
    } else if (key === 'u') {
      undo();
    }
  } else if (state === 'guess') {
    if (key === 'y') {
      setState('won');
    } else if (key === 'n') {
      const before = neff;
      rejectGuess(currentGuess);
      if (numAsked > MAX_QUESTIONS) {
        setState('lost');
      } else {
        think();
        showChange(before);
        note = 'Hmm! Let me keep asking...'; noteColor = PINK;
        react('shocked', 1.4);
      }
    } else if (key === 'u') {
      undo();
    }
  } else if (state !== 'thinking') {
    newGame();
  }
}

function update() {
  if (state === 'thinking' && now() - thinkStarted >= 0.38) {  // linger a beat so it visibly thinks
    if (nextQ !== null) {
      currentQ = nextQ;
      setState('question');
    } else {
      currentGuess = topObject();
      setState('guess');
    }
  }
}

// ------------------------------------------------------------------------------- painting

const TOUCH = matchMedia('(pointer: coarse)').matches;
let lastPaint = null;
const djinnAt = { x: 60, y: 90 };

function paint() {
  const t = now(), dt = lastPaint === null ? 1 / 60 : min(0.05, t - lastPaint);
  lastPaint = t;
  texts.length = 0;
  buttons = [];
  color(BG);
  pixels.fill(ink);

  const n = counted(), c = closeness(n);
  const px = 18, py = H - 33;                 // the pile's bottom-left
  let x = 60, y = 90 + sin(t * 2.2) * 2.5;    // the djinn
  const o = { color: heat(c), lx: 0.6, ly: -0.15, sy: 1 + sin(t * 2.2 + 1.2) * 0.02 };  // it breathes as it bobs
  const m = mood && t < mood.till ? mood : null, me = m ? t - m.t0 : 0;
  const bx = 122, by = 26, bw = W - 130, footer = H - 19;
  const e = t - stateSince, pop = easeBack(min(1, e / 0.22)), shown = e > 0.1;
  const pileFresh = t - pile.changed < 0.55;

  // a nod for yes, a shake of the head for no
  if (gesture) {
    const g = t - gesture.t0;
    if (gesture.kind === 'nod' && g < 0.4) {
      const s = sin(g / 0.4 * pi);
      y += 3.5 * s;
      o.sy = 1 - 0.07 * s;
      o.sx = 1 + 0.05 * s;
    } else if (gesture.kind === 'shake' && g < 0.45) {
      x += sin(g * 40) * 2.5 * (1 - g / 0.45);
    }
  }

  // Where it looks: at you, at the question, at the pile while blobs pop, up while it thinks.
  // Reactions overrule all of it.
  const look = (lx, ly) => { o.lx = lx; o.ly = ly; };
  const glance = (t + 0.7) % 5 < 1.3;
  if (state === 'title') look(...(e < 1.8 ? [-0.1, 0.8] : glance ? [0, 0.1] : [0.9, -0.3]));
  else if (state === 'thinking') look(...(pileFresh ? [-0.1, 0.9] : [0.45 + 0.35 * Math.sign(sin(t * 4.5)), -0.85]));
  else if (state === 'question') look(...(e < 1.3 ? [0.75, -0.3] : (e - 1.3) % 4.5 < 3 ? [0, 0.1] : [0.75, -0.25]));
  else if (state === 'guess') look(0.75, -0.1);
  else if (state === 'won') look(0, 0);
  else if (state === 'lost') look(0, 0.6);
  const [dx, dy] = reactPose(o, m, me);
  djinnAt.x = x + dx;
  djinnAt.y = y + dy;
  // the little blobs watch the djinn
  const tx = x, ty = y;

  if (state === 'title') {
    const k = min(1, e / 0.6), s = easeOut(k) + sin(k * pi) * 0.25;
    drawPile(px, py, t, tx, ty);
    o.sx = (o.sx ?? 1) * s;
    o.sy = (o.sy ?? 1) * s;
    moveEyes(t, dt, o.eyes ?? 'open', o.lx, o.ly);
    djinn(x, y, t, dt, o);
    reactMarks(m, me, x, y);
    // the letters drop in one by one, then ripple
    setFont('b', 24);
    const word = 'DJINN', cols = [BLUE, PURPLE, PINK, ORANGE, TEAL];
    let lx = 214 - textWidth(word) / 2;
    [...word].forEach((ch, i) => {
      const d = ramp(e, 0.2 + i * 0.08, 0.45);
      const drop = d < 0.7 ? -40 * (1 - d / 0.7) ** 2 : -4 * sin((d - 0.7) / 0.3 * pi);
      color(mix(BG, cols[i], min(1, d * 3)));
      if (d > 0) text(ch, lx, 38 + drop + sin(t * 3 - (i + 1) * 0.7) * 2 * ramp(e, 1.1, 0.8));
      lx += textWidth(ch);
    });
    setFont('r', 11);
    color(mix(BG, INK, ramp(e, 0.7, 0.4)));
    centered('Think of any thing at all.', 214, 82);
    color(mix(BG, INK, ramp(e, 0.85, 0.4)));
    centered("I'll read your mind.", 214, 99);
    setFont('r', 9);
    color(mix(BG, SUB, ramp(e, 1.0, 0.4)));
    centered(`I know ${N.toLocaleString('en-US')} things.`, 214, 122);
    if (e > 1.3 && (t % 1.4 < 1)) {
      setFont('b', 10);
      color(BLUE);
      centered(TOUCH ? 'tap to start' : 'press enter', 214, 150);
    }
    buttons.push({ x: 0, y: 0, w: W, h: H, key: 'enter' });
    return flush();
  }

  if (state === 'won') confetti(t, e);
  statusBar(n, t);
  drawPile(px, py, t, tx, ty, state === 'won');
  drawPopup(px, py, t);

  if (state === 'thinking') {
    o.form = o.form ?? 'cloud';
    moveEyes(t, dt, o.eyes ?? 'open', o.lx, o.ly);
    djinn(x + dx, y + dy, t, dt, o);
    reactMarks(m, me, x + dx, y + dy);
    if (lastBubble && e < 0.1) bubble(...lastBubble, 1 - easeOut(e / 0.1));
    typing(bx + 6, by + 6, t, easeBack(ramp(e, 0.08, 0.22)));
  } else if (state === 'question') {
    moveEyes(t, dt, o.eyes ?? 'open', o.lx, o.ly);
    warmSparkles(x, y, t, c);
    djinn(x + dx, y + dy, t, dt, o);
    reactMarks(m, me, x + dx, y + dy);
    setFont('b', 16);
    let lines = wrap(D.questions[currentQ], bw - 24), lh = 21, size = 16;
    if (lines.length > 4 || (note && lines.length > 3)) {
      setFont('b', 12);
      lines = wrap(D.questions[currentQ], bw - 24);
      lh = 16;
      size = 12;
    }
    const fit = max(64, 24 + lines.length * lh + (note ? 16 : 0));  // the bubble hugs the text
    lastBubble = [bx, by, bw, fit, x + 24 + dx, y - 4 + dy];
    bubble(...lastBubble, pop);
    if (shown) {
      const typed = floor((e - 0.1) * 150);
      let ty = by + 12;
      if (note) {
        setFont('i', 9);
        color(noteColor);
        text(note, bx + 12, ty);
        ty += 16;
      }
      color(INK);
      setFont('b', size);
      typeOut(lines.map((line, i) => [line, bx + 12, ty + i * lh]), typed);
    }
    keys([['Y', 'yes', TEAL, 'y'], ['N', 'no', PINK, 'n'], ['S', 'skip', AMBER, 's'], ['U', 'undo', PURPLE, 'u']], footer, t);
  } else if (state === 'guess') {
    // a beat of suspense, then the name drops in with a burst of sparkles
    const reveal = ramp(e, 0.45, 0.3), hop = reveal > 0 && reveal < 1 ? sin(reveal * pi) * 5 : 0;
    Object.assign(o, { form: 'diamond' });
    moveEyes(t, dt, o.eyes ?? (reveal > 0 ? 'open' : 'round'), o.lx, o.ly);
    warmSparkles(x, y, t, 1);
    djinn(x + 3, y - hop, t, dt, o);
    reactMarks(m, me, x + 3, y - hop);
    lastBubble = [bx, by, bw, 112, x + 26, y - 2 - hop];
    bubble(...lastBubble, pop);
    if (shown) {
      setFont('r', 11);
      color(SUB);
      typeOut([["I think it's...", bx + bw / 2 - textWidth("I think it's...") / 2, by + 14]], floor((e - 0.1) * 40));
      setFont('b', 24);
      const name = D.objects[currentGuess];
      let lh = 28;
      if (textWidth(name) > bw - 20) { setFont('b', 16); lh = 20; }
      const lines = wrap(name, bw - 20);
      if (reveal > 0) {
        color(mix(WHITE, INK, min(1, reveal * 2)));
        const drop = -8 * (1 - easeBack(reveal));
        lines.forEach((line, i) => centered(line, bx + bw / 2, by + 36 + i * lh + drop));
        burst(bx + bw / 2, by + 48, e - 0.45, 30, 40, 0.7);
      }
      if (e > 0.85) {
        setFont('b', 10);
        color(mix(WHITE, heat(c), ramp(e, 0.85, 0.25)));
        centered(`${round(conf * 100)}% sure`, bx + bw / 2, by + 42 + lines.length * lh);
      }
    }
    keys([['Y', 'yes!', TEAL, 'y'], ['N', 'no', PINK, 'n'], ['U', 'undo', PURPLE, 'u']], footer, t);
  } else if (state === 'won') {
    const air = abs(sin(t * 6)), ground = (1 - air) ** 6, jump = air * 9;
    Object.assign(o, { form: 'round', sy: 1 - 0.14 * ground + 0.05 * air, sx: 1 + 0.12 * ground - 0.03 * air });
    moveEyes(t, dt, 'happy', o.lx, o.ly);
    djinn(x, y - jump, t, dt, o);
    bubble(bx, by - 2, bw, 156, x + 24, y - jump - 4, pop);
    if (shown) {
      color(INK);
      setFont('b', 16);
      centered('I knew it!', bx + bw / 2, by + 8);
      setFont('b', 12);
      const lines = wrap(D.objects[currentGuess], bw - 24);
      lines.forEach((line, i) => centered(line, bx + bw / 2, by + 30 + i * 15));
      setFont('r', 9);
      color(SUB);
      centered(`in ${numAsked} question${numAsked === 1 ? '' : 's'}`, bx + bw / 2, by + 32 + lines.length * 15);
      chart(bx + 14, by + 72, bw - 28, 52, true, e - 0.25);
      setFont('r', 7);
      color(mix(WHITE, SUB, ramp(e, 0.6, 0.3)));
      centered('how fast I narrowed it down', bx + bw / 2, by + 130);
    }
    keys([['enter', 'play again', BLUE, 'enter']], footer, t);
  } else if (state === 'lost') {
    Object.assign(o, { form: 'puddle', color: mix(heat(c), GRAY, 0.75), sx: (o.sx ?? 1) + sin(t * 1.5) * 0.03 });
    moveEyes(t, dt, o.eyes ?? 'sad', o.lx, o.ly);
    djinn(x, y + 12, t, dt, o);
    reactMarks(m, me, x, y + 12);
    bubble(bx, by, bw, 140, x + 24, y + 2, pop);
    if (shown) {
      color(INK);
      setFont('b', 16);
      centered('You stumped me!', bx + bw / 2, by + 12);
      setFont('r', 11);
      color(SUB);
      centered('Well played.', bx + bw / 2, by + 36);
      chart(bx + 14, by + 62, bw - 28, 52, false, e - 0.25);
      setFont('r', 7);
      color(mix(WHITE, SUB, ramp(e, 0.6, 0.3)));
      centered('how close I got', bx + bw / 2, by + 120);
    }
    keys([['enter', 'play again', BLUE, 'enter']], footer, t);
  }
  flush();
}

// ------------------------------------------------------------------------------- the page

// Scale the screen up by a whole number of device pixels per game pixel, so every pixel is the
// same size, leaving a margin of white around it.
function fit() {
  const dpr = window.devicePixelRatio || 1;
  const room = min(innerWidth * 0.92 / W, innerHeight * 0.86 / H);
  const scale = max(1, min(4 * dpr, floor(room * dpr))) / dpr;
  canvas.style.width = `${W * scale}px`;
  canvas.style.height = `${H * scale}px`;
}

const KEYS = { y: 'y', n: 'n', s: 's', '?': 's', u: 'u', Enter: 'enter', ' ': 'enter', Escape: 'escape' };

addEventListener('keydown', ev => {
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const key = KEYS[ev.key.length === 1 ? ev.key.toLowerCase() : ev.key];
  if (!key) return;
  ev.preventDefault();
  press(key);
});

function track(ev) {
  const r = canvas.getBoundingClientRect();
  pointer.x = (ev.clientX - r.left) / r.width * W;
  pointer.y = (ev.clientY - r.top) / r.height * H;
  pointer.inside = true;
}

function buttonAt() {
  return buttons.find(b => pointer.x >= b.x && pointer.x < b.x + b.w && pointer.y >= b.y && pointer.y < b.y + b.h);
}

canvas.addEventListener('pointerdown', ev => {
  track(ev);
  if ((pointer.x - djinnAt.x) ** 2 + (pointer.y - djinnAt.y) ** 2 < R * R && state !== 'thinking') {
    ev.preventDefault();
    react('boop', 0.9);    // boop
    return;
  }
  const b = buttonAt();
  if (b) {
    ev.preventDefault();
    press(b.key);
  }
});

canvas.addEventListener('pointermove', ev => {
  track(ev);
  const onDjinn = (pointer.x - djinnAt.x) ** 2 + (pointer.y - djinnAt.y) ** 2 < R * R;
  canvas.style.cursor = buttonAt() || onDjinn ? 'pointer' : 'default';
});

canvas.addEventListener('pointerleave', () => { pointer.inside = false; });

addEventListener('resize', fit);

function frame() {
  update();
  paint();
  requestAnimationFrame(frame);
}

fit();
title();
requestAnimationFrame(frame);

// For tests: drive the game and look at it without a person.
window.djinn = { press, state: () => ({ state, question: D.questions[currentQ], guess: D.objects[currentGuess], neff, mood: mood && mood.kind, note }) };
})();
