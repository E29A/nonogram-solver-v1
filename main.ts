// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Method: exact DP line solving + propagation, belief propagation over row/column
// chain factors (forward-backward per line), confidence decimation with
// backtracking, and a DFS finish on the remaining unknowns. Deterministic:
// budgets count BP iterations / DFS nodes, never wall clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const clamp30 = (x) => (x > 30 ? 30 : x < -30 ? -30 : x);

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

function clueOf(cells) {
  const r = [];
  let run = 0;
  for (const c of cells) {
    if (c) run++;
    else if (run) { r.push(run); run = 0; }
  }
  if (run) r.push(run);
  return r;
}
const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

// Automaton states for one line clue: (k, r) = k blocks done, r cells of block k
// filled so far (r = clue[k] means block complete, separator not yet consumed),
// plus a final state. Transitions per cell: fill / empty.
function buildAutomaton(clue) {
  const m = clue.length;
  const id = new Map();
  const states = [];
  const get = (k, r) => {
    const key = k * 128 + r;
    if (!id.has(key)) { id.set(key, states.length); states.push([k, r]); }
    return id.get(key);
  };
  for (let k = 0; k < m; k++) for (let r = 0; r <= clue[k]; r++) get(k, r);
  const fin = get(m, 0);
  const S = states.length;
  const nextFill = new Int32Array(S).fill(-1);
  const nextEmpty = new Int32Array(S).fill(-1);
  for (let s = 0; s < S; s++) {
    const [k, r] = states[s];
    if (k < m && r < clue[k]) nextFill[s] = get(k, r + 1);
    if (k === m) nextEmpty[s] = fin;
    else if (r === 0) nextEmpty[s] = s;
    else if (r === clue[k]) nextEmpty[s] = get(k + 1, 0);
  }
  const accept = new Uint8Array(S);
  accept[fin] = 1;
  if (m > 0) accept[get(m - 1, clue[m - 1])] = 1;
  return { S, nextFill, nextEmpty, accept, start: m > 0 ? get(0, 0) : fin };
}

class Solver {
  constructor(p) {
    this.p = p;
    this.w = p.w;
    this.h = p.h;
    this.N = p.w * p.h;
    this.fixed = new Int8Array(this.N); // +1 filled, -1 empty, 0 unknown
    this.cells = new Int8Array(this.N); // 1 filled, 2 empty, 0 unknown
    this.msgR = new Float64Array(this.N);
    this.msgC = new Float64Array(this.N);
    this.bias = new Float64Array(this.N); // reinforcement field
    this.lines = [];
    for (let y = 0; y < p.h; y++)
      this.lines.push({ clue: p.rows[y], start: y * p.w, step: 1, len: p.w, cross: (i) => p.h + i, auto: buildAutomaton(p.rows[y]) });
    for (let x = 0; x < p.w; x++)
      this.lines.push({ clue: p.cols[x], start: x, step: p.w, len: p.h, cross: (i) => i, auto: buildAutomaton(p.cols[x]) });
    // scratch buffers (max line 70, max states ~90)
    this.F = new Float64Array(71 * 96);
    this.B = new Float64Array(71 * 96);
    this.eF = new Uint8Array(71 * 40);
    this.eB = new Uint8Array(71 * 40);
    this.pe = new Int32Array(72);
    this.diff = new Int32Array(72);
    this.sep = new Uint8Array(71);
    this.forced = new Int8Array(71);
    this.lc = new Int8Array(71);
    this.u = new Float64Array(71);
    this.post = new Float64Array(71);
    this.aArr = new Float64Array(71);
    this.work = 0;
    this.backtracks = 0;
    this.workPerIter = (p.w * p.h) / 4096;
  }

  setFixed(i, v) {
    this.fixed[i] = v;
    this.cells[i] = v === 1 ? 1 : v === -1 ? 2 : 0;
  }
  rebuildCells() {
    for (let i = 0; i < this.N; i++) this.cells[i] = this.fixed[i] === 1 ? 1 : this.fixed[i] === -1 ? 2 : 0;
  }
  tot(i) {
    return this.fixed[i] ? this.fixed[i] * 30 : this.msgR[i] + this.msgC[i] + this.bias[i];
  }

  // Exact line solver: forced cells for one line, or null on contradiction.
  solveLineExact(cells, clue) {
    const n = cells.length, m = clue.length, W = m + 1;
    const F = this.eF, B = this.eB, pe = this.pe, diff = this.diff, sep = this.sep, forced = this.forced;
    F.fill(0, 0, (n + 1) * W);
    B.fill(0, 0, (n + 1) * W);
    sep.fill(0, 0, n);
    pe[0] = 0;
    for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (cells[i] === 2 ? 1 : 0);
    F[0] = 1;
    for (let i = 0; i <= n; i++)
      for (let k = 0; k <= m; k++) {
        if (!F[i * W + k]) continue;
        if (i < n && cells[i] !== 1) F[(i + 1) * W + k] = 1;
        if (k < m) {
          const L = clue[k];
          if (i + L <= n && pe[i + L] - pe[i] === 0) {
            if (i + L === n) F[n * W + k + 1] = 1;
            else if (cells[i + L] !== 1) F[(i + L + 1) * W + k + 1] = 1;
          }
        }
      }
    if (!F[n * W + m]) return null;
    B[n * W + m] = 1;
    for (let i = n; i >= 0; i--)
      for (let k = m; k >= 0; k--) {
        if (i === n && k === m) continue;
        let v = 0;
        if (i < n && cells[i] !== 1 && B[(i + 1) * W + k]) v = 1;
        if (!v && k < m) {
          const L = clue[k];
          if (i + L <= n && pe[i + L] - pe[i] === 0) {
            if (i + L === n) v = B[n * W + k + 1];
            else if (cells[i + L] !== 1) v = B[(i + L + 1) * W + k + 1];
          }
        }
        B[i * W + k] = v;
      }
    diff.fill(0, 0, n + 1);
    for (let k = 0; k < m; k++) {
      const L = clue[k];
      for (let s = 0; s + L <= n; s++) {
        if (!F[s * W + k] || pe[s + L] - pe[s] !== 0) continue;
        const ok = s + L === n ? B[n * W + k + 1] : cells[s + L] !== 1 && B[(s + L + 1) * W + k + 1];
        if (ok) {
          diff[s]++;
          diff[s + L]--;
          if (s + L < n) sep[s + L] = 1;
        }
      }
    }
    let cover = 0;
    for (let i = 0; i < n; i++) {
      cover += diff[i];
      const canF = cover > 0;
      let canE = sep[i] === 1;
      if (!canE && cells[i] !== 1)
        for (let k = 0; k <= m; k++)
          if (F[i * W + k] && B[(i + 1) * W + k]) { canE = true; break; }
      if (canF && !canE) forced[i] = 1;
      else if (canE && !canF) forced[i] = 2;
      else if (!canF && !canE) return null;
      else forced[i] = 0;
    }
    return forced;
  }

  // Propagate exact forced cells. seedLines: line indices to start from
  // (null = all). trail collects newly fixed cell indices for undo.
  propagate(trail, seedLines) {
    const lines = this.lines;
    const inQ = new Uint8Array(lines.length);
    const q = [];
    const seed = seedLines ?? lines.map((_, i) => i);
    for (const li of seed) if (!inQ[li]) { inQ[li] = 1; q.push(li); }
    while (q.length) {
      const li = q.pop();
      inQ[li] = 0;
      const L = lines[li];
      for (let i = 0; i < L.len; i++) this.lc[i] = this.cells[L.start + i * L.step];
      const f = this.solveLineExact(this.lc.subarray(0, L.len), L.clue);
      if (!f) return false;
      for (let i = 0; i < L.len; i++) {
        if (!f[i]) continue;
        const idx = L.start + i * L.step;
        if (this.cells[idx] === 0) {
          this.setFixed(idx, f[i] === 1 ? 1 : -1);
          if (trail) trail.push(idx);
          const c = L.cross(i);
          if (!inQ[c]) { inQ[c] = 1; q.push(c); }
        } else if (this.cells[idx] !== f[i]) return false;
      }
    }
    return true;
  }
  undo(trail) {
    for (const i of trail) this.setFixed(i, 0);
  }

  // Weighted line marginals (probability domain, per-layer scaling).
  // u: external logits; writes posterior logits into this.post. Null if impossible.
  lineMarginals(u, line) {
    const n = line.len;
    const { S, nextFill, nextEmpty, accept, start } = line.auto;
    const F = this.F, B = this.B, aArr = this.aArr;
    for (let i = 0; i < n; i++) aArr[i] = 1 / (1 + Math.exp(-u[i]));
    F.fill(0, 0, (n + 1) * S);
    B.fill(0, 0, (n + 1) * S);
    F[start] = 1;
    for (let i = 0; i < n; i++) {
      const a = aArr[i], b = 1 - a;
      const fi = i * S, fj = (i + 1) * S;
      let mx = 0;
      for (let s = 0; s < S; s++) {
        const fv = F[fi + s];
        if (fv === 0) continue;
        const nf = nextFill[s], ne = nextEmpty[s];
        if (nf >= 0) { const v = (F[fj + nf] += fv * a); if (v > mx) mx = v; }
        if (ne >= 0) { const v = (F[fj + ne] += fv * b); if (v > mx) mx = v; }
      }
      if (mx === 0) return null;
      const inv = 1 / mx;
      for (let s = 0; s < S; s++) F[fj + s] *= inv;
    }
    let anyAccept = 0;
    for (let s = 0; s < S; s++) if (accept[s]) { B[n * S + s] = 1; anyAccept += F[n * S + s]; }
    if (anyAccept === 0) return null;
    for (let i = n - 1; i >= 0; i--) {
      const a = aArr[i], b = 1 - a;
      const fi = i * S, bj = (i + 1) * S;
      // marginal for cell i from F[i] and B[i+1]
      let mf = 0, me = 0;
      for (let s = 0; s < S; s++) {
        const fv = F[fi + s];
        if (fv === 0) continue;
        const nf = nextFill[s], ne = nextEmpty[s];
        if (nf >= 0) mf += fv * a * B[bj + nf];
        if (ne >= 0) me += fv * b * B[bj + ne];
      }
      this.post[i] = mf === 0 ? -30 : me === 0 ? 30 : clamp30(Math.log(mf / me));
      let mx = 0;
      for (let s = 0; s < S; s++) {
        const nf = nextFill[s], ne = nextEmpty[s];
        let v = 0;
        if (nf >= 0) v += a * B[bj + nf];
        if (ne >= 0) v += b * B[bj + ne];
        B[fi + s] = v;
        if (v > mx) mx = v;
      }
      if (mx === 0) return null;
      const inv = 1 / mx;
      for (let s = 0; s < S; s++) B[fi + s] *= inv;
    }
    return this.post;
  }

  bp(iters, damp, gamma) {
    const { w, h, fixed, msgR, msgC, bias } = this;
    for (let it = 0; it < iters; it++) {
      this.work += this.workPerIter;
      let maxCh = 0;
      for (let y = 0; y < h; y++) {
        const line = this.lines[y];
        let anyUnfixed = false;
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          this.u[x] = fixed[i] ? fixed[i] * 30 : msgC[i] + bias[i];
          if (!fixed[i]) anyUnfixed = true;
        }
        if (!anyUnfixed) continue;
        const post = this.lineMarginals(this.u, line);
        if (!post) return false;
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (fixed[i]) continue;
          const nv = msgR[i] + damp * (clamp30(post[x] - msgC[i] - bias[i]) - msgR[i]);
          const ch = Math.abs(nv - msgR[i]);
          if (ch > maxCh) maxCh = ch;
          msgR[i] = nv;
        }
      }
      for (let x = 0; x < w; x++) {
        const line = this.lines[h + x];
        let anyUnfixed = false;
        for (let y = 0; y < h; y++) {
          const i = y * w + x;
          this.u[y] = fixed[i] ? fixed[i] * 30 : msgR[i] + bias[i];
          if (!fixed[i]) anyUnfixed = true;
        }
        if (!anyUnfixed) continue;
        const post = this.lineMarginals(this.u, line);
        if (!post) return false;
        for (let y = 0; y < h; y++) {
          const i = y * w + x;
          if (fixed[i]) continue;
          const nv = msgC[i] + damp * (clamp30(post[y] - msgR[i] - bias[i]) - msgC[i]);
          const ch = Math.abs(nv - msgC[i]);
          if (ch > maxCh) maxCh = ch;
          msgC[i] = nv;
        }
      }
      if (gamma)
        for (let i = 0; i < this.N; i++)
          if (!fixed[i]) {
            bias[i] += gamma * Math.tanh((msgR[i] + msgC[i] + bias[i]) / 2);
            if (bias[i] > 15) bias[i] = 15;
            else if (bias[i] < -15) bias[i] = -15;
          }
      if (maxCh < 0.005 && !gamma) break;
    }
    return true;
  }

  badLines(grid) {
    const { w, h, p } = this;
    let bad = 0;
    for (let y = 0; y < h; y++) if (!sameClue(clueOf(grid.subarray(y * w, y * w + w)), p.rows[y])) bad++;
    for (let x = 0; x < w; x++) {
      const col = new Uint8Array(h);
      for (let y = 0; y < h; y++) col[y] = grid[y * w + x];
      if (!sameClue(clueOf(col), p.cols[x])) bad++;
    }
    return bad;
  }
  rounded() {
    const g = new Uint8Array(this.N);
    for (let i = 0; i < this.N; i++) g[i] = this.tot(i) > 0 ? 1 : 0;
    return g;
  }
  unfixedList() {
    const r = [];
    for (let i = 0; i < this.N; i++) if (!this.fixed[i]) r.push(i);
    return r;
  }

  // DFS finish on remaining unknowns. Returns 'solved' | 'dead' | 'cap'.
  dfs(nodeCap, stats) {
    const unfixed = this.unfixedList();
    if (!unfixed.length) return this.badLines(this.rounded()) === 0 ? 'solved' : 'dead';
    if (stats.nodes >= nodeCap) return 'cap';
    let bestLine = null, bestCount = Infinity;
    for (const L of this.lines) {
      let c = 0;
      for (let i = 0; i < L.len; i++) if (!this.fixed[L.start + i * L.step]) c++;
      if (c > 0 && c < bestCount) { bestCount = c; bestLine = L; }
    }
    let cell = -1, bestConf = -1;
    for (let i = 0; i < bestLine.len; i++) {
      const idx = bestLine.start + i * bestLine.step;
      if (!this.fixed[idx] && Math.abs(this.tot(idx)) > bestConf) {
        bestConf = Math.abs(this.tot(idx));
        cell = idx;
      }
    }
    const first = this.tot(cell) > 0 ? 1 : -1;
    const y = (cell / this.w) | 0, x = cell % this.w;
    for (const v of [first, -first]) {
      stats.nodes++;
      const trail = [cell];
      this.setFixed(cell, v);
      let r = 'dead';
      if (this.propagate(trail, [y, this.h + x])) r = this.dfs(nodeCap, stats);
      if (r === 'solved') return 'solved';
      this.undo(trail);
      if (r === 'cap') return 'cap';
    }
    return 'dead';
  }

  // Branch on flipping least-confident cells in bad lines, warm BP after each
  // flip. Escapes reinforced-BP near-solution basins (bad lines <= 8).
  repairSearch(maxNodes, gamma, stats) {
    const g = this.rounded();
    const bad = this.badLines(g);
    if (bad === 0) {
      for (let i = 0; i < this.N; i++) if (!this.fixed[i]) this.setFixed(i, g[i] ? 1 : -1);
      return true;
    }
    if (stats.depth >= 6 || bad > 10 || stats.nodes >= maxNodes) return false;
    const cand = new Set();
    for (let y = 0; y < this.h; y++)
      if (!sameClue(clueOf(g.subarray(y * this.w, y * this.w + this.w)), this.p.rows[y]))
        for (let x = 0; x < this.w; x++) cand.add(y * this.w + x);
    for (let x = 0; x < this.w; x++) {
      const col = new Uint8Array(this.h);
      for (let y = 0; y < this.h; y++) col[y] = g[y * this.w + x];
      if (!sameClue(clueOf(col), this.p.cols[x]))
        for (let y = 0; y < this.h; y++) cand.add(y * this.w + x);
    }
    const list = [...cand]
      .filter((i) => !this.fixed[i])
      .sort((a, b) => Math.abs(this.tot(a)) - Math.abs(this.tot(b)))
      .slice(0, 8);
    const snap = this.snapshot();
    for (const cell of list) {
      this.restore(snap);
      this.setFixed(cell, g[cell] ? -1 : 1);
      stats.nodes++;
      if (!this.propagate(null, [(cell / this.w) | 0, this.h + (cell % this.w)])) continue;
      if (!this.bp(5, 0.7, gamma)) continue;
      stats.depth++;
      const ok = this.repairSearch(maxNodes, gamma, stats);
      stats.depth--;
      if (ok) return true;
      if (stats.nodes >= maxNodes) break;
    }
    this.restore(snap);
    return false;
  }

  snapshot() {
    return { fixed: Int8Array.from(this.fixed), msgR: Float64Array.from(this.msgR), msgC: Float64Array.from(this.msgC), bias: Float64Array.from(this.bias) };
  }
  restore(s) {
    this.fixed.set(s.fixed);
    this.msgR.set(s.msgR);
    this.msgC.set(s.msgC);
    this.bias.set(s.bias);
    this.rebuildCells();
  }

  // One decimation attempt. workCap in BP iterations.
  attempt(damp, batchFrac, seed, workCap, gamma) {
    this.fixed.fill(0);
    this.cells.fill(0);
    this.msgR.fill(0);
    this.msgC.fill(0);
    this.bias.fill(0);
    if (seed) {
      let s = (seed * 2654435761 + this.N * 97 + this.w * 13 + this.h) >>> 0;
      const rnd = () => {
        s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
        return s / 4294967296 - 0.5;
      };
      for (let i = 0; i < this.N; i++) { this.msgR[i] = rnd() * 3; this.msgC[i] = rnd() * 3; }
    }
    this.work = 0;
    this.softCap = 0;
    if (!this.propagate(null, null)) return { solved: false, grid: this.rounded(), bad: this.badLines(this.rounded()) };
    const ok = this.rec(damp, batchFrac, 0, workCap, gamma);
    const grid = this.rounded();
    return { solved: ok, grid, bad: this.badLines(grid) };
  }

  rec(damp, batchFrac, depth, workCap, gamma) {
    let cap = batchFrac;
    for (let round = 0; round < 300; round++) {
      const unfixed = this.unfixedList();
      if (!unfixed.length) return this.badLines(this.rounded()) === 0;
      if (this.work > workCap || (this.softCap && this.work > this.softCap)) return false;
      if (unfixed.length <= 220) {
        const stats = { nodes: 0 };
        const r = this.dfs(4000, stats);
        this.work += stats.nodes / 50;
        if (r === 'solved') return true;
        if (r === 'dead') return false;
        // cap: fall through to decimation
      }
      if (depth === 0 && round === 0) {
        // Reinforced BP in chunks; stop early when solved or near-solved.
        for (let chunk = 0; chunk < 11; chunk++) {
          if (!this.bp(10, damp, gamma)) return false;
          const bad = this.badLines(this.rounded());
          if (bad === 0) {
            const g0 = this.rounded();
            for (let i = 0; i < this.N; i++) if (!this.fixed[i]) this.setFixed(i, g0[i] ? 1 : -1);
            return true;
          }
          if ((chunk >= 6 && bad <= 8) || (chunk >= 4 && bad <= 4)) break;
        }
        const badNow = this.badLines(this.rounded());
        if (badNow <= 8) {
          const snap0 = this.snapshot();
          const stats = { nodes: 0, depth: 0 };
          if (this.repairSearch(48, gamma, stats)) return true;
          this.restore(snap0);
          this.softCap = this.work + 40;
        }
      } else if (!this.bp(8, damp, gamma)) return false;
      const g = this.rounded();
      if (this.badLines(g) === 0) {
        for (let i = 0; i < this.N; i++) if (!this.fixed[i]) this.setFixed(i, g[i] ? 1 : -1);
        return true;
      }
      unfixed.sort((a, b) => Math.abs(this.tot(b)) - Math.abs(this.tot(a)));
      const batch = Math.max(1, Math.min(unfixed.length, Math.ceil(unfixed.length * cap)));
      const snap = this.snapshot();
      const seedLines = [];
      for (let j = 0; j < batch; j++) {
        const i = unfixed[j];
        this.setFixed(i, this.tot(i) > 0 ? 1 : -1);
        seedLines.push((i / this.w) | 0, this.h + (i % this.w));
      }
      if (this.propagate(null, seedLines) && this.rec(damp, cap, depth + 1, workCap, gamma)) return true;
      this.restore(snap);
      this.backtracks++;
      if (batch > 1) {
        cap = (batch >> 1) / unfixed.length;
        continue;
      }
      const i = unfixed[0];
      this.setFixed(i, this.tot(i) > 0 ? -1 : 1);
      if (this.propagate(null, [(i / this.w) | 0, this.h + (i % this.w)]) && this.rec(damp, batchFrac, depth + 1, workCap, gamma)) return true;
      this.restore(snap);
      return false;
    }
    return false;
  }
}

const ATTEMPTS = [
  // [damping, decimation batch fraction, init seed, reinforcement gamma]
  [0.7, 0.05, 0, 0.02],
  [0.7, 0.05, 1, 0.03],
  [0.7, 0.03, 2, 0.015],
  [0.6, 0.05, 3, 0.05],
  [0.8, 0.04, 4, 0.01],
  [0.7, 0.02, 5, 0.04],
  [0.65, 0.06, 6, 0.025],
  [0.75, 0.03, 7, 0.008],
];

function solveAll(puzzles) {
  // puzzles: [{id, p}] -> Map id -> {grid, solved, bad, attempts, work}
  const results = new Map();
  const order = [...puzzles].sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
  const state = new Map(order.map(({ id }) => [id, { nextAttempt: 0, best: null, work: 0 }]));
  let totalWork = 0;
  const TOTAL_WORK_CAP = 1700; // BP iterations across all puzzles/attempts
  for (let pass = 0; pass < ATTEMPTS.length; pass++) {
    for (const { id, p } of order) {
      const st = state.get(id);
      if (st.best && st.best.solved) continue;
      if (totalWork > TOTAL_WORK_CAP) break;
      const [damp, batch, seed, gamma] = ATTEMPTS[st.nextAttempt++];
      const solver = new Solver(p);
      const r = solver.attempt(damp, batch, seed, 420, gamma);
      totalWork += solver.work;
      st.work += solver.work;
      if (!st.best || r.bad < st.best.bad) st.best = { ...r, attempts: st.nextAttempt };
      if (process.env.NONO_DEBUG)
        console.error(id, `${p.w}x${p.h}`, 'attempt', st.nextAttempt, r.solved ? 'SOLVED' : 'bad=' + r.bad, 'work', solver.work.toFixed(0), 'backtracks', solver.backtracks);
    }
  }
  for (const { id } of puzzles) {
    const st = state.get(id);
    results.set(id, { ...st.best, work: st.work });
  }
  return results;
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const puzzles = [];
  for (const id of readdirSync(I).sort()) {
    try {
      puzzles.push({ id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) });
    } catch {
      // unreadable instance: still emit nothing for it; others proceed
    }
  }
  const results = solveAll(puzzles);
  for (const { id, p } of puzzles) {
    const { grid } = results.get(id);
    const rows = [];
    for (let y = 0; y < p.h; y++) {
      let row = '';
      for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] ? '#' : '.';
      rows.push(row);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();

export { Solver, parsePuzzle, solveAll, buildAutomaton };
