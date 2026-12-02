// Nonogram solver, written from scratch (stdlib only, deterministic).
// Method: exact per-line DP (every block placement consistent with the
// known cells) propagated to a fixed point; when that stalls, probing
// at the root (try one cell both ways, keep what both trials agree on /
// what a contradiction rules out); when probing stalls, depth-first
// search branching on the first unknown cell of the most constrained
// line. Work is budgeted in line solves, never in wall-clock time, so
// two runs on the same input are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    w: w!, h: h!,
    rows: lines.slice(1, 1 + h!).map(clue),
    cols: lines.slice(1 + h!, 1 + h! + w!).map(clue),
  };
}

// Per-puzzle scratch, reused across all line solves (no allocation in
// the hot loop beyond the two DP tables, sized to the longest line).
class Ctx {
  pref: Uint8Array;
  suff: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  noFilled: Int32Array;
  noEmpty: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  work = 0;
  limit: number;
  constructor(p: Puzzle, limit: number) {
    const L = Math.max(p.w, p.h);
    let k = 0;
    for (const c of p.rows) k = Math.max(k, c.length);
    for (const c of p.cols) k = Math.max(k, c.length);
    this.pref = new Uint8Array((k + 1) * (L + 1));
    this.suff = new Uint8Array((k + 1) * (L + 1));
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
    this.noFilled = new Int32Array(L + 1);
    this.noEmpty = new Int32Array(L + 1);
    this.rowBuf = new Int8Array(p.w);
    this.rowOut = new Int8Array(p.w);
    this.colBuf = new Int8Array(p.h);
    this.colOut = new Int8Array(p.h);
    this.limit = limit;
  }
}

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue`
// the block lengths. Writes every cell all consistent placements agree
// on into `out` (UNKNOWN where placements disagree). Returns false when
// no placement fits the known cells at all.
function solveLine(ctx: Ctx, line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const { pref, suff, canEmpty, fillMark, noFilled, noEmpty } = ctx;
  for (let i = 0; i < L; i++) {
    noFilled[i + 1] = noFilled[i] + (line[i] === FILLED ? 1 : 0);
    noEmpty[i + 1] = noEmpty[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const cleanF = (a: number, b: number) => noFilled[b]! - noFilled[a]! === 0;
  const cleanE = (a: number, b: number) => noEmpty[b]! - noEmpty[a]! === 0;
  // pref[j][i]: blocks 0..j-1 fit inside [0, i). suff[j][i]: blocks j..k-1 fit inside [i, L).
  const W = L + 1;
  // Boundary cells the recurrences never write (shared scratch keeps
  // stale values across calls): no block fits in an empty prefix, and
  // blocks still to place never fit in an empty suffix.
  for (let j = 1; j <= k; j++) pref[j * W] = 0;
  for (let j = 0; j < k; j++) suff[j * W + L] = 0;
  for (let i = 0; i <= L; i++) pref[i] = cleanF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const row = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = pref[row + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && cleanE(s, i)) {
        ok = j === 1 ? pref[s] === 1 : s >= 1 && line[s - 1] !== FILLED && pref[prev + s - 1] === 1;
      }
      pref[row + i] = ok ? 1 : 0;
    }
  }
  if (pref[k * W + L] !== 1) return false;
  for (let i = 0; i <= L; i++) suff[k * W + i] = cleanF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const row = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && suff[row + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && cleanE(i, e)) {
        ok = j === k - 1 ? suff[k * W + e] === 1 : e < L && line[e] !== FILLED && suff[next + e + 1] === 1;
      }
      suff[row + i] = ok ? 1 : 0;
    }
  }
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue; // a known filled cell can never be empty
    for (let j = 0; j <= k; j++) {
      if (pref[j * W + c] === 1 && suff[j * W + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!cleanE(s, s + len)) continue;
      const left = j === 0 ? pref[s] === 1 : s >= 1 && line[s - 1] !== FILLED && pref[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? suff[k * W + e] === 1 : e < L && line[e] !== FILLED && suff[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

// Propagate line solving to a fixed point, in place. Dirty rows/cols
// limit re-solving to affected lines (all lines dirty when seeds null).
function propagate(ctx: Ctx, p: Puzzle, grid: Int8Array, rowDirty: Uint8Array | null, colDirty: Uint8Array | null): Status {
  const { w: W, h: H } = p;
  const rd = rowDirty ?? new Uint8Array(H).fill(1);
  const cd = colDirty ?? new Uint8Array(W).fill(1);
  const { rowBuf, rowOut, colBuf, colOut } = ctx;
  let passes = 0;
  for (let more = true; more;) {
    if (++passes > 4 * (W + H) + 10) return 'stuck'; // cells only ever settle; guard against oscillation
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'stuck';
      if (!solveLine(ctx, rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; cd[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'stuck';
      if (!solveLine(ctx, colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rd[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { w: W, h: H } = p;
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let r = 0;
    for (const c of cells) {
      if (c === FILLED) r++;
      else if (r > 0) { out.push(r); r = 0; }
    }
    if (r > 0) out.push(r);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

// One trial: set `cell` to `value`, propagate from its row+column only.
function trial(ctx: Ctx, p: Puzzle, grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const rd = new Uint8Array(p.h);
  const cd = new Uint8Array(p.w);
  rd[(cell / p.w) | 0] = 1;
  cd[cell % p.w] = 1;
  return { grid: g, status: propagate(ctx, p, g, rd, cd) };
}

// Probing: every unknown cell (most constrained lines first) tried both
// ways, repeated until a full pass moves nothing. A contradiction rules
// a value out, agreement between the trials settles cells. This is what
// cracks puzzles whose line solving stalls but whose cells are still
// forced one by one; it costs a full trial per cell, so the work budget
// is the only guard.
function probe(ctx: Ctx, p: Puzzle, grid: Int8Array): Status {
  let status = propagate(ctx, p, grid, null, null);
  if (status !== 'stuck') return status;
  const { w: W, h: H } = p;
  for (let moved = true; moved;) {
    moved = false;
    const lines: { idx: number; isRow: boolean; n: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ idx: y, isRow: true, n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ idx: x, isRow: false, n });
    }
    lines.sort((a, b) => a.n - b.n || a.idx - b.idx);
    const order: number[] = [];
    const seen = new Uint8Array(W * H);
    for (const ln of lines) {
      if (ln.isRow) {
        for (let x = 0; x < W; x++) {
          const c = ln.idx * W + x;
          if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; order.push(c); }
        }
      } else {
        for (let y = 0; y < H; y++) {
          const c = y * W + ln.idx;
          if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; order.push(c); }
        }
      }
    }
    for (const cell of order) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.work > ctx.limit) return 'stuck';
      const a = trial(ctx, p, grid, cell, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(ctx, p, grid, cell, EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          const r = propagate(ctx, p, grid, null, null);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Branch cell: first unknown cell of the line with the fewest unknowns.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { w: W, h: H } = p;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

// Depth-first search: probing once at the root, line propagation at
// every node. Propagation below the root is incremental: the parent was
// already at a fixed point, so only the branched cell's row and column
// can move (this is what makes deep search affordable). Returns the
// solved grid or null.
function search(ctx: Ctx, p: Puzzle): Int8Array | null {
  let exhausted = false;
  const visit = (grid: Int8Array, depth: number, dr: number, dc: number): Int8Array | null => {
    if (exhausted) return null;
    const g = grid.slice();
    let status: Status;
    if (depth === 0) {
      status = probe(ctx, p, g);
    } else {
      const rd = new Uint8Array(p.h);
      const cd = new Uint8Array(p.w);
      rd[dr] = 1;
      cd[dc] = 1;
      status = propagate(ctx, p, g, rd, cd);
    }
    if (ctx.work > ctx.limit) { exhausted = true; return null; }
    if (status === 'solved') return g;
    if (status !== 'stuck') return null;
    const cell = branchCell(p, g);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const next = g.slice();
      next[cell] = v;
      const found = visit(next, depth + 1, (cell / p.w) | 0, cell % p.w);
      if (found) return found;
      if (exhausted) return null;
    }
    return null;
  };
  return visit(new Int8Array(p.w * p.h), 0, -1, -1);
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; work: number } {
  // Work budget scales with puzzle size (deterministic, no clock).
  // Sized so the whole 10-puzzle set stays well inside the 60 s wall
  // limit: the small tiers solve in a few thousand line solves, the big
  // tier gets ~260-290k each (~8 s). Unsolved big puzzles are left as a
  // valid partial grid rather than burning the whole run.
  const ctx = new Ctx(p, 20000 + 35 * p.w * p.h);
  const found = search(ctx, p);
  if (found) return { grid: found, work: ctx.work };
  // Fallback: bounded probing from scratch, unknowns left empty.
  const ctx2 = new Ctx(p, 60000);
  const grid = new Int8Array(p.w * p.h);
  probe(ctx2, p, grid);
  return { grid, work: ctx.work };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const t0 = Date.now();
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, work } = solvePuzzle(p);
  const rows: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  console.error(`${id}: ${p.w}x${p.h} solved=${verify(p, grid)} work=${work} ${Date.now() - t0}ms`);
}
