// Rubik's Cube solver entry for make.fun rubiks-cube-solver-01-run-20261129.
//
// Strategy: the two-phase engine (twophase.mjs) is run not once but in six
// different frames of the same cube, and the shortest solution wins:
//   - three whole-cube rotations, so the two-phase subgroup <U, D, R2, F2,
//     L2, B2> is tried with each of the three opposite-face pairs on U/D;
//   - the cube and its inverse in each rotation (solving the inverse and
//     inverting its moves solves the cube, through a different search tree).
// Each run gets the same fixed node budget, so the whole program is
// deterministic: two executions write the same bytes. No clock, no random
// numbers, no network, nothing read outside /input and this repository.
// A cube that somehow gets no solution from any frame falls back to the
// engine's first solution, so every instance is always answered.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

/** Fixed node budget per frame search. */
const NODES_PER_FRAME = 3000000;
/** Stop early once a solution this short (or shorter) is found. */
const EARLY_EXIT_LEN = 17;

// ---------------------------------------------------------------- rotations
// A facelet's 3D position, x toward R, y toward U, z toward F (Kociemba's
// net: F at the bottom of U's picture, F at the top of D's).
function faceletPos(f, r, c) {
  switch (f) {
    case 0: return [c - 1, 1, r - 1]; // U
    case 1: return [1, 1 - r, 1 - c]; // R
    case 2: return [c - 1, 1 - r, 1]; // F
    case 3: return [c - 1, -1, 1 - r]; // D
    case 4: return [-1, 1 - r, c - 1]; // L
    default: return [1 - c, 1 - r, -1]; // B
  }
}
const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const LOOKUP = new Map();
for (let f = 0; f < 6; f++)
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++)
      LOOKUP.set(faceletPos(f, r, c).join(',') + '|' + NORMALS[f].join(','), f * 9 + r * 3 + c);
const mul = (M, v) => [
  M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
  M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
  M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
];
// Rotation matrix M (new position = M * old position). Returns the facelet
// permutation (old index -> new index) and the face map (old face -> new face).
function rotation(M) {
  const perm = new Array(54);
  const faceMap = new Array(6);
  for (let f = 0; f < 6; f++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const i = f * 9 + r * 3 + c;
        const np = mul(M, faceletPos(f, r, c));
        const nn = mul(M, NORMALS[f]);
        perm[i] = LOOKUP.get(np.join(',') + '|' + nn.join(','));
        if (r === 1 && c === 1)
          faceMap[f] = NORMALS.findIndex((n) => n[0] === nn[0] && n[1] === nn[1] && n[2] === nn[2]);
      }
    }
  }
  return { perm, faceMap };
}
// Rotate a facelet string into a new frame, relabelling colours by the face
// map so the result is a valid cube string in the canonical frame.
function rotateFacelets(facelets, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[rot.perm[i]] = 'URFDLB'[rot.faceMap['URFDLB'.indexOf(facelets[i])]];
  return out.join('');
}
// A move in the rotated frame back to the original frame: the face maps back
// through the inverse face map, the power is unchanged (a rotation preserves
// clockwise-ness).
function unrotateMoves(moves, rot) {
  const inv = new Array(6);
  for (let f = 0; f < 6; f++) inv[rot.faceMap[f]] = f;
  return moves.map((m) => inv[(m / 3) | 0] * 3 + (m % 3));
}
// The three rotations that put each opposite-face pair on U/D.
const ROTATIONS = [
  rotation([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), // identity: U/D
  rotation([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), // +90 deg about x: B/F on U/D
  rotation([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), // +90 deg about z: L/R on U/D
];

// ---------------------------------------------------------------- inverse
// The inverse cube (Kociemba's inverseCubieCube): solving it and inverting
// its moves solves the cube.
function inverseCube(c) {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) {
    inv.cp[c.cp[i]] = i;
    inv.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[c.ep[i]] = i;
    inv.eo[c.ep[i]] = c.eo[i];
  }
  return inv;
}
// Invert a move list: reverse the order, invert each power (quarter <->
// counter-quarter, half stays).
function invertMoves(moves) {
  return moves.map((m) => ((m / 3) | 0) * 3 + (m % 3 === 0 ? 2 : m % 3 === 2 ? 0 : 1)).reverse();
}

// ---------------------------------------------------------------- driver
function solveCube(cube) {
  let best = null;
  for (const rot of ROTATIONS) {
    for (const [cc, isInverse] of [[cube, false], [inverseCube(cube), true]]) {
      const framed = Cube.fromFacelets(rotateFacelets(cc.toFacelets(), rot));
      const { moves } = solve(framed, { maxLength: 22, nodes: NODES_PER_FRAME, first: false });
      if (moves) {
        let back = unrotateMoves(moves, rot);
        if (isInverse) back = invertMoves(back);
        if (!best || back.length < best.length) best = back;
        if (best.length <= EARLY_EXIT_LEN) return best;
      }
    }
  }
  if (!best) {
    // Fallback: the engine's first solution, so the instance is answered.
    const { moves } = solve(cube, { maxLength: 22, nodes: 5000000, first: true });
    best = moves ?? [];
  }
  return best;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
for (const id of readdirSync(I).sort()) {
  const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  const moves = solveCube(cube);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
