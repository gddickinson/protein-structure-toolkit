// node viewer.test.mjs: the in-browser PDB reader of the 3-D viewer (run by tests/test_web.py).
import assert from 'node:assert/strict';
const { parsePdbCA } = await import('./viewer.js');
const atom = (n, res, ch, num, x, b = 50) =>
  `ATOM  ${String(n).padStart(5)}  CA  ${res} ${ch}${String(num).padStart(4)}    ${x.toFixed(3).padStart(8)}${'0.000'.padStart(8)}${'0.000'.padStart(8)}  1.00${b.toFixed(2).padStart(6)}           C`;
const pdb = [atom(1, 'GLY', 'A', 1, 0), atom(2, 'LYS', 'A', 2, 3.8), atom(3, 'LEU', 'A', 3, 20), atom(4, 'ALA', 'B', 1, 0),
  'ENDMDL', atom(5, 'ALA', 'C', 1, 0)].join('\n');
const ch = parsePdbCA(pdb);
assert.equal(ch.length, 2);
assert.equal(ch[0].segments.length, 2);
assert.equal(ch[0].segments[0].aa, 'GK');
assert.equal(ch[1].segments[0].ca[0][0], 0);
console.log('viewer ok');
