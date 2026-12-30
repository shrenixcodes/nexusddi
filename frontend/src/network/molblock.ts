/**
 * Parses RDKit V2000 SDF/MOL blocks into centered 3D atom coordinates and bonds
 * for Three.js ball-and-stick conformer rendering.
 */

export interface MolAtom3D {
  index: number;
  x: number;
  y: number;
  z: number;
  element: string;
}

export interface MolBond3D {
  a: number;
  b: number;
  order: number;
}

export interface ParsedMol3D {
  atoms: MolAtom3D[];
  bonds: MolBond3D[];
  radius: number;
}

export function parseMolBlock(molblock: string | null | undefined): ParsedMol3D | null {
  if (!molblock) return null;
  const lines = molblock.replace(/\r\n?/g, "\n").split("\n");
  if (lines.length < 5) return null;

  // Locate the V2000 counts line (usually line index 3, with `V2000` marker or two ints).
  let countsIdx = lines.findIndex((line, i) => i >= 3 && line.includes("V2000"));
  if (countsIdx === -1) countsIdx = 3;
  const countsLine = lines[countsIdx] ?? "";
  const nAtoms = Number.parseInt(countsLine.slice(0, 3).trim(), 10);
  const nBonds = Number.parseInt(countsLine.slice(3, 6).trim(), 10);
  if (!Number.isFinite(nAtoms) || nAtoms <= 0 || countsIdx + nAtoms >= lines.length) return null;

  const atoms: MolAtom3D[] = [];
  let sumX = 0;
  let sumY = 0;
  let sumZ = 0;

  for (let i = 0; i < nAtoms; i++) {
    const row = lines[countsIdx + 1 + i] ?? "";
    const parts = row.trim().split(/\s+/);
    const x = Number.parseFloat(parts[0] ?? "");
    const y = Number.parseFloat(parts[1] ?? "");
    const z = Number.parseFloat(parts[2] ?? "");
    const element = parts[3] ?? "C";
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
    atoms.push({ index: i, x, y, z, element });
    sumX += x;
    sumY += y;
    sumZ += z;
  }

  const cx = sumX / atoms.length;
  const cy = sumY / atoms.length;
  const cz = sumZ / atoms.length;
  let maxDist = 1;
  for (const atom of atoms) {
    atom.x -= cx;
    atom.y -= cy;
    atom.z -= cz;
    const dist = Math.hypot(atom.x, atom.y, atom.z);
    if (dist > maxDist) maxDist = dist;
  }

  const bonds: MolBond3D[] = [];
  const bondStart = countsIdx + 1 + nAtoms;
  if (Number.isFinite(nBonds) && nBonds > 0) {
    for (let j = 0; j < nBonds; j++) {
      const row = lines[bondStart + j];
      if (!row) break;
      const a = Number.parseInt(row.slice(0, 3).trim(), 10) - 1;
      const b = Number.parseInt(row.slice(3, 6).trim(), 10) - 1;
      const order = Number.parseInt(row.slice(6, 9).trim(), 10) || 1;
      if (a >= 0 && b >= 0 && a < atoms.length && b < atoms.length) {
        bonds.push({ a, b, order });
      }
    }
  }

  return { atoms, bonds, radius: maxDist };
}
