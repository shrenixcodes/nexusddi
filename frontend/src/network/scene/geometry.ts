import { BufferAttribute, BufferGeometry } from "three";

/**
 * A tube with rounded ends, described by where each vertex sits along and
 * around it. The vertex shaders bend it into bonds, rails and rungs.
 */
export function tubeGeometry(rows: number, sides: number, capRows = 4): BufferGeometry {
  const rings: { along: number; round: number; offset: number }[] = [];
  for (let i = 0; i < capRows; i++) {
    const angle = (-Math.PI / 2) * (1 - i / capRows);
    rings.push({ along: 0, round: Math.cos(angle), offset: Math.sin(angle) });
  }
  for (let i = 0; i <= rows; i++) rings.push({ along: i / rows, round: 1, offset: 0 });
  for (let i = 1; i <= capRows; i++) {
    const angle = (Math.PI / 2) * (i / capRows);
    rings.push({ along: 1, round: Math.cos(angle), offset: Math.sin(angle) });
  }

  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  rings.forEach(({ along, round, offset }, ring) => {
    for (let side = 0; side <= sides; side++) {
      positions.push(along, (side / sides) * 2 * Math.PI, 0);
      normals.push(round, offset, 0);
      if (ring === 0 || side === sides) continue;
      const a = (ring - 1) * (sides + 1) + side;
      const b = ring * (sides + 1) + side;
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  });

  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(new Float32Array(positions), 3));
  geometry.setAttribute("normal", new BufferAttribute(new Float32Array(normals), 3));
  geometry.setIndex(indices);
  return geometry;
}

/** A hexagonal ring with rounded corners, one unit from center to corner. */
export function hexagonGeometry(thickness: number): BufferGeometry {
  const CORNER = 0.22;
  const path: [number, number][] = [];
  for (let i = 0; i < 6; i++) {
    const at = (k: number): [number, number] => {
      const angle = (k * Math.PI) / 3 + Math.PI / 6;
      return [Math.cos(angle), Math.sin(angle)];
    };
    const [previous, corner, next] = [at(i - 1), at(i), at(i + 1)];
    for (let s = 0; s <= 8; s++) {
      const t = s / 8;
      const [p, c, n] = [(1 - t) ** 2, 2 * t * (1 - t), t ** 2];
      path.push([0, 1].map((axis) => {
        const from = corner[axis] + (previous[axis] - corner[axis]) * CORNER;
        const to = corner[axis] + (next[axis] - corner[axis]) * CORNER;
        return p * from + c * corner[axis] + n * to;
      }) as [number, number]);
    }
  }

  const SIDES = 12;
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  const count = path.length;
  path.forEach(([x, y], i) => {
    const before = path[(i - 1 + count) % count];
    const after = path[(i + 1) % count];
    const length = Math.hypot(after[0] - before[0], after[1] - before[1]);
    const outX = (after[1] - before[1]) / length;
    const outY = -(after[0] - before[0]) / length;
    for (let side = 0; side < SIDES; side++) {
      const angle = (side / SIDES) * 2 * Math.PI;
      const normal = [outX * Math.cos(angle), outY * Math.cos(angle), Math.sin(angle)];
      normals.push(...normal);
      positions.push(
        x + normal[0] * thickness,
        y + normal[1] * thickness,
        normal[2] * thickness,
      );
      const nextSide = (side + 1) % SIDES;
      const nextRow = ((i + 1) % count) * SIDES;
      const row = i * SIDES;
      indices.push(row + side, nextRow + side, row + nextSide);
      indices.push(row + nextSide, nextRow + side, nextRow + nextSide);
    }
  });

  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(new Float32Array(positions), 3));
  geometry.setAttribute("normal", new BufferAttribute(new Float32Array(normals), 3));
  geometry.setIndex(indices);
  return geometry;
}
