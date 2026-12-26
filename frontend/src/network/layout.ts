/**
 * Decides where every drug sits for each view of the network.
 *
 * Drugs are packed as spheres onto the surface of "lobes", one lobe per group
 * of drugs that belong together in that view. Keeping them on the surface,
 * instead of filling the inside, means every drug can be seen and clicked.
 * Everything here is deterministic, so the network looks the same every time.
 */
import type { Drug, DrugGroup, NetworkModel } from "./model";
import { partnersByGroup, splitPartners } from "./model";

export type Vec3 = [number, number, number];

export interface PairLink {
  a: Drug;
  b: Drug;
  /** Model score from 0 to 1, or null while it is not known yet. */
  score: number | null;
  flagged: boolean;
}

export type Focus =
  | { kind: "all" }
  | { kind: "drug"; drug: Drug }
  | { kind: "pair"; link: PairLink }
  | { kind: "regimen"; drugs: Drug[]; links: PairLink[]; highlight: PairLink | null };

/** A spot for naming one lobe of a view. */
export interface Caption {
  at: Vec3;
  count: number;
  about:
    | { kind: "group"; group: DrugGroup | null }
    | { kind: "only"; drug: Drug }
    | { kind: "shared" };
}

export interface Composition {
  /** x, y, z for every drug. */
  positions: Float32Array;
  radii: Float32Array;
  /** 0 draws a drug as solid clay, 1 as background pixels. */
  recede: Float32Array;
  /** The box and sphere around everything the view is about. */
  center: Vec3;
  half: Vec3;
  radius: number;
  captions: Caption[];
}

interface Lobe {
  x: number;
  y: number;
  z: number;
  shell: number;
}

interface Body {
  drug: Drug;
  x: number;
  y: number;
  z: number;
  r: number;
  /** Null for bodies that stay where they were placed. */
  lobe: Lobe | null;
}

interface Pull {
  a: Body;
  b: Body;
  strength: number;
}

interface Capsule {
  from: Vec3;
  to: Vec3;
  r: number;
}

/** Neighbours sink into each other slightly, so a lobe reads as one soft body. */
const CONTACT = 0.88;
const PICKED_RADIUS = 5.4;
/** Room for the ring drawn around a picked drug. */
const RING_ROOM = 1.42;
const STRAND_LENGTH = 25;
const RESTING_SEED = 7;
const RESTING_STEPS = 180;
const FOCUS_STEPS = 110;

export function drugRadius(degree: number, maxDegree: number): number {
  return 0.9 + 2.9 * Math.sqrt(degree / Math.max(maxDegree, 1));
}

function seededRandom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function halton(index: number, base: number): number {
  let result = 0;
  let fraction = 1 / base;
  for (let i = index; i > 0; i = Math.floor(i / base)) {
    result += (i % base) * fraction;
    fraction /= base;
  }
  return result;
}

/** Evenly spread directions where the first few are already far apart. */
function direction(index: number): Vec3 {
  const y = 1 - 2 * halton(index + 1, 2);
  const angle = 2 * Math.PI * halton(index + 1, 3);
  const ring = Math.sqrt(1 - y * y);
  return [ring * Math.cos(angle), y, ring * Math.sin(angle)];
}

/** Sphere just big enough for these drugs to sit side by side on its surface. */
function shellRadius(radii: number[]): number {
  if (radii.length < 2) return 0;
  const area = radii.reduce((sum, r) => sum + r * r, 0);
  return Math.max(Math.sqrt(0.185 * area), radii[0] * 0.8);
}

function placeOnLobe(drugs: Drug[], lobe: Lobe, radius: (drug: Drug) => number): Body[] {
  return drugs.map((drug, i) => {
    const [dx, dy, dz] = direction(i);
    return {
      drug,
      x: lobe.x + dx * lobe.shell,
      y: lobe.y + dy * lobe.shell,
      z: lobe.z + dz * lobe.shell,
      r: radius(drug),
      lobe,
    };
  });
}

function pushOutOf(body: Body, x: number, y: number, z: number, distance: number) {
  const dx = body.x - x;
  const dy = body.y - y;
  const dz = body.z - z;
  const d = Math.hypot(dx, dy, dz);
  if (d >= distance || d === 0) return;
  const k = distance / d;
  body.x = x + dx * k;
  body.y = y + dy * k;
  body.z = z + dz * k;
}

function pushOutOfCapsule(body: Body, { from, to, r }: Capsule) {
  const ax = to[0] - from[0];
  const ay = to[1] - from[1];
  const az = to[2] - from[2];
  const along =
    ((body.x - from[0]) * ax + (body.y - from[1]) * ay + (body.z - from[2]) * az) /
    (ax * ax + ay * ay + az * az);
  const t = Math.min(Math.max(along, 0), 1);
  pushOutOf(body, from[0] + ax * t, from[1] + ay * t, from[2] + az * t, r + body.r);
}

/** Nudges bodies until they rest on their own lobe, touching but not buried. */
function settle(bodies: Body[], lobes: Lobe[], steps: number, pulls: Pull[], clear: Capsule[]) {
  for (let step = 0; step < steps; step++) {
    const warmth = 1 - step / steps;

    for (const { a, b, strength } of pulls) {
      const k = strength * warmth;
      const dx = (b.x - a.x) * k;
      const dy = (b.y - a.y) * k;
      const dz = (b.z - a.z) * k;
      a.x += dx;
      a.y += dy;
      a.z += dz;
      b.x -= dx;
      b.y -= dy;
      b.z -= dz;
    }

    for (const body of bodies) {
      if (!body.lobe) continue;
      const { x, y, z, shell } = body.lobe;
      const dx = body.x - x;
      const dy = body.y - y;
      const dz = body.z - z;
      const d = Math.hypot(dx, dy, dz) || 1;
      const k = 1 + (0.35 * (shell - d)) / d;
      body.x = x + dx * k;
      body.y = y + dy * k;
      body.z = z + dz * k;
      for (const other of lobes) {
        if (other !== body.lobe) pushOutOf(body, other.x, other.y, other.z, other.shell);
      }
      for (const capsule of clear) pushOutOfCapsule(body, capsule);
    }

    for (let i = 0; i < bodies.length; i++) {
      const a = bodies[i];
      for (let j = i + 1; j < bodies.length; j++) {
        const b = bodies[j];
        const reach = (a.r + b.r) * CONTACT;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const squared = dx * dx + dy * dy + dz * dz;
        if (squared >= reach * reach || squared === 0) continue;
        if (!a.lobe && !b.lobe) continue;
        const d = Math.sqrt(squared);
        const share = a.lobe && b.lobe ? 0.5 : 1;
        const k = ((reach - d) / d) * share;
        if (a.lobe) {
          a.x -= dx * k;
          a.y -= dy * k;
          a.z -= dz * k;
        }
        if (b.lobe) {
          b.x += dx * k;
          b.y += dy * k;
          b.z += dz * k;
        }
      }
    }
  }
}

/** Pulls whole lobes together until they lean on each other, a little wider than tall. */
function gatherLobes(lobes: Lobe[], sizes: number[]) {
  lobes.forEach((lobe, i) => {
    const [dx, dy, dz] = direction(i + 1);
    lobe.x = dx * 40;
    lobe.y = dy * 30;
    lobe.z = dz * 34;
  });
  for (let step = 0; step < 400; step++) {
    for (const lobe of lobes) {
      lobe.x *= 0.985;
      lobe.y *= 0.972;
      lobe.z *= 0.978;
    }
    for (let i = 0; i < lobes.length; i++) {
      for (let j = i + 1; j < lobes.length; j++) {
        const a = lobes[i];
        const b = lobes[j];
        const reach = (sizes[i] + sizes[j]) * 0.9;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const d = Math.hypot(dx, dy, dz) || 1;
        if (d >= reach) continue;
        const k = ((reach - d) / d) * 0.5;
        a.x -= dx * k;
        a.y -= dy * k;
        a.z -= dz * k;
        b.x += dx * k;
        b.y += dy * k;
        b.z += dz * k;
      }
    }
  }
}

function boundsOf(bodies: Body[]): Pick<Composition, "center" | "half" | "radius"> {
  if (bodies.length === 0) return { center: [0, 0, 0], half: [10, 10, 10], radius: 10 };
  const low: Vec3 = [Infinity, Infinity, Infinity];
  const high: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (const { x, y, z, r, lobe } of bodies) {
    const reach = lobe ? r : r * RING_ROOM;
    [x, y, z].forEach((value, axis) => {
      low[axis] = Math.min(low[axis], value - reach);
      high[axis] = Math.max(high[axis], value + reach);
    });
  }
  const center: Vec3 = [
    (low[0] + high[0]) / 2,
    (low[1] + high[1]) / 2,
    (low[2] + high[2]) / 2,
  ];
  const half: Vec3 = [high[0] - center[0], high[1] - center[1], high[2] - center[2]];
  const radius = Math.max(
    ...bodies.map((b) => Math.hypot(b.x - center[0], b.y - center[1], b.z - center[2]) + b.r),
  );
  return { center, half, radius };
}

function emptyComposition(size: number): Composition {
  return {
    positions: new Float32Array(size * 3),
    radii: new Float32Array(size),
    recede: new Float32Array(size),
    center: [0, 0, 0],
    half: [10, 10, 10],
    radius: 10,
    captions: [],
  };
}

/** Names a lobe just past its edge, on whichever side faces away from the middle. */
function caption(bodies: Body[], about: Caption["about"], middleY: number): Caption {
  const x = bodies.reduce((sum, body) => sum + body.x, 0) / bodies.length;
  const z = bodies.reduce((sum, body) => sum + body.z, 0) / bodies.length;
  const top = Math.max(...bodies.map((body) => body.y + body.r));
  const bottom = Math.min(...bodies.map((body) => body.y - body.r));
  const y = (top + bottom) / 2 > middleY ? top + 1.6 : bottom - 1.6;
  return { at: [x, y, z], count: bodies.length, about };
}

function write(composition: Composition, body: Body) {
  composition.positions.set([body.x, body.y, body.z], body.drug.index * 3);
  composition.radii[body.drug.index] = body.r;
}

/** The whole network at rest: one lobe per group, loose drugs drifting outside. */
export function restingComposition(model: NetworkModel): Composition {
  const radius = (drug: Drug) => drugRadius(drug.degree, model.maxDegree);

  const members: Drug[][] = model.groups.map(() => []);
  const loose: Drug[] = [];
  for (const drug of model.drugs) (drug.group === null ? loose : members[drug.group]).push(drug);
  for (const list of members) list.sort((a, b) => b.degree - a.degree || a.index - b.index);

  const lobes = members.map<Lobe>((list) => ({
    x: 0,
    y: 0,
    z: 0,
    shell: shellRadius(list.map(radius)),
  }));
  gatherLobes(
    lobes,
    lobes.map((lobe, i) => lobe.shell + radius(members[i][0]) * 0.5),
  );

  const bodies = members.flatMap((list, i) => placeOnLobe(list, lobes[i], radius));
  const bodyOf = new Map(bodies.map((body) => [body.drug, body]));
  const pulls: Pull[] = [];
  for (const a of bodies) {
    for (const partner of model.partners[a.drug.index]) {
      const b = bodyOf.get(partner);
      if (!b || partner.index < a.drug.index) continue;
      pulls.push({ a, b, strength: 0.02 / Math.max(a.drug.degree, partner.degree) });
    }
  }
  settle(bodies, lobes, RESTING_STEPS, pulls, []);

  const composition = { ...emptyComposition(model.drugs.length), ...boundsOf(bodies) };
  for (const body of bodies) write(composition, body);
  scatterDust(composition, bodies, loose, false, (drug) => direction(loose.indexOf(drug) + 3));
  return composition;
}

/**
 * Settles the drugs a view is not about around the edges of the ones it is
 * about, dense close by and thinning out further away. Flat dust stays behind
 * the view; otherwise it surrounds it, for a view that can be seen from all sides.
 */
function scatterDust(
  composition: Composition,
  bodies: Body[],
  drugs: Drug[],
  flat: boolean,
  heading: (drug: Drug) => Vec3,
) {
  const { center, half, radius } = composition;
  const random = seededRandom(RESTING_SEED);
  const back = flat ? center[2] - half[2] * 0.4 : 0;
  for (const drug of drugs) {
    const [dx, dy, dz] = heading(drug);
    const length = Math.hypot(dx, dy, flat ? 0 : dz) || 1;
    const at: Vec3 = [
      center[0] + (dx / length) * (half[0] + radius),
      center[1] + (dy / length) * (half[1] + radius),
      flat ? 0 : center[2] + (dz / length) * (half[2] + radius),
    ];
    const spread = random() ** 1.7;
    const clearance = -1.5 + spread * Math.min(radius * 0.4, 14);

    let nearest = bodies[0];
    let away = Infinity;
    for (const body of bodies) {
      const distance = Math.hypot(body.x - at[0], body.y - at[1], flat ? 0 : body.z - at[2]);
      if (distance - body.r < away - nearest.r) {
        away = distance;
        nearest = body;
      }
    }
    const keep = (nearest.r + clearance) / away;
    const r = 4.2 - spread * 2.4;
    write(composition, {
      drug,
      x: nearest.x + (at[0] - nearest.x) * keep,
      y: nearest.y + (at[1] - nearest.y) * keep,
      z: flat ? back - r - random() * 3 : nearest.z + (at[2] - nearest.z) * keep,
      r,
      lobe: null,
    });
    composition.recede[drug.index] = 1;
  }
}

/** Puts the chosen bodies in front and turns every other drug into dust around them. */
function compose(
  model: NetworkModel,
  bodies: Body[],
  resting: Composition,
  captions: Caption[] = [],
): Composition {
  const composition = { ...emptyComposition(model.drugs.length), ...boundsOf(bodies), captions };
  const chosen = new Set(bodies.map((body) => body.drug));
  const others = model.drugs.filter((drug) => !chosen.has(drug));
  scatterDust(composition, bodies, others, true, ({ index }) => [
    resting.positions[index * 3] - resting.center[0],
    resting.positions[index * 3 + 1] - resting.center[1],
    0,
  ]);
  for (const body of bodies) write(composition, body);
  return composition;
}

/** One drug in the middle, its recorded partners around it in a lobe per group. */
function drugComposition(model: NetworkModel, drug: Drug, resting: Composition): Composition {
  const radius = (partner: Drug) => drugRadius(partner.degree, model.maxDegree);
  const partnerGroups = partnersByGroup(model, drug);
  const groups = partnerGroups.map(({ members }) => members);
  const shells = groups.map((members) => shellRadius(members.map(radius)));
  const sizes = shells.map((shell, i) => shell + radius(groups[i][0]));

  // Lobes sit around the drug like petals, moved outward until they all fit.
  let distance = PICKED_RADIUS + 5 + Math.max(0, ...sizes);
  const widths = () => sizes.map((size) => 2 * Math.asin(Math.min(size / distance, 1)));
  while (widths().reduce((sum, width) => sum + width, 0) > 2 * Math.PI * 1.02) distance *= 1.04;
  const slack = (2 * Math.PI - widths().reduce((sum, width) => sum + width, 0)) / groups.length;

  let angle = Math.PI * 0.85;
  const lobes = groups.map<Lobe>((_, i) => {
    const width = widths()[i] + slack;
    const middle = angle - width / 2;
    angle -= width;
    const reach = Math.min(distance, PICKED_RADIUS + 6 + sizes[i] * 1.15);
    return {
      x: Math.cos(middle) * reach,
      y: Math.sin(middle) * reach * 0.94,
      z: (i % 2 === 0 ? -1 : 1) * Math.min(sizes[i] * 0.35, 5),
      shell: shells[i],
    };
  });

  const picked: Body = { drug, x: 0, y: 0, z: 4, r: PICKED_RADIUS, lobe: null };
  const petals = groups.map((list, i) => placeOnLobe(list, lobes[i], radius));
  const bodies = [picked, ...petals.flat()];
  const halo: Capsule = { from: [0, 0, 4], to: [0, 0, 40], r: PICKED_RADIUS + 2.5 };
  settle(bodies, lobes, FOCUS_STEPS, [], [halo]);
  const captions = petals.map((petal, i) =>
    caption(petal, { kind: "group", group: partnerGroups[i].group }, 0),
  );
  return compose(model, bodies, resting, captions);
}

/**
 * A Venn diagram in three dimensions: partners of only A on the left, partners
 * of only B on the right, shared partners between and below, leaving the space
 * between the two drugs open for the strand that carries the score.
 */
function pairComposition(model: NetworkModel, a: Drug, b: Drug, resting: Composition): Composition {
  const radius = (partner: Drug) => drugRadius(partner.degree, model.maxDegree);
  const { onlyA, shared, onlyB } = splitPartners(model, a, b);
  const shellA = shellRadius(onlyA.map(radius));
  const shellB = shellRadius(onlyB.map(radius));
  const shellShared = shellRadius(shared.map(radius));

  const reach = STRAND_LENGTH / 2 + PICKED_RADIUS;
  const lobeA: Lobe = {
    x: -reach - shellA * 0.78,
    y: -shellA * 0.42 - 2,
    z: -shellA * 0.5,
    shell: shellA,
  };
  const lobeB: Lobe = {
    x: reach + shellB * 0.78,
    y: -shellB * 0.42 - 2,
    z: -shellB * 0.5,
    shell: shellB,
  };
  const lobeShared: Lobe = {
    x: 0,
    y: -shellShared - 8.5,
    z: -shellShared * 0.3,
    shell: shellShared,
  };

  const bodyA: Body = { drug: a, x: -reach, y: 0, z: 0, r: PICKED_RADIUS, lobe: null };
  const bodyB: Body = { drug: b, x: reach, y: 0, z: 0, r: PICKED_RADIUS, lobe: null };
  const regions = [
    { about: { kind: "only", drug: a } as const, bodies: placeOnLobe(onlyA, lobeA, radius) },
    { about: { kind: "shared" } as const, bodies: placeOnLobe(shared, lobeShared, radius) },
    { about: { kind: "only", drug: b } as const, bodies: placeOnLobe(onlyB, lobeB, radius) },
  ].filter((region) => region.bodies.length > 0);
  const bodies = [bodyA, bodyB, ...regions.flatMap((region) => region.bodies)];
  const inFront = (x: number): Capsule => ({
    from: [x, 0, 0],
    to: [x, 0, 30],
    r: PICKED_RADIUS + 1.5,
  });
  settle(bodies, [lobeA, lobeB, lobeShared], FOCUS_STEPS, [], [inFront(-reach), inFront(reach)]);
  const captions = regions.map((region) => caption(region.bodies, region.about, Infinity));
  return compose(model, bodies, resting, captions);
}

/** Every drug in a regimen on one ring, so any two can be joined by a strand. */
function regimenComposition(model: NetworkModel, drugs: Drug[], resting: Composition): Composition {
  const r = drugs.length > 9 ? 2.8 : 3.6;
  const neighbourGap = 2 * r + 10.5;
  const ring = Math.max(12.5, neighbourGap / (2 * Math.sin(Math.PI / Math.max(drugs.length, 2))));
  const start = drugs.length === 2 ? Math.PI : Math.PI / 2;
  const bodies = drugs.map<Body>((drug, i) => {
    const angle = start - (2 * Math.PI * i) / drugs.length;
    return {
      drug,
      x: Math.cos(angle) * ring * 1.06,
      y: Math.sin(angle) * ring,
      z: (i % 2 === 0 ? 1 : -1) * 1.6,
      r,
      lobe: null,
    };
  });
  return compose(model, bodies, resting);
}

export function composeFocus(model: NetworkModel, focus: Focus, resting: Composition): Composition {
  switch (focus.kind) {
    case "all":
      return resting;
    case "drug":
      return drugComposition(model, focus.drug, resting);
    case "pair":
      return pairComposition(model, focus.link.a, focus.link.b, resting);
    case "regimen":
      return regimenComposition(model, focus.drugs, resting);
  }
}
