import type { Composition, Focus } from "../layout";
import type { Drug, NetworkModel } from "../model";
import { splitPartners } from "../model";

type Tint = readonly [number, number, number];

const CLAY: Tint = [0.865, 0.88, 0.88];
const TURQUOISE: Tint = [0.0, 0.77, 0.71];
const JADE: Tint = [0.1, 0.79, 0.61];
const SEAFOAM: Tint = [0.52, 0.86, 0.79];
const SKY: Tint = [0.36, 0.83, 0.92];
const MIST: Tint = [0.64, 0.82, 0.86];

/** One per group, largest group first. Pink, coral and lime are left for strands and rings. */
const GROUP_TINTS: readonly Tint[] = [CLAY, TURQUOISE, SEAFOAM, JADE, SKY, MIST];

const tintOf = ({ group }: Drug) =>
  group === null ? MIST : GROUP_TINTS[group % GROUP_TINTS.length];

/** The same tint as a CSS color, so lists can show the drug as it looks in the network. */
export function cssTint(drug: Drug): string {
  return `rgb(${tintOf(drug).map((channel) => Math.round(channel * 255)).join(" ")})`;
}

const mix = (from: Tint, to: Tint, amount: number) =>
  [0, 1, 2].map((c) => from[c] + (to[c] - from[c]) * amount) as unknown as Tint;

const smoothstep = (low: number, high: number, value: number) => {
  const t = Math.min(Math.max((value - low) / (high - low), 0), 1);
  return t * t * (3 - 2 * t);
};

/**
 * Lets a lobe drift from its own tint toward bare clay or jade in broad patches.
 * Neighbouring drugs get similar amounts, so the change looks sprayed on.
 */
function airbrush(tint: Tint, x: number, y: number, z: number): Tint {
  const broad = Math.sin(x * 0.13 + 1.1) + Math.sin(y * 0.16 - 0.4) + Math.sin(z * 0.14 + x * 0.05);
  const fine = Math.sin(x * 0.31 - y * 0.27 + 2.0) * Math.sin(z * 0.29 + y * 0.12);
  const bare = smoothstep(0.1, 1.9, broad + fine * 0.7);
  const green = smoothstep(0.4, 1.7, -broad + fine * 0.9);
  if (tint === CLAY) return mix(tint, SEAFOAM, green * 0.55);
  if (tint === TURQUOISE) return mix(mix(tint, JADE, green * 0.7), CLAY, bare * 0.85);
  return mix(tint, CLAY, bare * 0.5);
}

/** r, g, b for every drug in this view. */
export function tintsFor(model: NetworkModel, focus: Focus, composition: Composition): Float32Array {
  const tints = new Float32Array(model.drugs.length * 3);
  const paint = (drug: Drug, tint: Tint) => tints.set(tint, drug.index * 3);
  const spray = (drug: Drug, tint: Tint) => {
    const [x, y, z] = composition.positions.subarray(drug.index * 3, drug.index * 3 + 3);
    paint(drug, airbrush(tint, x, y, z));
  };
  for (const drug of model.drugs) spray(drug, tintOf(drug));

  if (focus.kind === "drug") {
    paint(focus.drug, CLAY);
  } else if (focus.kind === "pair") {
    const { a, b } = focus.link;
    const { onlyA, shared, onlyB } = splitPartners(model, a, b);
    for (const drug of onlyA) paint(drug, CLAY);
    for (const drug of shared) spray(drug, SEAFOAM);
    for (const drug of onlyB) spray(drug, TURQUOISE);
    paint(a, CLAY);
    paint(b, TURQUOISE);
  } else if (focus.kind === "regimen") {
    for (const drug of focus.drugs) paint(drug, CLAY);
  }
  return tints;
}
