import { describe, expect, it } from "vitest";
import type { NetworkResponse } from "../types/api";
import type { Composition, Focus, PairLink } from "./layout";
import { composeFocus, restingComposition } from "./layout";
import type { Drug } from "./model";
import { buildNetworkModel, splitPartners } from "./model";

const SIZE = 123;

/**
 * Two hubs with 90 partners each, plus one drug with none. The 60 shared
 * partners also interact with each other, which makes them large.
 */
function twoHubs(): NetworkResponse {
  const interactions: [number, number][] = [[0, 1]];
  for (let i = 2; i < 92; i++) interactions.push([0, i]);
  for (let i = 32; i < SIZE - 1; i++) interactions.push([1, i]);
  for (let i = 0; i < 60; i++) {
    for (let step = 1; step <= 20; step++) interactions.push([32 + i, 32 + ((i + step) % 60)]);
  }
  const degree = (index: number) => interactions.filter((pair) => pair.includes(index)).length;
  return {
    drugs: Array.from({ length: SIZE }, (_, i) => ({
      drug_id: `DB${String(i).padStart(5, "0")}`,
      name: `Drug ${i}`,
      formula: null,
      known_interaction_count: degree(i),
      group: i === SIZE - 1 ? null : i === 0 || (i >= 2 && i < 62) ? 0 : 1,
    })),
    interactions,
    groups: [
      { hub_drug_id: "DB00000", size: 61 },
      { hub_drug_id: "DB00001", size: 61 },
    ],
  };
}

const model = buildNetworkModel(twoHubs());
const [hubA, hubB] = model.drugs;
const loner = model.drugs[SIZE - 1];
const resting = restingComposition(model);
const link: PairLink = { a: hubA, b: hubB, score: 0.8, flagged: true };

const views: [string, Focus][] = [
  ["resting", { kind: "all" }],
  ["drug", { kind: "drug", drug: hubA }],
  ["drug without partners", { kind: "drug", drug: loner }],
  ["pair", { kind: "pair", link }],
  ["pair without partners", { kind: "pair", link: { ...link, b: loner } }],
  ["regimen", { kind: "regimen", drugs: model.drugs.slice(0, 15), links: [], highlight: null }],
];

const place = ({ positions }: Composition, drug: Drug) =>
  [0, 1, 2].map((axis) => positions[drug.index * 3 + axis]);
const mean = (composition: Composition, drugs: Drug[], axis: number) =>
  drugs.reduce((sum, drug) => sum + place(composition, drug)[axis], 0) / drugs.length;
const distance = (composition: Composition, a: Drug, b: Drug) => {
  const from = place(composition, a);
  const to = place(composition, b);
  return Math.hypot(from[0] - to[0], from[1] - to[1], from[2] - to[2]);
};
const solids = ({ recede }: Composition) => model.drugs.filter((drug) => recede[drug.index] === 0);

describe.each(views)("%s view", (_, focus) => {
  const composition = composeFocus(model, focus, resting);

  it("gives every drug a real place and size", () => {
    expect(composition.positions.every(Number.isFinite)).toBe(true);
    expect(composition.radii.every((radius) => radius > 0)).toBe(true);
    expect([composition.radius, ...composition.half].every((size) => size > 0)).toBe(true);
  });

  it("leaves part of every drug sticking out of every other", () => {
    const shown = solids(composition);
    for (const small of shown) {
      for (const large of shown) {
        const [r, largeR] = [composition.radii[small.index], composition.radii[large.index]];
        if (small === large || r > largeR) continue;
        const sticksOut = distance(composition, small, large) + r - largeR;
        expect(sticksOut).toBeGreaterThan(r * 0.5);
      }
    }
  });

  it("comes out the same every time", () => {
    const again = composeFocus(model, focus, restingComposition(model));
    expect(again.positions).toEqual(composition.positions);
  });
});

describe("what each view brings forward", () => {
  it("shows a drug with exactly its recorded partners", () => {
    const composition = composeFocus(model, { kind: "drug", drug: hubA }, resting);
    expect(new Set(solids(composition))).toEqual(new Set([hubA, ...model.partners[0]]));
  });

  it("turns drugs without recorded interactions to dust at rest", () => {
    expect(solids(resting)).toHaveLength(SIZE - 1);
    expect(resting.recede[loner.index]).toBe(1);
  });

  it("lays a pair out as only A, shared below, only B", () => {
    const composition = composeFocus(model, { kind: "pair", link }, resting);
    const { onlyA, shared, onlyB } = splitPartners(model, hubA, hubB);
    expect(mean(composition, onlyA, 0)).toBeLessThan(place(composition, hubA)[0]);
    expect(mean(composition, onlyB, 0)).toBeGreaterThan(place(composition, hubB)[0]);
    expect(Math.abs(mean(composition, shared, 0))).toBeLessThan(3);
    expect(mean(composition, shared, 1)).toBeLessThan(place(composition, hubA)[1]);
    expect(composition.captions.map(({ about, count }) => [about.kind, count])).toEqual([
      ["only", onlyA.length],
      ["shared", shared.length],
      ["only", onlyB.length],
    ]);
  });

  it("keeps the space between a pair open for the ladder", () => {
    const composition = composeFocus(model, { kind: "pair", link }, resting);
    const [ax] = place(composition, hubA);
    const [bx] = place(composition, hubB);
    for (const drug of solids(composition)) {
      if (drug === hubA || drug === hubB) continue;
      const [x, y, z] = place(composition, drug);
      if (x < ax || x > bx) continue;
      expect(Math.hypot(y, z) - composition.radii[drug.index]).toBeGreaterThan(3.5);
    }
  });

  it("leaves room for a ladder between neighbours in a regimen", () => {
    for (const count of [2, 3, 8, 15]) {
      const drugs = model.drugs.slice(0, count);
      const focus: Focus = { kind: "regimen", drugs, links: [], highlight: null };
      const composition = composeFocus(model, focus, resting);
      drugs.forEach((drug, i) => {
        const next = drugs[(i + 1) % count];
        const radii = composition.radii[drug.index] + composition.radii[next.index];
        expect(distance(composition, drug, next) - radii).toBeGreaterThan(9);
      });
    }
  });
});
