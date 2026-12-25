import { describe, expect, it } from "vitest";
import {
  buildNetworkModel,
  busierThan,
  findDrugs,
  isRecorded,
  pairsOf,
  partnersByGroup,
  similarDrugs,
  splitPartners,
  suggestChecks,
} from "./model";

const NAMES = ["Warfarin", "Phenytoin", "Aspirin", "Ibuprofen", null, "Sodium warfarin"];
const GROUPS = [0, 1, 0, 0, null, 1];

function makeModel(interactions: [number, number][]) {
  return buildNetworkModel({
    drugs: NAMES.map((name, i) => ({
      drug_id: `DB0000${i}`,
      name,
      formula: null,
      known_interaction_count: interactions.filter((pair) => pair.includes(i)).length,
      group: GROUPS[i],
    })),
    interactions,
    groups: [
      { hub_drug_id: "DB00000", size: 3 },
      { hub_drug_id: "DB00001", size: 2 },
    ],
  });
}

const model = makeModel([
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 5],
]);
const [warfarin, phenytoin, aspirin, ibuprofen, unnamed, sodiumWarfarin] = model.drugs;

describe("network model", () => {
  it("falls back to the DrugBank id when a drug has no name", () => {
    expect(unnamed.name).toBe("DB00004");
  });

  it("knows a recorded pair in either order", () => {
    expect(isRecorded(model, warfarin, phenytoin)).toBe(true);
    expect(isRecorded(model, phenytoin, warfarin)).toBe(true);
    expect(isRecorded(model, aspirin, ibuprofen)).toBe(false);
  });

  it("splits partners without counting the pair itself", () => {
    expect(splitPartners(model, warfarin, phenytoin)).toEqual({
      onlyA: [ibuprofen],
      shared: [aspirin],
      onlyB: [sodiumWarfarin],
    });
  });

  it("ranks how busy a drug is among all others", () => {
    expect(busierThan(model, unnamed)).toBe(0);
    expect(busierThan(model, warfarin)).toBeCloseTo(4 / 5);
  });

  it("collects partners by group, largest first", () => {
    const groups = partnersByGroup(model, warfarin);
    expect(groups.map((g) => [g.group?.hub.name, g.members.length])).toEqual([
      ["Warfarin", 2],
      ["Phenytoin", 1],
    ]);
  });

  it("finds drugs with overlapping partners and skips unrelated ones", () => {
    const similar = similarDrugs(model, aspirin, 5);
    expect(similar.map((s) => s.drug)).not.toContain(unnamed);
    expect(similar.map((s) => s.drug)).not.toContain(aspirin);
    expect(similar[0]).toEqual({ drug: ibuprofen, shared: 1 });
  });
});

describe("drug search", () => {
  it("puts names that start with the query ahead of later words", () => {
    expect(findDrugs(model, "warf", 10)).toEqual([warfarin, sodiumWarfarin]);
  });

  it("matches DrugBank ids and ignores case and padding", () => {
    expect(findDrugs(model, "  db00002 ", 10)).toEqual([aspirin]);
  });

  it("offers the best-connected drugs before anything is typed", () => {
    expect(findDrugs(model, "", 2)).toEqual([warfarin, phenytoin]);
  });

  it("returns nothing for an unknown drug", () => {
    expect(findDrugs(model, "zzz", 10)).toEqual([]);
  });

  it("pairs every drug with every other one once", () => {
    expect(pairsOf([warfarin, phenytoin, aspirin])).toEqual([
      [warfarin, phenytoin],
      [warfarin, aspirin],
      [phenytoin, aspirin],
    ]);
    expect(pairsOf([warfarin])).toEqual([]);
  });

  it("suggests a recorded pair, an unrecorded one with shared partners, and the hubs", () => {
    const { recorded, unrecorded, hubs } = suggestChecks(model);
    expect(recorded).toEqual([warfarin, phenytoin]);
    expect(unrecorded?.shared).toBe(1);
    expect(isRecorded(model, ...unrecorded!.pair)).toBe(false);
    expect(hubs).toEqual([warfarin, phenytoin]);
  });

  it("suggests nothing it cannot find in the data", () => {
    const { recorded, unrecorded } = suggestChecks(makeModel([]));
    expect(recorded).toBeNull();
    expect(unrecorded).toBeNull();
  });
});
