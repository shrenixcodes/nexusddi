import type { NetworkResponse } from "../types/api";

export interface Drug {
  index: number;
  id: string;
  name: string;
  formula: string | null;
  group: number | null;
  /** Recorded interactions, not model predictions. */
  degree: number;
}

export interface DrugGroup {
  hub: Drug;
  size: number;
}

export interface NetworkModel {
  drugs: Drug[];
  groups: DrugGroup[];
  /** Recorded partners of each drug, best-connected first. */
  partners: Drug[][];
  interactionCount: number;
  medianDegree: number;
  maxDegree: number;
  byId: Map<string, Drug>;
}

const byDegree = (a: Drug, b: Drug) => b.degree - a.degree || a.index - b.index;

export function buildNetworkModel(response: NetworkResponse): NetworkModel {
  const drugs = response.drugs.map<Drug>((drug, index) => ({
    index,
    id: drug.drug_id,
    name: drug.name ?? drug.drug_id,
    formula: drug.formula,
    group: drug.group,
    degree: drug.known_interaction_count,
  }));
  const byId = new Map(drugs.map((drug) => [drug.id, drug]));

  const partners: Drug[][] = drugs.map(() => []);
  for (const [a, b] of response.interactions) {
    partners[a].push(drugs[b]);
    partners[b].push(drugs[a]);
  }
  for (const list of partners) list.sort(byDegree);

  const degrees = drugs.map((drug) => drug.degree).sort((a, b) => a - b);
  return {
    drugs,
    groups: response.groups.map((group) => ({
      hub: byId.get(group.hub_drug_id)!,
      size: group.size,
    })),
    partners,
    interactionCount: response.interactions.length,
    medianDegree: degrees[Math.floor(degrees.length / 2)] ?? 0,
    maxDegree: degrees[degrees.length - 1] ?? 0,
    byId,
  };
}

export function isRecorded(model: NetworkModel, a: Drug, b: Drug): boolean {
  return model.partners[a.index].includes(b);
}

export interface PartnerSplit {
  onlyA: Drug[];
  shared: Drug[];
  onlyB: Drug[];
}

/** Sorts two drugs' partners into "only A", "both" and "only B", leaving out the pair itself. */
export function splitPartners(model: NetworkModel, a: Drug, b: Drug): PartnerSplit {
  const ofA = new Set(model.partners[a.index]);
  const ofB = new Set(model.partners[b.index]);
  return {
    onlyA: model.partners[a.index].filter((drug) => drug !== b && !ofB.has(drug)),
    shared: model.partners[a.index].filter((drug) => ofB.has(drug)),
    onlyB: model.partners[b.index].filter((drug) => drug !== a && !ofA.has(drug)),
  };
}

/** Share of drugs, from 0 to 1, that have fewer recorded interactions than this one. */
export function busierThan(model: NetworkModel, drug: Drug): number {
  const fewer = model.drugs.filter((other) => other.degree < drug.degree).length;
  return fewer / Math.max(model.drugs.length - 1, 1);
}

export interface PartnerGroup {
  group: DrugGroup | null;
  members: Drug[];
}

/** A drug's partners collected by network group, largest first, ungrouped last. */
export function partnersByGroup(model: NetworkModel, drug: Drug): PartnerGroup[] {
  const members = new Map<number | null, Drug[]>();
  for (const partner of model.partners[drug.index]) {
    const list = members.get(partner.group);
    if (list) list.push(partner);
    else members.set(partner.group, [partner]);
  }
  return [...members]
    .map(([group, list]) => ({ group: group === null ? null : model.groups[group], members: list }))
    .sort(
      (a, b) =>
        Number(a.group === null) - Number(b.group === null) || b.members.length - a.members.length,
    );
}

export interface SimilarDrug {
  drug: Drug;
  shared: number;
}

/** Drugs whose recorded partners overlap most with this one, by Jaccard similarity. */
export function similarDrugs(model: NetworkModel, drug: Drug, limit: number): SimilarDrug[] {
  const own = new Set(model.partners[drug.index]);
  return model.drugs
    .filter((other) => other !== drug && other.degree > 0)
    .map((other) => {
      const shared = model.partners[other.index].filter((partner) => own.has(partner)).length;
      return { drug: other, shared, overlap: shared / (own.size + other.degree - shared) };
    })
    .filter((candidate) => candidate.shared > 0)
    .sort((a, b) => b.overlap - a.overlap || byDegree(a.drug, b.drug))
    .slice(0, limit)
    .map(({ drug: other, shared }) => ({ drug: other, shared }));
}

function matchRank(drug: Drug, query: string): number {
  const name = drug.name.toLowerCase();
  const id = drug.id.toLowerCase();
  if (name === query || id === query) return 0;
  if (name.startsWith(query)) return 1;
  if (name.split(/[^a-z0-9]+/).some((word) => word.startsWith(query))) return 2;
  if (name.includes(query)) return 3;
  if (id.includes(query)) return 4;
  return Infinity;
}

/** Best name matches first; with no query, the best-connected drugs. */
export function findDrugs(model: NetworkModel, query: string, limit: number): Drug[] {
  const wanted = query.trim().toLowerCase();
  if (!wanted) return [...model.drugs].sort(byDegree).slice(0, limit);
  return model.drugs
    .map((drug) => ({ drug, rank: matchRank(drug, wanted) }))
    .filter((match) => match.rank < Infinity)
    .sort((a, b) => a.rank - b.rank || byDegree(a.drug, b.drug))
    .slice(0, limit)
    .map((match) => match.drug);
}

/** Every pair in a list of drugs, each once. */
export function pairsOf(drugs: Drug[]): [Drug, Drug][] {
  return drugs.flatMap((b, i) => drugs.slice(0, i).map<[Drug, Drug]>((a) => [a, b]));
}

export interface Suggestions {
  /** The busiest drug and its busiest recorded partner. */
  recorded: [Drug, Drug] | null;
  /** The unrecorded pair of busy drugs with the most partners in common. */
  unrecorded: { pair: [Drug, Drug]; shared: number } | null;
  /** The hubs of the largest groups. */
  hubs: Drug[];
}

const BUSY_DRUGS = 60;
const SUGGESTED_HUBS = 5;

/** Checks worth trying first, picked from the data. */
export function suggestChecks(model: NetworkModel): Suggestions {
  const busy = findDrugs(model, "", BUSY_DRUGS);
  const partner = busy[0] && model.partners[busy[0].index][0];
  let unrecorded: Suggestions["unrecorded"] = null;
  for (const [a, b] of pairsOf(busy)) {
    if (isRecorded(model, a, b)) continue;
    const shared = splitPartners(model, a, b).shared.length;
    if (shared > (unrecorded?.shared ?? 0)) unrecorded = { pair: [a, b], shared };
  }
  return {
    recorded: partner ? [busy[0], partner] : null,
    unrecorded,
    hubs: model.groups.slice(0, SUGGESTED_HUBS).map(({ hub }) => hub),
  };
}
