import type { Drug } from "./network/model";

export const storyPath = (drug: Drug) => `/graph?drug=${encodeURIComponent(drug.id)}`;

export const pairPath = (a: Drug, b: Drug) =>
  `/interactions?a=${encodeURIComponent(a.id)}&b=${encodeURIComponent(b.id)}`;

export const regimenPath = (drugs: Drug[]) =>
  `/polypharmacy?drugs=${drugs.map((drug) => encodeURIComponent(drug.id)).join(",")}`;
