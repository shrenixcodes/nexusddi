import type { Drug } from "../network/model";
import { cssTint } from "../network/scene/tints";

const SMALLEST = 9;
const LARGEST = 22;

/** A drug as it looks in the network: tinted by group, larger with more interactions. */
export function DrugBall({ drug, maxDegree }: { drug: Drug; maxDegree: number }) {
  const size = SMALLEST + (LARGEST - SMALLEST) * Math.sqrt(drug.degree / Math.max(maxDegree, 1));
  return (
    <span className="drug-ball" aria-hidden="true">
      <span
        className="drug-ball__clay"
        style={{ width: size, height: size, backgroundColor: cssTint(drug) }}
      />
    </span>
  );
}
