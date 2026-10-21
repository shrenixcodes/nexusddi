import type { EvidenceItem } from "../types/api";

export function EvidenceList({ evidence }: { evidence: EvidenceItem[] }) {
  if (evidence.length === 0) {
    return (
      <p className="evidence-list__empty">
        No supporting evidence (shared interaction partners or structurally similar drugs) was
        found in the training graph for this pair.
      </p>
    );
  }

  return (
    <ul className="evidence-list">
      {evidence.map((item, index) => (
        <li key={index} className={`evidence-list__item evidence-list__item--${item.type}`}>
          {item.detail}
        </li>
      ))}
    </ul>
  );
}
