import type { Drug, PartnerSplit } from "../network/model";

/** How two drugs' recorded partners split, in the colors they have in the network. */
export function OverlapBar({ a, b, split }: { a: Drug; b: Drug; split: PartnerSplit }) {
  const parts = [
    { key: "a", count: split.onlyA.length, label: `only ${a.name}` },
    { key: "both", count: split.shared.length, label: "both" },
    { key: "b", count: split.onlyB.length, label: `only ${b.name}` },
  ];
  return (
    <div className="overlap">
      <div className="overlap__bar">
        {parts
          .filter(({ count }) => count > 0)
          .map(({ key, count, label }) => (
            <span
              key={key}
              className="overlap__part"
              data-part={key}
              title={`${count} ${label}`}
              style={{ flex: `${count} 1 0` }}
            />
          ))}
      </div>
      <ul className="overlap__legend">
        {parts.map(({ key, count, label }) => (
          <li key={key} data-part={key}>
            <span className="overlap__key" />
            <strong>{count}</strong>
            <span className="overlap__label" title={label}>
              {label}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
