import type { ConfusionMatrix } from "../types/api";

interface Part {
  key: string;
  count: number;
  label: string;
}

function Outcome({ title, parts }: { title: string; parts: Part[] }) {
  const total = parts.reduce((sum, { count }) => sum + count, 0);
  return (
    <div className="outcome">
      <h3>{title}</h3>
      <div className="outcome__bar" aria-hidden="true">
        {parts.map(({ key, count, label }) => (
          <span key={key} data-part={key} title={`${count} ${label}`} style={{ flex: `${count} 1 0` }} />
        ))}
      </div>
      <ul className="outcome__legend">
        {parts.map(({ key, count, label }) => (
          <li key={key} data-part={key}>
            <span className="outcome__key" />
            <strong>{count.toLocaleString()}</strong> {label}{" "}
            <span className="outcome__share">({Math.round((count / total) * 100)}%)</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** What the model did with each kind of test pair. */
export function OutcomeBars({ matrix }: { matrix: ConfusionMatrix }) {
  const recorded = matrix.true_positive + matrix.false_negative;
  const random = matrix.true_negative + matrix.false_positive;
  return (
    <div className="outcomes">
      <Outcome
        title={`${recorded.toLocaleString()} pairs that are on record`}
        parts={[
          { key: "found", count: matrix.true_positive, label: "flagged" },
          { key: "missed", count: matrix.false_negative, label: "missed" },
        ]}
      />
      <Outcome
        title={`${random.toLocaleString()} random pairs that are not on record`}
        parts={[
          { key: "flagged", count: matrix.false_positive, label: "flagged anyway" },
          { key: "cleared", count: matrix.true_negative, label: "left alone" },
        ]}
      />
    </div>
  );
}
