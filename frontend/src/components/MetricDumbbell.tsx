import type { SliceMetrics } from "../types/api";

type MetricKey = "auc" | "auprc" | "accuracy" | "f1";

const METRICS: { key: MetricKey; name: string; meaning: string }[] = [
  { key: "auc", name: "AUROC", meaning: "How often a recorded pair outranks a random one" },
  { key: "auprc", name: "AUPRC", meaning: "How precise the ranking stays as more pairs are flagged" },
  { key: "accuracy", name: "Accuracy", meaning: "Pairs called correctly at a 0.5 cut" },
  { key: "f1", name: "F1", meaning: "Precision and recall in one number" },
];

const WIDTH = 640;
const ROW = 46;
/** Room for the metric names. */
const LEFT = 112;
const RIGHT = 48;
const TICKS = [0, 0.25, 0.5, 0.75, 1];

const x = (value: number) => LEFT + value * (WIDTH - LEFT - RIGHT);
const percent = (value: number | null) => (value === null ? "none" : value.toFixed(3));

interface Props {
  /** The harder slice, drawn as the soft dot. */
  from: SliceMetrics;
  /** The easier slice, drawn as the solid dot. */
  to: SliceMetrics;
  fromLabel: string;
  toLabel: string;
}

const shown = (from: SliceMetrics, to: SliceMetrics) =>
  METRICS.filter(({ key }) => from[key] !== null && to[key] !== null);

/** Each metric as a line between the two slices, on one 0 to 1 axis. */
export function MetricDumbbell({ from, to, fromLabel, toLabel }: Props) {
  const rows = shown(from, to);
  const height = rows.length * ROW + 26;
  return (
    <figure className="dumbbell">
      <ul className="chart-legend">
        <li>
          <span className="chart-legend__dot chart-legend__dot--baseline" />
          {fromLabel}
        </li>
        <li>
          <span className="chart-legend__dot chart-legend__dot--graph" />
          {toLabel}
        </li>
      </ul>
      <svg
        viewBox={`0 0 ${WIDTH} ${height}`}
        role="img"
        aria-label={`${fromLabel} and ${toLabel} scores for ${rows.length} metrics. The same numbers are in the table view.`}
      >
        {TICKS.map((tick) => (
          <g key={tick}>
            <line className="dumbbell__grid" x1={x(tick)} x2={x(tick)} y1={0} y2={rows.length * ROW} />
            <text className="dumbbell__tick" x={x(tick)} y={height - 6} textAnchor="middle">
              {tick}
            </text>
          </g>
        ))}
        {rows.map(({ key, name, meaning }, i) => {
          const start = from[key] as number;
          const end = to[key] as number;
          const y = i * ROW + ROW / 2;
          const better = end >= start;
          return (
            <g key={key} className="dumbbell__row">
              <title>{`${name}: ${meaning}. ${fromLabel} ${percent(start)}, ${toLabel} ${percent(end)}.`}</title>
              <rect className="dumbbell__hit" x={0} y={i * ROW} width={WIDTH} height={ROW} rx={8} />
              <text className="dumbbell__name" x={10} y={y + 5}>
                {name}
              </text>
              <line className="dumbbell__line" x1={x(start)} x2={x(end)} y1={y} y2={y} />
              <circle className="dumbbell__dot dumbbell__dot--baseline" cx={x(start)} cy={y} r={6} />
              <circle className="dumbbell__dot dumbbell__dot--graph" cx={x(end)} cy={y} r={7} />
              <text
                className="dumbbell__value"
                x={x(end) + (better ? 13 : -13)}
                y={y + 5}
                textAnchor={better ? "start" : "end"}
              >
                {end.toFixed(2)}
              </text>
              <text
                className="dumbbell__value dumbbell__value--soft"
                x={x(start) + (better ? -12 : 12)}
                y={y + 5}
                textAnchor={better ? "end" : "start"}
              >
                {start.toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

export function MetricTable({ from, to, fromLabel, toLabel }: Props) {
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col">{fromLabel}</th>
            <th scope="col">{toLabel}</th>
          </tr>
        </thead>
        <tbody>
          {METRICS.map(({ key, name, meaning }) => (
            <tr key={key}>
              <th scope="row">
                {name}
                <span className="data-table__note">{meaning}</span>
              </th>
              <td>{percent(from[key])}</td>
              <td>{percent(to[key])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
