import type { SplitMetrics } from "../types/api";

type MetricKey = "auroc" | "auprc" | "precision" | "recall" | "f1";

const METRICS: { key: MetricKey; name: string; meaning: string }[] = [
  { key: "auroc", name: "AUROC", meaning: "How often a recorded pair outranks a random one" },
  { key: "auprc", name: "AUPRC", meaning: "How precise the ranking stays as more pairs are flagged" },
  { key: "precision", name: "Precision", meaning: "Flagged pairs that are on record" },
  { key: "recall", name: "Recall", meaning: "Recorded pairs that get flagged" },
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
  baseline: SplitMetrics;
  graph: SplitMetrics;
}

/** Each metric as a line from the baseline's value to the graph model's, on one 0 to 1 axis. */
export function MetricDumbbell({ baseline, graph }: Props) {
  const height = METRICS.length * ROW + 26;
  return (
    <figure className="dumbbell">
      <ul className="chart-legend">
        <li>
          <span className="chart-legend__dot chart-legend__dot--baseline" />
          Baseline, logistic regression
        </li>
        <li>
          <span className="chart-legend__dot chart-legend__dot--graph" />
          Graph model
        </li>
      </ul>
      <svg viewBox={`0 0 ${WIDTH} ${height}`} role="img" aria-label="Baseline and graph model scores for five metrics. The same numbers are in the table view.">
          {TICKS.map((tick) => (
            <g key={tick}>
              <line className="dumbbell__grid" x1={x(tick)} x2={x(tick)} y1={0} y2={METRICS.length * ROW} />
              <text className="dumbbell__tick" x={x(tick)} y={height - 6} textAnchor="middle">
                {tick}
              </text>
            </g>
          ))}
          {METRICS.map(({ key, name, meaning }, i) => {
            const from = baseline[key];
            const to = graph[key];
            if (from === null || to === null) return null;
            const y = i * ROW + ROW / 2;
            const better = to >= from;
            return (
              <g key={key} className="dumbbell__row">
                <title>{`${name}: ${meaning}. Baseline ${percent(from)}, graph model ${percent(to)}.`}</title>
                <rect className="dumbbell__hit" x={0} y={i * ROW} width={WIDTH} height={ROW} rx={8} />
                <text className="dumbbell__name" x={10} y={y + 5}>
                  {name}
                </text>
                <line className="dumbbell__line" x1={x(from)} x2={x(to)} y1={y} y2={y} />
                <circle className="dumbbell__dot dumbbell__dot--baseline" cx={x(from)} cy={y} r={6} />
                <circle className="dumbbell__dot dumbbell__dot--graph" cx={x(to)} cy={y} r={7} />
                <text
                  className="dumbbell__value"
                  x={x(to) + (better ? 13 : -13)}
                  y={y + 5}
                  textAnchor={better ? "start" : "end"}
                >
                  {to.toFixed(2)}
                </text>
                <text
                  className="dumbbell__value dumbbell__value--soft"
                  x={x(from) + (better ? -12 : 12)}
                  y={y + 5}
                  textAnchor={better ? "end" : "start"}
                >
                  {from.toFixed(2)}
                </text>
              </g>
            );
          })}
      </svg>
    </figure>
  );
}

export function MetricTable({ baseline, graph }: Props) {
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col">Baseline</th>
            <th scope="col">Graph model</th>
          </tr>
        </thead>
        <tbody>
          {METRICS.map(({ key, name, meaning }) => (
            <tr key={key}>
              <th scope="row">
                {name}
                <span className="data-table__note">{meaning}</span>
              </th>
              <td>{percent(baseline[key])}</td>
              <td>{percent(graph[key])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
