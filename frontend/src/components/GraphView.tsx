import type { DrugSummary, InteractionPredictResponse } from "../types/api";

interface GraphViewProps {
  center: DrugSummary;
  neighbors: DrugSummary[];
  predictedEdge: { drug: DrugSummary; result: InteractionPredictResponse } | null;
  onNodeClick: (drug: DrugSummary) => void;
}

const WIDTH = 640;
const HEIGHT = 520;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const RADIUS = 200;

function layoutPosition(index: number, total: number) {
  const angle = (2 * Math.PI * index) / Math.max(total, 1) - Math.PI / 2;
  return {
    x: CENTER_X + RADIUS * Math.cos(angle),
    y: CENTER_Y + RADIUS * Math.sin(angle),
  };
}

export function GraphView({ center, neighbors, predictedEdge, onNodeClick }: GraphViewProps) {
  const predictedIsLikely = predictedEdge?.result.predicted_label === "likely_interaction";

  return (
    <div className="graph-view">
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`Known and predicted interactions for ${center.name ?? center.drug_id}`}
        className="graph-view__svg"
      >
        {neighbors.map((neighbor, i) => {
          const pos = layoutPosition(i, neighbors.length);
          return (
            <line
              key={`edge-${neighbor.drug_id}`}
              x1={CENTER_X}
              y1={CENTER_Y}
              x2={pos.x}
              y2={pos.y}
              className="graph-view__edge graph-view__edge--known"
            />
          );
        })}

        {predictedEdge && (
          <line
            x1={CENTER_X}
            y1={CENTER_Y}
            x2={CENTER_X}
            y2={CENTER_Y - RADIUS - 60}
            className={`graph-view__edge graph-view__edge--predicted ${
              predictedIsLikely ? "graph-view__edge--predicted-likely" : "graph-view__edge--predicted-unlikely"
            }`}
          />
        )}

        {neighbors.map((neighbor, i) => {
          const pos = layoutPosition(i, neighbors.length);
          return (
            <g
              key={neighbor.drug_id}
              className="graph-view__node graph-view__node--neighbor"
              onClick={() => onNodeClick(neighbor)}
              role="button"
              tabIndex={0}
              aria-label={`Recenter graph on ${neighbor.name ?? neighbor.drug_id}`}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") onNodeClick(neighbor);
              }}
            >
              <circle cx={pos.x} cy={pos.y} r={10} />
              <text x={pos.x} y={pos.y - 14} textAnchor="middle">
                {neighbor.name ?? neighbor.drug_id}
              </text>
            </g>
          );
        })}

        {predictedEdge && (
          <g className="graph-view__node graph-view__node--predicted">
            <circle cx={CENTER_X} cy={CENTER_Y - RADIUS - 60} r={10} />
            <text x={CENTER_X} y={CENTER_Y - RADIUS - 74} textAnchor="middle">
              {predictedEdge.drug.name ?? predictedEdge.drug.drug_id} (
              {predictedEdge.result.risk_score?.toFixed(2)})
            </text>
          </g>
        )}

        <g className="graph-view__node graph-view__node--center">
          <circle cx={CENTER_X} cy={CENTER_Y} r={16} />
          <text x={CENTER_X} y={CENTER_Y + 32} textAnchor="middle">
            {center.name ?? center.drug_id}
          </text>
        </g>
      </svg>

      <div className="graph-view__legend" aria-hidden="false">
        <h3>Legend</h3>
        <ul>
          <li>
            <span className="legend-swatch legend-swatch--center" /> Selected drug
          </li>
          <li>
            <span className="legend-swatch legend-swatch--known" /> Known recorded interaction
          </li>
          <li>
            <span className="legend-swatch legend-swatch--predicted" /> Model-predicted edge (not
            a confirmed fact)
          </li>
        </ul>
      </div>

      <details className="graph-view__text-alternative">
        <summary>Text list of known interactions (accessible alternative)</summary>
        <ul>
          {neighbors.map((n) => (
            <li key={n.drug_id}>{n.name ?? n.drug_id}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}
