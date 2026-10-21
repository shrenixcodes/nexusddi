import type { PredictedLabel } from "../types/api";

interface RiskBadgeProps {
  predictedLabel: PredictedLabel | null;
  riskScore: number | null;
}

export function RiskBadge({ predictedLabel, riskScore }: RiskBadgeProps) {
  if (predictedLabel === null || riskScore === null) {
    return <span className="risk-badge risk-badge--unknown">No prediction available</span>;
  }

  const isLikely = predictedLabel === "likely_interaction";
  return (
    <span className={`risk-badge ${isLikely ? "risk-badge--likely" : "risk-badge--unlikely"}`}>
      {isLikely ? "Likely interaction" : "No recorded interaction"}
      <span className="risk-badge__score" title="Uncalibrated model output, not a clinical probability">
        score {riskScore.toFixed(2)}
      </span>
    </span>
  );
}
