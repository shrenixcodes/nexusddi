import { useId, type CSSProperties } from "react";
import { formatScore } from "../format";

const RUNGS = 20;
const DEFAULT_THRESHOLD = 0.36;
const WIDTH = 440;
const HEIGHT = 58;
const RAIL = 8;
const STEP = WIDTH / RUNGS;

interface LadderProps {
  /** Model score from 0 to 1, or null while there is none. */
  score: number | null;
  flagged: boolean;
  /** Active flagging threshold (defaults to 0.36 when omitted). */
  threshold?: number;
  /** Optional [lower, upper] manual-review abstention band around threshold. */
  abstentionBand?: [number, number] | null;
}

function describe(score: number | null, flagged: boolean, threshold: number) {
  if (score === null) return "No score yet";
  return `Score ${formatScore(score)} out of 1, ${flagged ? "flagged" : "not flagged"}. Pairs are flagged from ${threshold.toFixed(2)}.`;
}

/**
 * The model's score as a ladder. Each rung that closes stands for 0.05, the same
 * way the strand between two drugs closes in the network.
 */
export function Ladder({
  score,
  flagged,
  threshold = DEFAULT_THRESHOLD,
  abstentionBand = null,
}: LadderProps) {
  const gradient = useId();
  const closed = score === null ? 0 : Math.round(score * RUNGS);
  const middle = HEIGHT / 2;
  const clampedT = Math.min(Math.max(threshold, 0), 1);
  const bandX = abstentionBand ? Math.max(0, abstentionBand[0]) * WIDTH : null;
  const bandW =
    abstentionBand && bandX !== null
      ? Math.max(0, (Math.min(1, abstentionBand[1]) - Math.max(0, abstentionBand[0])) * WIDTH)
      : null;

  return (
    <svg
      className="ladder"
      data-flagged={flagged}
      viewBox={`0 0 ${WIDTH} ${HEIGHT + 12}`}
      role="img"
      aria-label={describe(score, flagged, clampedT)}
    >
      <defs>
        <linearGradient id={gradient} gradientUnits="userSpaceOnUse" x1="0" x2={WIDTH} y1="0" y2="0">
          <stop offset="0" className="ladder__start" />
          <stop offset="0.5" className="ladder__middle" />
          <stop offset="1" className="ladder__end" />
        </linearGradient>
      </defs>
      {bandX !== null && bandW !== null && bandW > 0 && (
        <rect
          className="ladder__band"
          x={bandX}
          y={2}
          width={bandW}
          height={HEIGHT - 4}
          rx={4}
        />
      )}
      <g stroke={`url(#${gradient})`} strokeLinecap="round">
        {Array.from({ length: RUNGS }, (_, i) => {
          const x = STEP * (i + 0.5);
          return (
            // A new key restarts the closing animation when the score changes.
            <g
              key={`${i}-${score}`}
              className="ladder__rung"
              data-closed={i < closed}
              style={{ "--rung": i } as CSSProperties}
            >
              <path d={`M${x} ${RAIL}V${middle}`} pathLength="1" />
              <path d={`M${x} ${HEIGHT - RAIL}V${middle}`} pathLength="1" />
            </g>
          );
        })}
        {/* A flat path has no height for the gradient to fill, so the rails bend by a hair. */}
        <path className="ladder__rail" d={`M${RAIL / 2} ${RAIL / 2}L${WIDTH - RAIL / 2} ${RAIL / 2 + 0.01}`} />
        <path
          className="ladder__rail"
          d={`M${RAIL / 2} ${HEIGHT - RAIL / 2}L${WIDTH - RAIL / 2} ${HEIGHT - RAIL / 2 + 0.01}`}
        />
      </g>
      <path className="ladder__threshold" d={`M${WIDTH * clampedT} ${HEIGHT + 3}v8`} />
    </svg>
  );
}

/** A row-sized ladder that only shows how many rungs are closed. */
export function SmallLadder({ score, flagged }: LadderProps) {
  const closed = score === null ? 0 : Math.round(score * RUNGS);
  return (
    <svg className="ladder ladder--small" data-flagged={flagged} viewBox="0 0 100 18" aria-hidden="true">
      <path className="ladder__closed" d={rungs(0, closed)} />
      <path className="ladder__open" d={rungs(closed, RUNGS)} />
    </svg>
  );
}

const rungs = (from: number, to: number) =>
  Array.from({ length: Math.max(to - from, 0) }, (_, i) => `M${(from + i) * 5 + 2.5} 2v14`).join("");
