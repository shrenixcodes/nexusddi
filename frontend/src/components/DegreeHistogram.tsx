import { useMemo } from "react";
import type { Drug, NetworkModel } from "../network/model";

const BIN = 10;
const WIDTH = 440;
const HEIGHT = 96;

/** How many drugs have each number of recorded interactions, with one drug marked. */
export function DegreeHistogram({ model, drug }: { model: NetworkModel; drug: Drug }) {
  const bins = useMemo(() => {
    const counts = Array.from({ length: Math.floor(model.maxDegree / BIN) + 1 }, () => 0);
    for (const other of model.drugs) counts[Math.floor(other.degree / BIN)] += 1;
    return counts;
  }, [model]);
  const tallest = Math.max(...bins);
  const step = WIDTH / bins.length;
  const own = Math.floor(drug.degree / BIN);

  return (
    <figure className="histogram">
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={`Drugs by number of recorded interactions, in steps of ${BIN}. ${drug.name} is in the ${own * BIN} to ${own * BIN + BIN - 1} step.`}>
        {bins.map((count, i) => {
          const height = count === 0 ? 0 : Math.max((count / tallest) * (HEIGHT - 4), 3);
          return (
            <rect
              key={i}
              className="histogram__bar"
              data-own={i === own}
              x={i * step + 1}
              y={HEIGHT - height}
              width={step - 2}
              height={height}
              rx="2"
            >
              <title>{`${count} drugs with ${i * BIN} to ${i * BIN + BIN - 1} recorded interactions`}</title>
            </rect>
          );
        })}
      </svg>
      <figcaption className="histogram__axis">
        <span>0 interactions</span>
        <span>{model.maxDegree}</span>
      </figcaption>
    </figure>
  );
}
