import { Link } from "react-router-dom";
import type { Drug } from "../network/model";
import { storyPath } from "../paths";
import { pointsAt } from "../state/stage";
import { DrugBall } from "./DrugBall";
/** A drug that leads to its story. */
export function DrugChip({ drug, maxDegree }: { drug: Drug; maxDegree: number }) {
  return (
    <Link className="drug-chip" to={storyPath(drug)} title={drug.name} {...pointsAt(drug)}>
      <DrugBall drug={drug} maxDegree={maxDegree} />
      <span className="drug-chip__name">{drug.name}</span>
    </Link>
  );
}
