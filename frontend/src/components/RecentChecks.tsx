import { Link } from "react-router-dom";
import type { Drug, NetworkModel } from "../network/model";
import { clearRecentChecks, useRecentChecks, type RecentCheck } from "../state/recentChecks";
import { pairPath, regimenPath } from "../paths";
import { formatScore } from "../format";
import { SmallLadder } from "./Ladder";

function Row({ check, drugs }: { check: RecentCheck; drugs: Drug[] }) {
  const names = drugs.map((drug) => drug.name).join(check.kind === "pair" ? " and " : ", ");
  const isPair = check.kind === "pair";
  return (
    <li>
      <Link className="check-row" to={isPair ? pairPath(drugs[0], drugs[1]) : regimenPath(drugs)}>
        <span className="check-row__names" title={names}>
          {names}
        </span>
        {isPair ? (
          <>
            <SmallLadder score={check.score} flagged={check.flagged} />
            <span className="check-row__result">
              {formatScore(check.score)}
              <span className="visually-hidden">{check.flagged ? ", flagged" : ", not flagged"}</span>
            </span>
          </>
        ) : (
          <span className="check-row__result check-row__result--wide">
            {check.flaggedPairs} of {check.pairs} pairs flagged
          </span>
        )}
      </Link>
    </li>
  );
}

/** What was checked before, kept in this browser. Each row reopens it with its network. */
export function RecentChecks({ model }: { model: NetworkModel }) {
  const checks = useRecentChecks().flatMap((check) => {
    const drugs = check.drugIds.map((id) => model.byId.get(id));
    return drugs.every((drug) => drug !== undefined) && drugs.length > 1 ? [{ check, drugs }] : [];
  });
  if (checks.length === 0) return null;
  return (
    <section className="section">
      <div className="section__head">
        <h2>Your recent checks</h2>
        <button type="button" className="text-button" onClick={clearRecentChecks}>
          Clear
        </button>
      </div>
      <ul className="rows">
        {checks.map(({ check, drugs }) => (
          <Row key={check.kind + check.drugIds.join()} check={check} drugs={drugs} />
        ))}
      </ul>
    </section>
  );
}
