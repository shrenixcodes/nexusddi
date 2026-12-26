import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { pairPath, regimenPath } from "../paths";
import { NoModelNotice, Pending } from "../components/Notice";
import { Question } from "../components/Question";
import { RecentChecks } from "../components/RecentChecks";
import { usePageTitle } from "../hooks/usePageTitle";
import { useRequest } from "../hooks/useRequest";
import type { Drug, NetworkModel } from "../network/model";
import { suggestChecks } from "../network/model";
import { getModelMetrics } from "../services/api";
import { useNetwork } from "../state/network";
import { useStageFocus, WHOLE_NETWORK } from "../state/stage";

function Example({ to, drugs, reason }: { to: string; drugs: Drug[]; reason: string }) {
  const names = drugs.map(({ name }) => name).join(drugs.length === 2 ? " and " : ", ");
  return (
    <li>
      <Link className="example" to={to}>
        <span className="example__names">{names}</span>
        <span className="example__reason">{reason}</span>
      </Link>
    </li>
  );
}

function Examples({ model }: { model: NetworkModel }) {
  const { recorded, unrecorded, hubs } = useMemo(() => suggestChecks(model), [model]);
  return (
    <section className="section">
      <h2>Or start from one of these</h2>
      <ul className="rows">
        {recorded && (
          <Example
            to={pairPath(...recorded)}
            drugs={recorded}
            reason="The busiest drug in the data and its busiest partner, on record together."
          />
        )}
        {unrecorded && (
          <Example
            to={pairPath(...unrecorded.pair)}
            drugs={unrecorded.pair}
            reason={`Not on record, yet ${unrecorded.shared} drugs interact with both.`}
          />
        )}
        {hubs.length > 2 && (
          <Example
            to={regimenPath(hubs)}
            drugs={hubs}
            reason="A regimen made of the drugs in the middle of the largest groups."
          />
        )}
      </ul>
    </section>
  );
}

function ModelSummary() {
  const metrics = useRequest(getModelMetrics);
  if (metrics.status !== "ready") return null;
  if (!metrics.data.model_available) return <NoModelNotice />;
  const auroc = metrics.data.runs[0]?.overall.auc;
  if (!auroc) return null;
  return (
    <section className="section">
      <h2>How far to trust the score</h2>
      <p>
        Given one recorded pair and one random pair, both built from drugs it never trained on, the
        model scores the recorded one higher {Math.round(auroc * 100)}% of the time.{" "}
        <Link to="/evaluation">See how it was tested</Link>
      </p>
    </section>
  );
}

function Home({ model }: { model: NetworkModel }) {
  const navigate = useNavigate();
  const [[a, b], setPicked] = useState<[Drug | null, Drug | null]>([null, null]);
  const picked = a ?? b;
  useStageFocus(
    useMemo(() => (picked ? { kind: "drug", drug: picked } : WHOLE_NETWORK), [picked]),
  );

  return (
    <>
      <h1 className="visually-hidden">Check a pair of drugs</h1>
      <Question
        model={model}
        a={a}
        b={b}
        onChange={(nextA, nextB) => {
          if (nextA && nextB) navigate(pairPath(nextA, nextB));
          else setPicked([nextA, nextB]);
        }}
      />
      <p className="lead">
        Pick any two of {model.drugs.length} drugs. You get what is on record, what the model
        expects, and where both sit in the network.
      </p>
      <RecentChecks model={model} />
      <Examples model={model} />
      <ModelSummary />
    </>
  );
}

export function DashboardPage() {
  usePageTitle(null);
  const network = useNetwork();
  return network.status === "ready" ? (
    <Home model={network.data} />
  ) : (
    <Pending request={network} what="the drug network" />
  );
}
