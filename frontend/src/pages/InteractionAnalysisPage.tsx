import { useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import { ErrorNotice, Pending } from "../components/Notice";
import { PairResult } from "../components/PairResult";
import { Question } from "../components/Question";
import { usePageTitle } from "../hooks/usePageTitle";
import type { Drug, NetworkModel } from "../network/model";
import { useNetwork } from "../state/network";
import { useStageFocus, WHOLE_NETWORK } from "../state/stage";

function OneDrug({ drug }: { drug: Drug | null }) {
  useStageFocus(useMemo(() => (drug ? { kind: "drug", drug } : WHOLE_NETWORK), [drug]));
  return (
    <p className="lead">
      {drug
        ? `Pick a second drug to see whether it is on record with ${drug.name}, and what the model makes of the pair.`
        : "Pick two drugs to see whether they are on record together, and what the model makes of the pair."}
    </p>
  );
}

function PairPage({ model }: { model: NetworkModel }) {
  const [params, setParams] = useSearchParams();
  const ids = [params.get("a"), params.get("b")];
  const [a, b] = ids.map((id) => (id ? (model.byId.get(id) ?? null) : null));
  const same = a !== null && a === b;
  const unknown = ids.filter((id) => id && !model.byId.has(id));
  usePageTitle(a && b ? `${a.name} and ${b.name}` : "Check a pair");

  return (
    <>
      <h1 className="visually-hidden">Check a pair of drugs</h1>
      <Question
        model={model}
        a={a}
        b={b}
        onChange={(nextA, nextB) => {
          const next = new URLSearchParams();
          if (nextA) next.set("a", nextA.id);
          if (nextB) next.set("b", nextB.id);
          setParams(next);
        }}
      />
      {unknown.length > 0 && (
        <ErrorNotice title={`${unknown.join(" and ")} is not in the data`}>
          <p>The data covers {model.drugs.length} drugs. Pick one of them above.</p>
        </ErrorNotice>
      )}
      {same && (
        <ErrorNotice title="Pick two different drugs">
          <p>Both blanks hold {a.name}. Change one of them to check a pair.</p>
        </ErrorNotice>
      )}
      {a && b && !same && <PairResult model={model} a={a} b={b} />}
      {(!a || !b) && <OneDrug drug={a ?? b} />}
    </>
  );
}

export function InteractionAnalysisPage() {
  const network = useNetwork();
  return network.status === "ready" ? (
    <PairPage model={network.data} />
  ) : (
    <Pending request={network} what="the drug network" />
  );
}
