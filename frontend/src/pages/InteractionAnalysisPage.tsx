import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ErrorNotice, Pending } from "../components/Notice";
import { PairResult, type PairOperand } from "../components/PairResult";
import { Question } from "../components/Question";
import { VariantPicker } from "../components/VariantPicker";
import { usePageTitle } from "../hooks/usePageTitle";
import type { Drug, NetworkModel } from "../network/model";
import { useNetwork } from "../state/network";
import { useStageFocus, WHOLE_NETWORK } from "../state/stage";

const ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O";

function OneDrug({ drug }: { drug: Drug | null }) {
  useStageFocus(useMemo(() => (drug ? { kind: "drug", drug } : WHOLE_NETWORK), [drug]));
  return (
    <p className="lead">
      {drug
        ? `Pick a second drug to see whether it is on record with ${drug.name}, and what the model makes of the pair.`
        : "Pick two drugs — or switch below to enter an unseen molecule by SMILES — to check interactions, severity, and shared structural motifs."}
    </p>
  );
}

function PairPage({ model }: { model: NetworkModel }) {
  const [params, setParams] = useSearchParams();
  const ids = [params.get("a"), params.get("b")];
  const [a, b] = ids.map((id) => (id ? (model.byId.get(id) ?? null) : null));
  const asmiParam = params.get("asmi")?.trim() || "";
  const bsmiParam = params.get("bsmi")?.trim() || "";
  const [showSmiles, setShowSmiles] = useState(Boolean(asmiParam || bsmiParam));
  const [draftSmilesB, setDraftSmilesB] = useState(bsmiParam);

  const same = (a !== null && a === b) || (asmiParam !== "" && asmiParam === bsmiParam);
  const unknown = ids.filter((id) => id && !model.byId.has(id));

  const opA: PairOperand | null = a
    ? { kind: "catalog", drug: a }
    : asmiParam
      ? { kind: "smiles", smiles: asmiParam, label: "Unseen SMILES A" }
      : null;
  const opB: PairOperand | null = b
    ? { kind: "catalog", drug: b }
    : bsmiParam
      ? { kind: "smiles", smiles: bsmiParam, label: "Unseen SMILES B" }
      : null;

  usePageTitle(
    opA && opB
      ? `${opA.kind === "catalog" ? opA.drug.name : opA.label} and ${opB.kind === "catalog" ? opB.drug.name : opB.label}`
      : "Check a pair",
  );

  return (
    <>
      <h1 className="visually-hidden">Check a pair of drugs</h1>
      <VariantPicker />
      <Question
        model={model}
        a={a}
        b={b}
        onChange={(nextA, nextB) => {
          const next = new URLSearchParams();
          if (nextA) next.set("a", nextA.id);
          else if (asmiParam) next.set("asmi", asmiParam);
          if (nextB) next.set("b", nextB.id);
          else if (bsmiParam) next.set("bsmi", bsmiParam);
          setParams(next);
        }}
      />

      <div className="smiles-toggle">
        <button
          type="button"
          className="text-button"
          onClick={() => setShowSmiles((open) => !open)}
        >
          {showSmiles ? "Hide unseen SMILES input" : "Or test an unseen molecule by SMILES"}
        </button>
        {showSmiles && (
          <form
            className="smiles-form"
            onSubmit={(e) => {
              e.preventDefault();
              const next = new URLSearchParams(params);
              if (draftSmilesB.trim()) {
                next.delete("b");
                next.set("bsmi", draftSmilesB.trim());
              } else {
                next.delete("bsmi");
              }
              setParams(next);
            }}
          >
            <label htmlFor="pair-unseen-smiles" className="smiles-form__label">
              Second molecule SMILES (paired with {a ? a.name : "first drug"})
            </label>
            <div className="smiles-form__row">
              <input
                id="pair-unseen-smiles"
                type="text"
                value={draftSmilesB}
                onChange={(e) => setDraftSmilesB(e.target.value)}
                placeholder={`e.g. ${ASPIRIN_SMILES}`}
              />
              <button type="submit" className="button">
                Score SMILES
              </button>
              <button
                type="button"
                className="button button--quiet"
                onClick={() => setDraftSmilesB(ASPIRIN_SMILES)}
              >
                Aspirin example
              </button>
            </div>
          </form>
        )}
      </div>

      {unknown.length > 0 && (
        <ErrorNotice title={`${unknown.join(" and ")} is not in the data`}>
          <p>The data covers {model.drugs.length} drugs. Pick one of them above.</p>
        </ErrorNotice>
      )}
      {same && (
        <ErrorNotice title="Pick two different drugs">
          <p>Both blanks hold the same entry. Change one of them to check a pair.</p>
        </ErrorNotice>
      )}
      {opA && opB && !same && <PairResult model={model} a={opA} b={opB} />}
      {(!opA || !opB) && <OneDrug drug={a ?? b} />}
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
