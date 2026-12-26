import type { Drug, NetworkModel } from "../network/model";
import { DrugField } from "./DrugField";

interface QuestionProps {
  model: NetworkModel;
  a: Drug | null;
  b: Drug | null;
  onChange: (a: Drug | null, b: Drug | null) => void;
}

/** "Does A interact with B?", with both drugs as blanks to fill in. */
export function Question({ model, a, b, onChange }: QuestionProps) {
  return (
    <div className="question" role="group" aria-label="Pick two drugs to check">
      Does{" "}
      <DrugField
        model={model}
        label="First drug"
        placeholder="one drug"
        look="blank"
        value={a}
        exclude={b ? [b] : []}
        onChange={(drug) => onChange(drug, b)}
      />{" "}
      interact with{" "}
      <span className="question__end">
        <DrugField
          key={a?.id}
          model={model}
          label="Second drug"
          placeholder="another"
          look="blank"
          value={b}
          exclude={a ? [a] : []}
          autoFocus={a !== null && b === null}
          onChange={(drug) => onChange(a, drug)}
        />
        ?
      </span>
    </div>
  );
}
