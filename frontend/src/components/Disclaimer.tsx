import { RESEARCH_PROTOTYPE_NOTICE } from "../constants";

export function Disclaimer() {
  return (
    <p className="disclaimer" role="note">
      {RESEARCH_PROTOTYPE_NOTICE}
    </p>
  );
}
