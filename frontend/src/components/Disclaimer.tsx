import { RESEARCH_PROTOTYPE_NOTICE } from "../constants";

export function Disclaimer({ text }: { text?: string }) {
  return (
    <p className="disclaimer" role="note">
      <strong>Research prototype.</strong> {text ?? RESEARCH_PROTOTYPE_NOTICE}
    </p>
  );
}
