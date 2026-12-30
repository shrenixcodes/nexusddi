import { useVariant } from "../state/variant";

export function VariantPicker() {
  const { selected, setSelected, variants, activeDescriptor } = useVariant();
  if (variants.length === 0) return null;

  return (
    <div className="variant-bar" role="region" aria-label="Model variant">
      <div className="variant-bar__head">
        <span className="variant-bar__label">Model version</span>
        {activeDescriptor && !activeDescriptor.available && (
          <span className="variant-bar__note">
            Checkpoint not on this machine — requests fall back to Standard (BioSNAP)
          </span>
        )}
      </div>
      <div className="variant-pills" role="radiogroup" aria-label="Choose a model variant">
        {variants.map((variant) => {
          const active = variant.id === selected;
          return (
            <button
              key={variant.id}
              type="button"
              role="radio"
              aria-checked={active}
              className="variant-pill"
              data-available={variant.available}
              title={variant.description}
              onClick={() => setSelected(variant.id)}
            >
              <span className="variant-pill__name">{variant.label}</span>
              <span className="variant-pill__meta">
                {variant.available
                  ? variant.threshold !== null
                    ? `t=${variant.threshold.toFixed(2)}`
                    : "ready"
                  : "fallback"}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
