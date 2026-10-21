import { useEffect, useState } from "react";
import { useDebouncedValue } from "../hooks/useDebouncedValue";
import { ApiError, searchDrugs } from "../services/api";
import type { DrugSummary } from "../types/api";

interface DrugPickerProps {
  selected: DrugSummary[];
  onAdd: (drug: DrugSummary) => void;
  onRemove: (drugId: string) => void;
  max?: number;
  label?: string;
}

export function DrugPicker({ selected, onAdd, onRemove, max, label = "Search drugs" }: DrugPickerProps) {
  const [query, setQuery] = useState("");
  const debouncedQuery = useDebouncedValue(query, 300);
  const [results, setResults] = useState<DrugSummary[]>([]);
  const [status, setStatus] = useState<"idle" | "loading" | "error">("idle");
  const [errorMessage, setErrorMessage] = useState("");

  const atMax = max !== undefined && selected.length >= max;

  useEffect(() => {
    if (!debouncedQuery.trim()) {
      setResults([]);
      setStatus("idle");
      return;
    }

    let cancelled = false;
    setStatus("loading");
    searchDrugs(debouncedQuery)
      .then((response) => {
        if (cancelled) return;
        setResults(response.results);
        setStatus("idle");
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setErrorMessage(err instanceof ApiError ? err.message : "Search failed");
        setStatus("error");
      });

    return () => {
      cancelled = true;
    };
  }, [debouncedQuery]);

  const selectedIds = new Set(selected.map((d) => d.drug_id));

  return (
    <div className="drug-picker">
      <label className="drug-picker__label" htmlFor="drug-search-input">
        {label}
      </label>
      <input
        id="drug-search-input"
        type="text"
        className="drug-picker__input"
        placeholder="Type a DrugBank ID or drug name..."
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        disabled={atMax}
        aria-describedby="drug-search-help"
      />
      <p id="drug-search-help" className="drug-picker__help">
        {atMax
          ? `Maximum of ${max} drugs selected. Remove one to add another.`
          : "Results come from the 529-drug sample currently loaded in this prototype."}
      </p>

      {status === "loading" && <p className="drug-picker__status">Searching...</p>}
      {status === "error" && <p className="drug-picker__status drug-picker__status--error">{errorMessage}</p>}

      {results.length > 0 && status !== "loading" && (
        <ul className="drug-picker__results">
          {results.map((drug) => {
            const alreadySelected = selectedIds.has(drug.drug_id);
            return (
              <li key={drug.drug_id}>
                <button
                  type="button"
                  className="drug-picker__result"
                  disabled={alreadySelected || atMax}
                  onClick={() => {
                    onAdd(drug);
                    setQuery("");
                    setResults([]);
                  }}
                >
                  <span className="drug-picker__result-name">{drug.name ?? drug.drug_id}</span>
                  <span className="drug-picker__result-id">{drug.drug_id}</span>
                  {alreadySelected && <span className="drug-picker__result-tag">selected</span>}
                </button>
              </li>
            );
          })}
        </ul>
      )}

      {selected.length > 0 && (
        <ul className="drug-picker__chips">
          {selected.map((drug) => (
            <li key={drug.drug_id} className="drug-picker__chip">
              {drug.name ?? drug.drug_id}
              <button
                type="button"
                aria-label={`Remove ${drug.name ?? drug.drug_id}`}
                onClick={() => onRemove(drug.drug_id)}
              >
                &times;
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
