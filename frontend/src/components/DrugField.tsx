import { useId, useRef, useState, type KeyboardEvent } from "react";
import type { Drug, NetworkModel } from "../network/model";
import { findDrugs } from "../network/model";
import { pointAt } from "../state/stage";
import { DrugBall } from "./DrugBall";

const RESULTS = 7;

interface DrugFieldProps {
  model: NetworkModel;
  label: string;
  placeholder: string;
  value: Drug | null;
  onChange: (drug: Drug) => void;
  /** Drugs that are already taken and cannot be chosen here. */
  exclude?: Drug[];
  /** "blank" sits inside a sentence, "box" is a field of its own. */
  look?: "blank" | "box";
  autoFocus?: boolean;
}

/** Finds a drug by name or DrugBank ID. The list opens on focus and works from the keyboard. */
export function DrugField({
  model,
  label,
  placeholder,
  value,
  onChange,
  exclude = [],
  look = "box",
  autoFocus,
}: DrugFieldProps) {
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  /** What someone is typing, or null while the field shows its value. */
  const [query, setQuery] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);

  const text = query ?? value?.name ?? "";
  const matches = open
    ? findDrugs(model, query ?? "", RESULTS + exclude.length)
        .filter((drug) => !exclude.includes(drug))
        .slice(0, RESULTS)
    : [];
  const optionId = (index: number) => `${id}-option-${index}`;

  function close() {
    setOpen(false);
    setQuery(null);
    pointAt(null);
  }

  function highlight(index: number) {
    setActive(index);
    pointAt(matches[index] ?? null);
  }

  function choose(drug: Drug) {
    close();
    onChange(drug);
  }

  function handleKeyDown(event: KeyboardEvent) {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      if (!open) {
        setOpen(true);
        setActive(0);
      } else if (matches.length > 0) {
        highlight((active + step + matches.length) % matches.length);
      }
    } else if (event.key === "Enter" && open) {
      event.preventDefault();
      if (matches[active]) choose(matches[active]);
    } else if (event.key === "Escape" && open) {
      event.stopPropagation();
      close();
    }
  }

  return (
    <span className={`drug-field drug-field--${look}`} data-filled={value !== null}>
      <label className="visually-hidden" htmlFor={id}>
        {label}
      </label>
      <span className="drug-field__control">
        {/* Sizes the input to its text, so a sentence can flow around it. */}
        <span className="drug-field__size" aria-hidden="true">
          {text || placeholder}
        </span>
        <input
          ref={input}
          id={id}
          className="drug-field__input"
          type="text"
          // The width comes from the text beside it, not from the default size.
          size={1}
          role="combobox"
          autoComplete="off"
          autoCapitalize="off"
          spellCheck={false}
          autoFocus={autoFocus}
          placeholder={placeholder}
          title={query === null ? value?.name : undefined}
          value={text}
          aria-expanded={open}
          aria-controls={`${id}-list`}
          aria-autocomplete="list"
          aria-activedescendant={open && matches[active] ? optionId(active) : undefined}
          onFocus={(event) => {
            event.currentTarget.select();
            setOpen(true);
            setActive(0);
          }}
          onClick={() => setOpen(true)}
          onBlur={close}
          onChange={(event) => {
            setQuery(event.target.value);
            setOpen(true);
            setActive(0);
          }}
          onKeyDown={handleKeyDown}
        />
      </span>
      {open && (
        <span className="drug-menu">
          <span className="drug-menu__hint">
            {query?.trim() ? "Matching drugs" : "Drugs with the most recorded interactions"}
          </span>
          <span className="drug-menu__list" id={`${id}-list`} role="listbox" aria-label={label}>
            {matches.map((drug, index) => (
              <span
                key={drug.id}
                id={optionId(index)}
                role="option"
                aria-selected={index === active}
                className="drug-menu__option"
                title={drug.name}
                onPointerMove={() => index !== active && highlight(index)}
                // Keeps focus in the field, so choosing is not cut short by the blur.
                onPointerDown={(event) => event.preventDefault()}
                onClick={() => choose(drug)}
              >
                <DrugBall drug={drug} maxDegree={model.maxDegree} />
                <span className="drug-menu__name">{drug.name}</span>
                <span className="drug-menu__count">
                  {drug.degree}
                  <span className="visually-hidden"> recorded interactions</span>
                </span>
              </span>
            ))}
          </span>
          {matches.length === 0 && (
            <span className="drug-menu__empty">
              No drug matches “{query}”. The data covers {model.drugs.length} drugs. Try another
              spelling or a DrugBank ID.
            </span>
          )}
        </span>
      )}
    </span>
  );
}
