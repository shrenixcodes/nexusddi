import { createContext, useContext } from "react";
import type { VariantDescriptor } from "../types/api";

export interface VariantState {
  selected: string;
  setSelected: (variantId: string) => void;
  variants: VariantDescriptor[];
  activeDescriptor: VariantDescriptor | null;
  loaded: boolean;
}

export const VariantContext = createContext<VariantState>({
  selected: "review1_anchor",
  setSelected: () => {},
  variants: [],
  activeDescriptor: null,
  loaded: false,
});

export const useVariant = () => useContext(VariantContext);
