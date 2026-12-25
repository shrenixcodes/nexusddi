import { createContext, useContext, useEffect, useSyncExternalStore } from "react";
import type { Focus } from "../network/layout";
import type { Drug } from "../network/model";

export interface Stage {
  /** What the network beside the page is showing. */
  focus: Focus;
  show: (focus: Focus) => void;
  /** Whether the network covers the page. */
  expanded: boolean;
  setExpanded: (expanded: boolean) => void;
}

export const WHOLE_NETWORK: Focus = { kind: "all" };

export const StageContext = createContext<Stage>({
  focus: WHOLE_NETWORK,
  show: () => {},
  expanded: false,
  setExpanded: () => {},
});

export const useStage = () => useContext(StageContext);

/** Points the network at what a page is about. Memoize `focus`. */
export function useStageFocus(focus: Focus) {
  const { show } = useStage();
  useEffect(() => show(focus), [show, focus]);
}

/* The drug someone points at on the page, so the network can lift it. */
let pointed: Drug | null = null;
const pointListeners = new Set<() => void>();

export function pointAt(drug: Drug | null) {
  if (drug === pointed) return;
  pointed = drug;
  for (const listener of pointListeners) listener();
}

function subscribePointed(listener: () => void) {
  pointListeners.add(listener);
  return () => pointListeners.delete(listener);
}

export const usePointed = () => useSyncExternalStore(subscribePointed, () => pointed);

/** Spread onto anything that stands for a drug: hovering or focusing it lifts the drug in the network. */
export const pointsAt = (drug: Drug) => ({
  onPointerEnter: () => pointAt(drug),
  onPointerLeave: () => pointAt(null),
  onFocus: () => pointAt(drug),
  onBlur: () => pointAt(null),
});
