import { createContext, useContext, useEffect } from "react";
import type { Focus } from "../network/layout";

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
