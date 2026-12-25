import { useMemo, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import type { Focus } from "../network/layout";
import { StageContext, WHOLE_NETWORK } from "../state/stage";
import { Disclaimer } from "./Disclaimer";
import { HomeIcon, Mark, ModelIcon, NetworkIcon, PairIcon, RegimenIcon } from "./icons";
import { NetworkStage } from "./NetworkStage";

const NAV_ITEMS = [
  { to: "/", label: "Home", Icon: HomeIcon },
  { to: "/interactions", label: "Pair", Icon: PairIcon },
  { to: "/polypharmacy", label: "Regimen", Icon: RegimenIcon },
  { to: "/graph", label: "Network", Icon: NetworkIcon },
  { to: "/evaluation", label: "Model", Icon: ModelIcon },
];

export function Layout() {
  const [focus, show] = useState<Focus>(WHOLE_NETWORK);
  const [expanded, setExpanded] = useState(false);
  const stage = useMemo(() => ({ focus, show, expanded, setExpanded }), [focus, expanded]);

  // The model page is about charts, so it gets the whole sheet.
  const wide = useLocation().pathname === "/evaluation";
  const view = wide ? "wide" : expanded ? "expanded" : "split";

  return (
    <StageContext value={stage}>
      <div className="shell">
        <a className="skip-link" href="#desk">
          Skip to the page
        </a>
        <header className="rail">
          <NavLink to="/" className="rail__brand">
            <Mark />
            NexusDDI
          </NavLink>
          <nav aria-label="Main">
            <ul className="rail__items">
              {NAV_ITEMS.map(({ to, label, Icon }) => (
                <li key={to}>
                  <NavLink
                    to={to}
                    end={to === "/"}
                    className="rail__link"
                    onClick={() => setExpanded(false)}
                  >
                    <Icon />
                    {label}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
        </header>

        <div className="sheet" data-view={view}>
          <main className="desk" id="desk" tabIndex={-1} inert={view === "expanded"}>
            <div className="desk__content">
              <Outlet />
            </div>
            <footer className="desk__footer">
              <Disclaimer />
            </footer>
          </main>
          <NetworkStage active={!wide} />
        </div>
      </div>
    </StageContext>
  );
}
