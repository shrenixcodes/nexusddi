import { NavLink, Outlet } from "react-router-dom";
import { Disclaimer } from "./Disclaimer";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard" },
  { to: "/interactions", label: "Interaction Analysis" },
  { to: "/polypharmacy", label: "Polypharmacy" },
  { to: "/graph", label: "Interaction Graph" },
  { to: "/evaluation", label: "Model Evaluation" },
];

export function Layout() {
  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="app-header__brand">
          <span className="app-header__title">NexusDDI</span>
          <span className="app-header__subtitle">Polypharmacy risk research prototype</span>
        </div>
        <nav className="app-nav" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) => `app-nav__link${isActive ? " app-nav__link--active" : ""}`}
              end={item.to === "/"}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </header>

      <main className="app-main">
        <Outlet />
      </main>

      <footer className="app-footer">
        <Disclaimer />
      </footer>
    </div>
  );
}
