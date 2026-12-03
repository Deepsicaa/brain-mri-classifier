import { useEffect, useRef, useState } from "react";
import { Link, useRouter } from "../router";

const NAV = [
  { to: "/classifier", label: "Classifier" },
  { to: "/results", label: "Results" },
  { to: "/about", label: "About" },
];

/** The one header used on every route. */
export function SiteHeader({ overlay = false }: { overlay?: boolean }) {
  const { path } = useRouter();
  const [open, setOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => setOpen(false), [path]);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        buttonRef.current?.focus();
      }
    };
    const onClick = (e: MouseEvent) => {
      if (!menuRef.current?.contains(e.target as Node) && !buttonRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onClick);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onClick);
    };
  }, [open]);

  return (
    <header className={`site-header${overlay ? " is-overlay" : ""}`}>
      <div className="container site-header-inner">
        <Link to="/" className="brand">Brain MRI Classifier</Link>
        <nav aria-label="Main" className="site-nav">
          <ul>
            {NAV.map((n) => (
              <li key={n.to}>
                <Link to={n.to} className="nav-link" aria-current={path === n.to ? "page" : undefined}>{n.label}</Link>
              </li>
            ))}
          </ul>
        </nav>
        <div className="site-header-actions">
          {path !== "/classifier" && (
            <Link to="/classifier" className="btn btn-primary btn-sm">Open demo</Link>
          )}
          <button
            ref={buttonRef}
            type="button"
            className="btn btn-ghost btn-sm menu-button"
            aria-expanded={open}
            aria-controls="site-menu"
            onClick={() => setOpen((o) => !o)}
          >
            Menu
          </button>
        </div>
      </div>
      {open && (
        <div ref={menuRef} id="site-menu" className="mobile-menu container">
          <ul>
            {[{ to: "/", label: "Home" }, ...NAV].map((n) => (
              <li key={n.to}>
                <Link to={n.to} aria-current={path === n.to ? "page" : undefined}>{n.label}</Link>
              </li>
            ))}
          </ul>
        </div>
      )}
    </header>
  );
}
