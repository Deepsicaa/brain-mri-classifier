import { Link } from "../router";
import "./pages.css";

export function NotFoundPage() {
  return (
    <main id="main" className="page">
      <div className="container">
        <header className="page-head">
          <p className="eyebrow">404</p>
          <h1 className="h1">Page not found.</h1>
          <p className="lede">That address isn’t part of this site.</p>
          <div style={{ display: "flex", gap: 16, marginTop: 32, flexWrap: "wrap" }}>
            <Link to="/classifier" className="btn btn-primary">Try the classifier</Link>
            <Link to="/" className="btn btn-secondary">Go home</Link>
          </div>
        </header>
      </div>
    </main>
  );
}
