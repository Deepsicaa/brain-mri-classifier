import { Link } from "../router";

export function SiteFooter() {
  return (
    <footer className="site-footer">
      <div className="container site-footer-inner">
        <p>
          Educational image classifier. Outputs are limited to four dataset labels and are not for diagnosis. Data:
          Brain Tumor MRI Dataset by Masoud Nickparvar (Kaggle, CC BY 4.0).
        </p>
        <nav aria-label="Footer">
          <Link to="/classifier" className="text-link">Classifier</Link>
          <Link to="/results" className="text-link">Results</Link>
          <Link to="/about" className="text-link">About</Link>
        </nav>
      </div>
    </footer>
  );
}
