import { useEffect, type ComponentType } from "react";
import { SiteFooter } from "./components/SiteFooter";
import { SiteHeader } from "./components/SiteHeader";
import { AboutPage } from "./pages/About";
import { ClassifierPage } from "./pages/Classifier";
import { LandingPage } from "./pages/Landing";
import { NotFoundPage } from "./pages/NotFound";
import { ResultsPage } from "./pages/Results";
import { RouterProvider, useRouter } from "./router";

const ROUTES: Record<string, { title: string; page: ComponentType }> = {
  "/": { title: "Brain MRI Classifier", page: LandingPage },
  "/classifier": { title: "Classifier · Brain MRI Classifier", page: ClassifierPage },
  "/results": { title: "Results · Brain MRI Classifier", page: ResultsPage },
  "/about": { title: "About · Brain MRI Classifier", page: AboutPage },
};

function Shell() {
  const { path } = useRouter();
  const normalised = path.length > 1 ? path.replace(/\/+$/, "") : path;
  const route = ROUTES[normalised];
  const Page = route?.page ?? NotFoundPage;

  useEffect(() => {
    document.title = route?.title ?? "Page not found · Brain MRI Classifier";
  }, [route]);

  return (
    <>
      <a className="skip-link" href="#main">Skip to content</a>
      <SiteHeader overlay={normalised === "/"} />
      <Page key={normalised} />
      <SiteFooter />
    </>
  );
}

export function App() {
  return (
    <RouterProvider>
      <Shell />
    </RouterProvider>
  );
}
