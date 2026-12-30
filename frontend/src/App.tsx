import { Route, BrowserRouter, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/DashboardPage";
import { GraphVisualizationPage } from "./pages/GraphVisualizationPage";
import { InteractionAnalysisPage } from "./pages/InteractionAnalysisPage";
import { ModelEvaluationPage } from "./pages/ModelEvaluationPage";
import { PolypharmacyAnalysisPage } from "./pages/PolypharmacyAnalysisPage";
import { NetworkProvider } from "./state/NetworkProvider";
import { VariantProvider } from "./state/VariantProvider";

export default function App() {
  return (
    <NetworkProvider>
      <VariantProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/" element={<Layout />}>
              <Route index element={<DashboardPage />} />
              <Route path="interactions" element={<InteractionAnalysisPage />} />
              <Route path="polypharmacy" element={<PolypharmacyAnalysisPage />} />
              <Route path="graph" element={<GraphVisualizationPage />} />
              <Route path="evaluation" element={<ModelEvaluationPage />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </VariantProvider>
    </NetworkProvider>
  );
}
