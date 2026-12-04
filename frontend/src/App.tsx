import { useState } from 'react';
import type { NavSection } from './types/foodops';
import { Layout } from './components/Layout';
import { OverviewPage } from './pages/OverviewPage';
import { DataAnalysisPage } from './pages/DataAnalysisPage';
import { DeliveryPredictionPage } from './pages/DeliveryPredictionPage';
import { SatisfactionAnalysisPage } from './pages/SatisfactionAnalysisPage';
import { SimulatorPage } from './pages/SimulatorPage';

export function App() {
  const [section, setSection] = useState<NavSection>('overview');

  return (
    <Layout activeSection={section} onSelectSection={setSection}>
      {section === 'overview' && <OverviewPage />}
      {section === 'data-analysis' && <DataAnalysisPage />}
      {section === 'delivery-prediction' && <DeliveryPredictionPage />}
      {section === 'satisfaction-analysis' && <SatisfactionAnalysisPage />}
      {section === 'simulator' && <SimulatorPage />}
    </Layout>
  );
}

export default App;
