import { useEffect, useState } from 'react';
import { api, getToken, setToken } from './api/client';
import type { AuthUser, EnvMode, NavSection } from './types/foodops';
import { LoginView } from './components/LoginView';
import { Layout } from './components/Layout';
import { OrderDetailDrawer } from './components/OrderDetailDrawer';
import { OverviewPage } from './pages/OverviewPage';
import { OrdersPage } from './pages/OrdersPage';
import { LiveOpsPage } from './pages/LiveOpsPage';
import { PredictionsPage } from './pages/PredictionsPage';
import { RiskInterventionsPage } from './pages/RiskInterventionsPage';
import { ForecastingPage } from './pages/ForecastingPage';
import { KitchenPage } from './pages/KitchenPage';
import { NetworkPage } from './pages/NetworkPage';
import { CustomersPage } from './pages/CustomersPage';
import { OutletsPage } from './pages/OutletsPage';
import { SimulatorPage } from './pages/SimulatorPage';
import { AssistantPage } from './pages/AssistantPage';
import { ReportsPage } from './pages/ReportsPage';
import { IntegrationsPage } from './pages/IntegrationsPage';
import { SettingsPage } from './pages/SettingsPage';

export function App() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [envMode, setEnvMode] = useState<EnvMode>('KITCHEN');
  const [section, setSection] = useState<NavSection>('overview');
  const [selectedOrderId, setSelectedOrderId] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    const handleUnauth = () => setUser(null);
    window.addEventListener('foodops-unauthorized', handleUnauth);

    const token = getToken();
    if (!token) {
      setCheckingAuth(false);
    } else {
      api
        .get<AuthUser>('/auth/me')
        .then((u) => {
          setUser(u);
          if (u.environment_mode === 'ENTERPRISE') setEnvMode('ENTERPRISE');
        })
        .catch(() => setToken(null))
        .finally(() => setCheckingAuth(false));
    }

    return () => window.removeEventListener('foodops-unauthorized', handleUnauth);
  }, []);

  if (checkingAuth) {
    return (
      <div className="min-h-screen bg-[#080d1a] flex items-center justify-center text-sm text-slate-400">
        Initializing FoodOps AI Workspace...
      </div>
    );
  }

  if (!user) {
    return (
      <LoginView
        onAuthenticated={(u) => {
          setUser(u);
          setEnvMode(u.environment_mode === 'ENTERPRISE' ? 'ENTERPRISE' : 'KITCHEN');
          setSection('overview');
        }}
      />
    );
  }

  return (
    <>
      <Layout
        user={user}
        envMode={envMode}
        onChangeEnvMode={setEnvMode}
        activeSection={section}
        onSelectSection={setSection}
        onLogout={() => {
          setToken(null);
          setUser(null);
        }}
      >
        {section === 'overview' && <OverviewPage key={refreshTick} envMode={envMode} onInspectOrder={setSelectedOrderId} />}
        {section === 'orders' && <OrdersPage key={refreshTick} onInspectOrder={setSelectedOrderId} />}
        {section === 'live' && <LiveOpsPage key={refreshTick} onInspectOrder={setSelectedOrderId} />}
        {section === 'predictions' && <PredictionsPage />}
        {section === 'risk' && <RiskInterventionsPage key={refreshTick} onInspectOrder={setSelectedOrderId} />}
        {section === 'forecasting' && <ForecastingPage />}
        {section === 'kitchen' && <KitchenPage />}
        {section === 'network' && <NetworkPage />}
        {section === 'customers' && <CustomersPage />}
        {section === 'outlets' && <OutletsPage />}
        {section === 'simulator' && <SimulatorPage />}
        {section === 'assistant' && <AssistantPage />}
        {section === 'reports' && <ReportsPage />}
        {section === 'integrations' && <IntegrationsPage />}
        {section === 'settings' && <SettingsPage />}
      </Layout>

      <OrderDetailDrawer
        orderId={selectedOrderId}
        onClose={() => setSelectedOrderId(null)}
        onUpdated={() => setRefreshTick((t) => t + 1)}
      />
    </>
  );
}

export default App;
