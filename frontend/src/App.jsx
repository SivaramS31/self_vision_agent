import React, { useCallback, useEffect, useState } from 'react';
import { visionApi } from './api/client';
import Sidebar from './components/Sidebar';
import { ToastProvider } from './components/Toast';
import OverviewPage from './pages/OverviewPage';
import ClassificationPage from './pages/ClassificationPage';
import DriftMonitoringPage from './pages/DriftMonitoringPage';
import ActiveLearningPage from './pages/ActiveLearningPage';
import RetrainingPage from './pages/RetrainingPage';
import EvaluationPage from './pages/EvaluationPage';
import ModelsPage from './pages/ModelsPage';
import ResearchPage from './pages/ResearchPage';

function DashboardShell() {
  const [activePage, setActivePage] = useState('overview');
  const [health, setHealth] = useState(null);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await visionApi.health();
      setHealth(h);
    } catch {
      // backend might be starting up
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    const timer = setInterval(refreshHealth, 10000);
    return () => clearInterval(timer);
  }, [refreshHealth]);

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return <OverviewPage onNavigate={setActivePage} onRefreshHealth={refreshHealth} />;
      case 'classification':
        return <ClassificationPage />;
      case 'drift':
        return <DriftMonitoringPage />;
      case 'active-learning':
        return <ActiveLearningPage />;
      case 'retraining':
        return <RetrainingPage />;
      case 'evaluation':
        return <EvaluationPage />;
      case 'models':
        return <ModelsPage onRefreshHealth={refreshHealth} />;
      case 'research':
        return <ResearchPage />;
      default:
        return <OverviewPage onNavigate={setActivePage} onRefreshHealth={refreshHealth} />;
    }
  };

  return (
    <div className="min-h-screen flex bg-[#F4F6F9]">
      <Sidebar activePage={activePage} onSelect={setActivePage} health={health} />
      <main className="flex-1 ml-64 p-6 lg:p-8 max-w-[1440px]">
        {renderPage()}
      </main>
    </div>
  );
}

export default function App() {
  return (
    <ToastProvider>
      <DashboardShell />
    </ToastProvider>
  );
}
