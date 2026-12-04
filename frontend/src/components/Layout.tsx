import React, { useEffect, useState } from 'react';
import {
  LayoutDashboard,
  Database,
  Clock,
  ShieldAlert,
  Sliders,
  Menu,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { NavSection } from '../types/foodops';

interface Props {
  activeSection: NavSection;
  onSelectSection: (s: NavSection) => void;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'overview', label: 'Overview', subtitle: 'KPIs, model metrics & key insights', icon: LayoutDashboard },
  { id: 'data-analysis', label: 'Data Analysis', subtitle: 'Cleaning, EDA, distributions & correlations', icon: Database },
  { id: 'delivery-prediction', label: 'Delivery Time Prediction', subtitle: 'Regression ETA, 90% Conformal bounds & SHAP', icon: Clock },
  { id: 'satisfaction-analysis', label: 'Customer Satisfaction Analysis', subtitle: 'Classification risk, confusion matrix & queue', icon: ShieldAlert },
  { id: 'simulator', label: 'What-if Simulator', subtitle: 'Interactive model-based sensitivity check', icon: Sliders },
];

export function Layout({ activeSection, onSelectSection, children }: Props) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [counts, setCounts] = useState<{ raw: number; cleaned: number } | null>(null);
  const current = NAV_ITEMS.find((i) => i.id === activeSection) ?? NAV_ITEMS[0];

  useEffect(() => {
    api
      .get<{ raw_records: number; cleaned_records: number }>('/health')
      .then((r) => setCounts({ raw: r.raw_records, cleaned: r.cleaned_records }))
      .catch(() => {});
  }, []);

  const sidebar = (
    <div className="flex h-full flex-col bg-[#0b1120] border-r border-slate-800">
      <div className="px-4 py-5 border-b border-slate-800 flex items-center justify-between">
        <div>
          <div className="text-xs font-mono uppercase tracking-wider text-blue-400">Data Science Project</div>
          <div className="text-sm font-bold text-white leading-snug mt-1">
            Delivery Time &amp; Satisfaction Risk
          </div>
        </div>
        <button onClick={() => setMobileOpen(false)} className="lg:hidden text-slate-400 hover:text-white">
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 p-3 space-y-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = item.id === activeSection;
          return (
            <button
              key={item.id}
              onClick={() => {
                onSelectSection(item.id);
                setMobileOpen(false);
              }}
              className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-left text-xs font-medium transition ${
                active
                  ? 'bg-blue-600/20 text-blue-200 border border-blue-500/40'
                  : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-100 border border-transparent'
              }`}
            >
              <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-blue-400' : 'text-slate-500'}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="p-4 border-t border-slate-800 text-[11px] text-slate-400 space-y-1">
        <div className="font-medium text-slate-300">Synthetic Dataset (seed=42)</div>
        <div>
          {counts
            ? `${counts.raw.toLocaleString()} raw → ${counts.cleaned.toLocaleString()} cleaned`
            : 'Loading dataset counts...'}
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#080d1a] text-slate-100 flex">
      <aside className="hidden lg:block w-64 shrink-0 sticky top-0 h-screen">{sidebar}</aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="w-64 h-full">{sidebar}</div>
          <div className="flex-1 bg-black/60" onClick={() => setMobileOpen(false)} />
        </div>
      )}

      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-30 border-b border-slate-800 bg-[#0b1120]/95 backdrop-blur px-4 lg:px-6 py-3.5 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden rounded-lg border border-slate-800 p-1.5 text-slate-300 hover:text-white"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h1 className="text-base font-semibold text-white">{current.label}</h1>
              <p className="text-xs text-slate-400">{current.subtitle}</p>
            </div>
          </div>
          <span className="hidden sm:inline-flex items-center rounded-md border border-blue-500/30 bg-blue-500/10 px-2.5 py-1 text-[11px] font-mono text-blue-300">
            {counts ? `Synthetic Dataset · ${counts.cleaned.toLocaleString()} Cleaned Records` : 'Synthetic Dataset'}
          </span>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
