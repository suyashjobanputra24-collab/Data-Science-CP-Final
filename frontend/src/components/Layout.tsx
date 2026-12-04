import React, { useState } from 'react';
import {
  LayoutDashboard,
  ClipboardList,
  Activity,
  BrainCircuit,
  AlertTriangle,
  TrendingUp,
  Flame,
  MapPin,
  Users,
  Store,
  Sliders,
  MessageSquare,
  FileBarChart2,
  Plug,
  Settings,
  LogOut,
  Menu,
  X,
  ChefHat,
  Building2,
} from 'lucide-react';
import type { AuthUser, EnvMode, NavSection } from '../types/foodops';

interface Props {
  user: AuthUser;
  envMode: EnvMode;
  onChangeEnvMode: (mode: EnvMode) => void;
  activeSection: NavSection;
  onSelectSection: (s: NavSection) => void;
  onLogout: () => void;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: React.ComponentType<{ className?: string }>; group: string }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, group: 'Core' },
  { id: 'orders', label: 'Order Intelligence', icon: ClipboardList, group: 'Core' },
  { id: 'live', label: 'Live Operations', icon: Activity, group: 'Core' },
  { id: 'predictions', label: 'AI Predictions', icon: BrainCircuit, group: 'Intelligence' },
  { id: 'risk', label: 'Risk & Interventions', icon: AlertTriangle, group: 'Intelligence' },
  { id: 'forecasting', label: 'Demand Forecasting', icon: TrendingUp, group: 'Intelligence' },
  { id: 'kitchen', label: 'Kitchen Intelligence', icon: Flame, group: 'Operations' },
  { id: 'network', label: 'Delivery Network', icon: MapPin, group: 'Operations' },
  { id: 'customers', label: 'Customer Intelligence', icon: Users, group: 'Operations' },
  { id: 'outlets', label: 'Outlet Performance', icon: Store, group: 'Operations' },
  { id: 'simulator', label: 'What-if Simulator', icon: Sliders, group: 'Decision Lab' },
  { id: 'assistant', label: 'AI Business Assistant', icon: MessageSquare, group: 'Decision Lab' },
  { id: 'reports', label: 'Reports & Analytics', icon: FileBarChart2, group: 'Platform' },
  { id: 'integrations', label: 'Integrations', icon: Plug, group: 'Platform' },
  { id: 'settings', label: 'Settings', icon: Settings, group: 'Platform' },
];

export function Layout({
  user,
  envMode,
  onChangeEnvMode,
  activeSection,
  onSelectSection,
  onLogout,
  children,
}: Props) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const currentNav = NAV_ITEMS.find((i) => i.id === activeSection);

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[#0b1120] border-r border-slate-800/80">
      <div className="flex items-center justify-between px-4 py-4 border-b border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-blue-600 to-violet-600 flex items-center justify-center text-xs font-bold text-white">
            FO
          </div>
          <div>
            <div className="text-sm font-bold tracking-wide text-white">FOODOPS AI</div>
            <div className="text-[11px] text-slate-400 truncate max-w-[140px]">{user.organization_name}</div>
          </div>
        </div>
        <button onClick={() => setMobileOpen(false)} className="lg:hidden text-slate-400 hover:text-white">
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-2.5 py-3 space-y-0.5">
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
              className={`w-full flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                active
                  ? 'bg-blue-600/15 text-blue-300 border border-blue-500/30'
                  : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200 border border-transparent'
              }`}
            >
              <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-blue-400' : 'text-slate-500'}`} />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-slate-800/80 p-3 space-y-2.5">
        <div className="rounded-lg bg-slate-900/80 border border-slate-800 px-3 py-2">
          <div className="text-xs font-medium text-white truncate">{user.full_name}</div>
          <div className="flex items-center justify-between mt-1">
            <span className="text-[11px] font-mono text-violet-300 uppercase">{user.role}</span>
            <span className="text-[10px] text-slate-500">Org #{user.organization_id}</span>
          </div>
        </div>
        <button
          onClick={onLogout}
          className="w-full flex items-center justify-center gap-2 rounded-lg border border-slate-800 bg-slate-900/50 hover:bg-slate-800 px-3 py-1.5 text-xs text-slate-300 transition"
        >
          <LogOut className="h-3.5 w-3.5" />
          Sign Out
        </button>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#080d1a] text-slate-100 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-60 shrink-0 sticky top-0 h-screen">{sidebarContent}</aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="w-64 h-full">{sidebarContent}</div>
          <div className="flex-1 bg-black/60" onClick={() => setMobileOpen(false)} />
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#0b1120]/95 backdrop-blur px-4 lg:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden rounded-lg border border-slate-800 p-1.5 text-slate-300 hover:text-white"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h1 className="text-base font-semibold text-white">{currentNav?.label}</h1>
              <p className="text-xs text-slate-400">
                {envMode === 'KITCHEN'
                  ? 'FoodOps Kitchen Workspace — Prep throughput, capacity & outlet reliability'
                  : 'FoodOps Enterprise Workspace — Network-wide ETA, fleet & zone SLA risk'}
              </p>
            </div>
          </div>

          {/* Operating Environment Switcher */}
          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/90 p-1">
            <button
              onClick={() => onChangeEnvMode('KITCHEN')}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                envMode === 'KITCHEN'
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <ChefHat className="h-3.5 w-3.5" />
              FoodOps Kitchen
            </button>
            <button
              onClick={() => onChangeEnvMode('ENTERPRISE')}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                envMode === 'ENTERPRISE'
                  ? 'bg-violet-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Building2 className="h-3.5 w-3.5" />
              FoodOps Enterprise
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-[1600px] w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
