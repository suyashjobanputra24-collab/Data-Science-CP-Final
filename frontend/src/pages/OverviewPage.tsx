import { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { Package, Clock, AlertTriangle, Flame, ShieldCheck, Ban } from 'lucide-react';
import { api } from '../api/client';
import type { EnvMode } from '../types/foodops';
import { PrototypeBanner, RiskBadge } from '../components/RiskBadge';

interface OverviewResponse {
  data_disclosure: string;
  kpis: {
    total_orders: number;
    avg_delivery_min: number;
    avg_prep_min: number;
    predicted_delays_count: number;
    predicted_delays_pct: number;
    dissatisfaction_risk_count: number;
    dissatisfaction_risk_pct: number;
    critical_risk_count: number;
    anomaly_count: number;
    kitchen_capacity_utilization_pct: number;
    cancellation_rate_pct: number;
    cancellation_note: string;
  };
  hourly_trend: Array<{
    hour: string;
    orders: number;
    avg_delivery_min: number;
    avg_prep_min: number;
    avg_risk_score: number;
  }>;
  outlet_performance: Array<{
    outlet_id: number;
    code: string;
    name: string;
    zone_name: string;
    city: string;
    hourly_capacity: number;
    total_orders: number;
    avg_delivery_min: number;
    avg_prep_min: number;
    avg_rating: number | null;
    sla_breach_pct: number;
    critical_orders: number;
  }>;
  high_priority_alerts: Array<{
    order_id: string;
    outlet_name: string;
    priority_risk_score: number;
    risk_category: string;
    predicted_delivery_min: number;
    traffic: string;
    weather: string;
    recommended_action: string;
    intervention_status: string;
  }>;
  model_health: {
    conformal_coverage_pct: number;
    conformal_margin_min: number;
    queue_pr_auc: number;
  };
}

export function OverviewPage({
  envMode,
  onInspectOrder,
}: {
  envMode: EnvMode;
  onInspectOrder: (orderId: string) => void;
}) {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    setLoading(true);
    api
      .get<OverviewResponse>('/overview')
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load overview'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading executive intelligence...</div>;
  if (error) return <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">{error}</div>;
  if (!data) return null;

  const k = data.kpis;
  const cards = [
    { label: 'Total Tenant Orders', value: k.total_orders.toLocaleString(), sub: `Anomalies: ${k.anomaly_count} flagged`, icon: Package, color: 'text-blue-400' },
    { label: 'Avg Delivery Time', value: `${k.avg_delivery_min} min`, sub: `90% Conformal: ${data.model_health.conformal_coverage_pct}% (±${data.model_health.conformal_margin_min}m)`, icon: Clock, color: 'text-emerald-400' },
    { label: 'Predicted SLA Delays', value: `${k.predicted_delays_pct}%`, sub: `${k.predicted_delays_count.toLocaleString()} orders > 40m SLA`, icon: AlertTriangle, color: 'text-amber-400' },
    { label: 'Dissatisfaction Risk', value: `${k.dissatisfaction_risk_pct}%`, sub: `${k.dissatisfaction_risk_count.toLocaleString()} orders >= 35% risk`, icon: ShieldCheck, color: 'text-rose-400' },
    { label: 'Avg Preparation Time', value: `${k.avg_prep_min} min`, sub: `Peak Kitchen Util: ${k.kitchen_capacity_utilization_pct}%`, icon: Flame, color: 'text-violet-400' },
    { label: 'Cancellation Rate', value: `${k.cancellation_rate_pct}%`, sub: k.cancellation_note, icon: Ban, color: 'text-slate-400' },
  ];

  return (
    <div className="space-y-6">
      <PrototypeBanner
        message={`${data.data_disclosure} Active workspace: ${
          envMode === 'KITCHEN' ? 'FoodOps Kitchen (Outlet & Prep Focus)' : 'FoodOps Enterprise (Network & SLA Focus)'
        }.`}
      />

      {/* KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
        {cards.map((c) => {
          const Icon = c.icon;
          return (
            <div key={c.label} className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-400">{c.label}</span>
                <Icon className={`h-4 w-4 ${c.color}`} />
              </div>
              <div className="text-2xl font-bold font-mono text-white mt-2">{c.value}</div>
              <div className="text-xs text-slate-400 mt-1">{c.sub}</div>
            </div>
          );
        })}
      </div>

      {/* Charts & High Priority Alerts */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        <div className="xl:col-span-2 rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-white">Hourly Delivery Duration &amp; Prep Trend</h2>
              <p className="text-xs text-slate-400">24-hour operational profile computed from tenant order records</p>
            </div>
            <span className="text-xs font-mono text-blue-300 bg-blue-500/10 border border-blue-500/20 px-2.5 py-1 rounded">
              Queue PR-AUC: {data.model_health.queue_pr_auc}
            </span>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.hourly_trend}>
                <defs>
                  <linearGradient id="delivGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="prepGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="hour" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} unit="m" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                <Area type="monotone" dataKey="avg_delivery_min" name="Avg Delivery (min)" stroke="#3b82f6" fill="url(#delivGrad)" strokeWidth={2} />
                <Area type="monotone" dataKey="avg_prep_min" name="Avg Prep (min)" stroke="#8b5cf6" fill="url(#prepGrad)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* High Priority Alerts */}
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-white">High-Priority Alerts</h2>
            <span className="text-xs font-mono text-rose-300">{k.critical_risk_count} Critical</span>
          </div>
          <div className="space-y-2.5 flex-1 overflow-y-auto">
            {data.high_priority_alerts.map((a) => (
              <button
                key={a.order_id}
                onClick={() => onInspectOrder(a.order_id)}
                className="w-full text-left rounded-lg border border-slate-800 bg-slate-900/70 hover:border-blue-500/50 p-3 transition"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono font-semibold text-white">{a.order_id}</span>
                  <RiskBadge category={a.risk_category} score={a.priority_risk_score} />
                </div>
                <div className="text-[11px] text-slate-400 mt-1">
                  {a.outlet_name} · ETA {a.predicted_delivery_min}m · {a.traffic} / {a.weather}
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Outlet Performance Table */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h2 className="text-sm font-semibold text-white mb-3">Outlet Performance Summary</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400 uppercase font-mono text-[11px]">
              <tr>
                <th className="py-2.5 pr-4">Outlet</th>
                <th className="py-2.5 pr-4">Zone / City</th>
                <th className="py-2.5 pr-4">Orders</th>
                <th className="py-2.5 pr-4">Avg Prep</th>
                <th className="py-2.5 pr-4">Avg Delivery</th>
                <th className="py-2.5 pr-4">SLA Breach %</th>
                <th className="py-2.5 pr-4">Critical Queue</th>
                <th className="py-2.5">Avg Rating</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.outlet_performance.map((o) => (
                <tr key={o.outlet_id} className="hover:bg-slate-900/60">
                  <td className="py-2.5 pr-4 font-medium text-white">{o.name}</td>
                  <td className="py-2.5 pr-4 text-slate-400">{o.zone_name}, {o.city}</td>
                  <td className="py-2.5 pr-4 font-mono">{o.total_orders.toLocaleString()}</td>
                  <td className="py-2.5 pr-4 font-mono">{o.avg_prep_min}m</td>
                  <td className="py-2.5 pr-4 font-mono">{o.avg_delivery_min}m</td>
                  <td className="py-2.5 pr-4 font-mono text-amber-300">{o.sla_breach_pct}%</td>
                  <td className="py-2.5 pr-4 font-mono text-rose-300">{o.critical_orders}</td>
                  <td className="py-2.5 font-mono text-emerald-300">{o.avg_rating ? `${o.avg_rating} ★` : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
