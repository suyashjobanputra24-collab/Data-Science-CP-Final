import { useEffect, useState } from 'react';
import { Activity, ShieldAlert } from 'lucide-react';
import { api } from '../api/client';
import type { OrderRecord } from '../types/foodops';
import { RiskBadge } from '../components/RiskBadge';

interface LiveOpsResponse {
  active_orders: OrderRecord[];
  anomalies: OrderRecord[];
}

export function LiveOpsPage({ onInspectOrder }: { onInspectOrder: (orderId: string) => void }) {
  const [data, setData] = useState<LiveOpsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .get<LiveOpsResponse>('/live-operations')
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load live feed'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading live dispatch stream...</div>;
  if (error) return <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">{error}</div>;
  if (!data) return null;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
      {/* Active Orders Stream */}
      <div className="xl:col-span-2 rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-white">Active Dispatch &amp; Kitchen Queue</h2>
          </div>
          <span className="text-xs font-mono text-slate-400">{data.active_orders.length} active orders</span>
        </div>

        <div className="space-y-2.5 max-h-[640px] overflow-y-auto pr-1">
          {data.active_orders.map((o) => (
            <div
              key={o.order_id}
              onClick={() => onInspectOrder(o.order_id)}
              className="cursor-pointer rounded-lg border border-slate-800 bg-slate-900/60 hover:border-blue-500/50 p-3.5 transition"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <span className="font-mono text-xs font-bold text-white">{o.order_id}</span>
                  <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-blue-300">{o.order_status}</span>
                  <span className="text-xs text-slate-400">{o.outlet_name}</span>
                </div>
                <RiskBadge category={o.risk_category} score={o.priority_risk_score} />
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-2 text-[11px] text-slate-400">
                <div>Distance: <span className="text-slate-200 font-mono">{o.distance_km} km</span></div>
                <div>Prep: <span className="text-slate-200 font-mono">{o.preparation_time_min}m</span></div>
                <div>Pred ETA: <span className="text-white font-mono">{o.predicted_delivery_min}m</span></div>
                <div>Conditions: <span className="text-slate-200">{o.traffic} / {o.weather}</span></div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Isolation Forest Anomalies */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-rose-400" />
            <h2 className="text-sm font-semibold text-white">Isolation Forest Anomalies</h2>
          </div>
          <span className="text-xs font-mono text-rose-300">{data.anomalies.length} top outliers</span>
        </div>

        <div className="space-y-2.5 max-h-[640px] overflow-y-auto pr-1">
          {data.anomalies.map((o) => (
            <div
              key={o.order_id}
              onClick={() => onInspectOrder(o.order_id)}
              className="cursor-pointer rounded-lg border border-rose-500/20 bg-rose-950/15 hover:border-rose-500/50 p-3 transition"
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs font-semibold text-white">{o.order_id}</span>
                <span className="font-mono text-[11px] text-rose-300">Anomaly {o.anomaly_score}/100</span>
              </div>
              <div className="text-xs text-rose-200/90 mt-1">{o.anomaly_reason}</div>
              <div className="text-[11px] text-slate-400 mt-1">
                {o.outlet_name} · Actual {o.actual_delivery_min}m vs Est {o.estimated_delivery_min}m
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
