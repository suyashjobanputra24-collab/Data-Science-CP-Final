import { useEffect, useState } from 'react';
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, Legend } from 'recharts';
import { Flame, AlertCircle } from 'lucide-react';
import { api } from '../api/client';

interface KitchenResponse {
  outlets: Array<{
    outlet_id: number;
    outlet_code: string;
    outlet_name: string;
    hourly_capacity: number;
    active_orders_count: number;
    predicted_incoming_next_hr: number;
    current_utilization_pct: number;
    projected_utilization_pct: number;
    avg_prep_time_min: number;
    p90_prep_time_min: number;
    overload_risk: string;
    bottlenecks: string[];
    alert_message: string;
  }>;
  prep_trends: Array<{ hour: string; avg_prep_min: number; predicted_prep_min: number; order_volume: number }>;
  prep_model_summary: {
    best_model: string;
    note: string;
  };
}

export function KitchenPage() {
  const [data, setData] = useState<KitchenResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.get<KitchenResponse>('/kitchen-intelligence').then(setData).finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading kitchen capacity intelligence...</div>;
  if (!data) return null;

  return (
    <div className="space-y-6">
      {/* Outlet Capacity Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {data.outlets.map((o) => {
          const barColor =
            o.overload_risk === 'CRITICAL'
              ? 'bg-rose-500'
              : o.overload_risk === 'HIGH'
              ? 'bg-amber-500'
              : o.overload_risk === 'MODERATE'
              ? 'bg-blue-500'
              : 'bg-emerald-500';

          return (
            <div key={o.outlet_code} className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-3">
              <div className="flex items-start justify-between">
                <div>
                  <div className="text-xs font-mono text-slate-400">{o.outlet_code}</div>
                  <h3 className="text-sm font-semibold text-white">{o.outlet_name}</h3>
                </div>
                <span className={`rounded px-2 py-0.5 text-[11px] font-mono ${
                  o.overload_risk === 'CRITICAL' ? 'bg-rose-500/20 text-rose-300' :
                  o.overload_risk === 'HIGH' ? 'bg-amber-500/20 text-amber-300' :
                  'bg-emerald-500/20 text-emerald-300'
                }`}>
                  {o.overload_risk} LOAD
                </span>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-400">Projected Capacity Utilization</span>
                  <span className="font-mono text-white">{o.projected_utilization_pct}% ({o.predicted_incoming_next_hr} / {o.hourly_capacity} per hr)</span>
                </div>
                <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                  <div className={`h-full ${barColor}`} style={{ width: `${Math.min(100, o.projected_utilization_pct)}%` }} />
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2 text-xs pt-1">
                <div className="rounded bg-slate-900/70 p-2">
                  <div className="text-[11px] text-slate-400">Active Tickets</div>
                  <div className="font-mono font-semibold text-white">{o.active_orders_count}</div>
                </div>
                <div className="rounded bg-slate-900/70 p-2">
                  <div className="text-[11px] text-slate-400">Mean Prep</div>
                  <div className="font-mono font-semibold text-white">{o.avg_prep_time_min}m</div>
                </div>
                <div className="rounded bg-slate-900/70 p-2">
                  <div className="text-[11px] text-slate-400">P90 Prep</div>
                  <div className="font-mono font-semibold text-amber-300">{o.p90_prep_time_min}m</div>
                </div>
              </div>

              <div className="text-xs text-slate-300 bg-slate-900/50 border border-slate-800 rounded-lg p-2.5 flex items-start gap-2">
                <AlertCircle className="h-4 w-4 text-blue-400 shrink-0 mt-0.5" />
                <span>{o.alert_message}</span>
              </div>

              {o.bottlenecks.length > 0 && (
                <ul className="text-[11px] text-amber-300 list-disc list-inside space-y-0.5">
                  {o.bottlenecks.map((b, i) => <li key={i}>{b}</li>)}
                </ul>
              )}
            </div>
          );
        })}
      </div>

      {/* Prep Time Trends */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Flame className="h-4 w-4 text-violet-400" />
              Hourly Kitchen Preparation Time Trend (Actual vs Model Predicted)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">{data.prep_model_summary.note}</p>
          </div>
          <span className="text-xs font-mono text-violet-300">{data.prep_model_summary.best_model}</span>
        </div>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.prep_trends}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="hour" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={['auto', 'auto']} unit="m" />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Line type="monotone" dataKey="avg_prep_min" name="Observed Mean Prep (min)" stroke="#3b82f6" strokeWidth={2} />
              <Line type="monotone" dataKey="predicted_prep_min" name="Predicted Prep (min)" stroke="#a78bfa" strokeWidth={2} strokeDasharray="4 4" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
