import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { PrototypeBanner } from '../components/RiskBadge';

interface RetentionResponse {
  disclosure: string;
  summary: {
    total_customers: number;
    high_risk_customers: number;
    moderate_risk_customers: number;
    repeat_dissat_customers: number;
    frequent_delay_customers: number;
  };
  profiles: Array<{
    customer_id: string;
    total_orders: number;
    delayed_orders: number;
    delay_rate_pct: number;
    dissatisfied_orders: number;
    dissat_rate_pct: number;
    avg_rating: number | null;
    avg_delivery_min: number;
    total_spend: number;
    churn_risk_indicator: string;
    indicator_type: string;
  }>;
}

export function CustomersPage() {
  const [data, setData] = useState<RetentionResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState('ALL');

  useEffect(() => {
    api.get<RetentionResponse>('/customers/retention').then(setData).finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading customer retention indicators...</div>;
  if (!data) return null;

  const filtered = data.profiles.filter((p) => filter === 'ALL' || p.churn_risk_indicator === filter);

  return (
    <div className="space-y-5">
      <PrototypeBanner message={data.disclosure} />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Tracked Customer Cohort</div>
          <div className="text-2xl font-bold font-mono text-white mt-1">{data.summary.total_customers}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">High Churn-Risk Indicators</div>
          <div className="text-2xl font-bold font-mono text-rose-400 mt-1">{data.summary.high_risk_customers}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Repeat Dissatisfaction (&ge;2)</div>
          <div className="text-2xl font-bold font-mono text-amber-300 mt-1">{data.summary.repeat_dissat_customers}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Frequent Delay Exposure (&ge;50%)</div>
          <div className="text-2xl font-bold font-mono text-blue-300 mt-1">{data.summary.frequent_delay_customers}</div>
        </div>
      </div>

      <div className="flex gap-2">
        {['ALL', 'HIGH', 'MODERATE', 'LOW'].map((f) => (
          <button
            key={f}
            onClick={() => setFilter(f)}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium border ${
              filter === f ? 'bg-blue-600/20 border-blue-500/50 text-blue-200' : 'bg-[#0f172a] border-slate-800 text-slate-400'
            }`}
          >
            {f}
          </button>
        ))}
      </div>

      <div className="rounded-xl border border-slate-800 bg-[#0f172a] overflow-x-auto">
        <table className="w-full text-left text-xs font-mono">
          <thead className="bg-slate-900 border-b border-slate-800 text-slate-400">
            <tr>
              <th className="px-4 py-3">Customer ID</th>
              <th className="px-4 py-3">Orders</th>
              <th className="px-4 py-3">Delay Rate</th>
              <th className="px-4 py-3">Dissat Orders</th>
              <th className="px-4 py-3">Avg Rating</th>
              <th className="px-4 py-3">Total Spend</th>
              <th className="px-4 py-3">Descriptive Indicator</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {filtered.map((p) => (
              <tr key={p.customer_id} className="hover:bg-slate-900/60">
                <td className="px-4 py-2.5 text-white">{p.customer_id}</td>
                <td className="px-4 py-2.5">{p.total_orders}</td>
                <td className="px-4 py-2.5 text-amber-300">{p.delay_rate_pct}% ({p.delayed_orders})</td>
                <td className="px-4 py-2.5 text-rose-300">{p.dissatisfied_orders}</td>
                <td className="px-4 py-2.5">{p.avg_rating ? `${p.avg_rating} ★` : '—'}</td>
                <td className="px-4 py-2.5">₹{p.total_spend.toLocaleString()}</td>
                <td className="px-4 py-2.5">
                  <span className={`px-2 py-0.5 rounded text-[11px] ${
                    p.churn_risk_indicator === 'HIGH' ? 'bg-rose-500/20 text-rose-300' :
                    p.churn_risk_indicator === 'MODERATE' ? 'bg-amber-500/20 text-amber-300' :
                    'bg-emerald-500/20 text-emerald-300'
                  }`}>
                    {p.churn_risk_indicator} RISK
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
