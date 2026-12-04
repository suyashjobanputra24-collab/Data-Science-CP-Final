import { useEffect, useState } from 'react';
import { Search, ChevronLeft, ChevronRight } from 'lucide-react';
import { api } from '../api/client';
import type { OrderRecord } from '../types/foodops';
import { RiskBadge } from '../components/RiskBadge';

interface OrdersResponse {
  total: number;
  limit: number;
  offset: number;
  orders: OrderRecord[];
}

export function OrdersPage({ onInspectOrder }: { onInspectOrder: (orderId: string) => void }) {
  const [search, setSearch] = useState('');
  const [riskFilter, setRiskFilter] = useState('ALL');
  const [statusFilter, setStatusFilter] = useState('ALL');
  const [anomaliesOnly, setAnomaliesOnly] = useState(false);
  const [offset, setOffset] = useState(0);
  const limit = 30;

  const [data, setData] = useState<OrdersResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    const t = setTimeout(() => {
      setLoading(true);
      const params = new URLSearchParams({
        search,
        risk_category: riskFilter,
        status_filter: statusFilter,
        anomalies_only: String(anomaliesOnly),
        limit: String(limit),
        offset: String(offset),
      });
      api
        .get<OrdersResponse>(`/orders?${params.toString()}`)
        .then(setData)
        .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load orders'))
        .finally(() => setLoading(false));
    }, 180);
    return () => clearTimeout(t);
  }, [search, riskFilter, statusFilter, anomaliesOnly, offset]);

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            value={search}
            onChange={(e) => { setSearch(e.target.value); setOffset(0); }}
            placeholder="Search Order ID, outlet, zone, traffic, weather..."
            className="w-full rounded-lg border border-slate-700 bg-slate-900 pl-9 pr-3 py-2 text-xs text-white focus:border-blue-500 focus:outline-none"
          />
        </div>

        <select
          value={riskFilter}
          onChange={(e) => { setRiskFilter(e.target.value); setOffset(0); }}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
        >
          <option value="ALL">All Risk Levels</option>
          <option value="CRITICAL">Critical (&ge;70)</option>
          <option value="HIGH">High (50–69)</option>
          <option value="MODERATE">Moderate (30–49)</option>
          <option value="LOW">Low (&lt;30)</option>
        </select>

        <select
          value={statusFilter}
          onChange={(e) => { setStatusFilter(e.target.value); setOffset(0); }}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
        >
          <option value="ALL">All Statuses</option>
          <option value="PREPARING">PREPARING</option>
          <option value="IN_TRANSIT">IN_TRANSIT</option>
          <option value="DELAYED">DELAYED</option>
          <option value="COMPLETED">COMPLETED</option>
        </select>

        <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={anomaliesOnly}
            onChange={(e) => { setAnomaliesOnly(e.target.checked); setOffset(0); }}
            className="rounded border-slate-700 bg-slate-900"
          />
          Anomalies Only
        </label>
      </div>

      {error && <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-300">{error}</div>}

      <div className="rounded-xl border border-slate-800 bg-[#0f172a] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/90 border-b border-slate-800 text-slate-400 uppercase font-mono text-[11px]">
              <tr>
                <th className="px-3.5 py-3">Order ID</th>
                <th className="px-3.5 py-3">Outlet / Zone</th>
                <th className="px-3.5 py-3">Status</th>
                <th className="px-3.5 py-3">Prep</th>
                <th className="px-3.5 py-3">Pred / Actual</th>
                <th className="px-3.5 py-3">90% Conformal</th>
                <th className="px-3.5 py-3">Delay %</th>
                <th className="px-3.5 py-3">Dissat %</th>
                <th className="px-3.5 py-3">Risk Score</th>
                <th className="px-3.5 py-3">Intervention</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {loading ? (
                <tr><td colSpan={10} className="px-4 py-8 text-center text-slate-400">Loading order intelligence...</td></tr>
              ) : data?.orders.length === 0 ? (
                <tr><td colSpan={10} className="px-4 py-8 text-center text-slate-400">No orders matched your filters.</td></tr>
              ) : (
                data?.orders.map((o) => (
                  <tr
                    key={o.order_id}
                    onClick={() => onInspectOrder(o.order_id)}
                    className="cursor-pointer hover:bg-slate-900/80 transition"
                  >
                    <td className="px-3.5 py-2.5 font-mono font-semibold text-blue-300">
                      {o.order_id}
                      {o.is_anomaly && <span className="ml-1.5 text-[10px] text-rose-400">[ANOMALY]</span>}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <div className="text-slate-200">{o.outlet_name}</div>
                      <div className="text-[11px] text-slate-500">{o.zone_name}</div>
                    </td>
                    <td className="px-3.5 py-2.5 font-mono text-[11px] text-slate-300">{o.order_status}</td>
                    <td className="px-3.5 py-2.5 font-mono">{o.preparation_time_min}m</td>
                    <td className="px-3.5 py-2.5 font-mono">
                      <span className="text-white">{o.predicted_delivery_min?.toFixed(1)}m</span>
                      <span className="text-slate-500"> / {o.actual_delivery_min ?? '—'}m</span>
                    </td>
                    <td className="px-3.5 py-2.5 font-mono text-cyan-300">
                      [{o.conformal_lower_min}, {o.conformal_upper_min}]m
                    </td>
                    <td className="px-3.5 py-2.5 font-mono">{((o.delay_probability ?? 0) * 100).toFixed(0)}%</td>
                    <td className="px-3.5 py-2.5 font-mono">{((o.dissatisfaction_probability ?? 0) * 100).toFixed(0)}%</td>
                    <td className="px-3.5 py-2.5"><RiskBadge category={o.risk_category} score={o.priority_risk_score} /></td>
                    <td className="px-3.5 py-2.5 max-w-[220px] truncate text-slate-400" title={o.recommended_action ?? ''}>
                      {o.recommended_action}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        {data && (
          <div className="flex items-center justify-between border-t border-slate-800 px-4 py-3 text-xs text-slate-400">
            <span>
              Showing {data.total === 0 ? 0 : offset + 1}–{Math.min(offset + limit, data.total)} of {data.total.toLocaleString()} orders · Click any row for SHAP details
            </span>
            <div className="flex items-center gap-2">
              <button
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - limit))}
                className="rounded border border-slate-700 px-2.5 py-1 hover:bg-slate-800 disabled:opacity-40 flex items-center gap-1"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                disabled={offset + limit >= data.total}
                onClick={() => setOffset(offset + limit)}
                className="rounded border border-slate-700 px-2.5 py-1 hover:bg-slate-800 disabled:opacity-40 flex items-center gap-1"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
