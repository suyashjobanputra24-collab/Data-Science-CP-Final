import { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { api } from '../api/client';
import { PrototypeBanner } from '../components/RiskBadge';

interface ForecastResponse {
  data_disclosure: string;
  best_model: string;
  benchmarks: Array<{ Model: string; 'Hourly MAE (orders)': number; 'Hourly RMSE (orders)': number; 'sMAPE (%)': number }>;
  hourly_forecast_24h: Array<{ hour: number; hour_label: string; historical_avg_orders: number; predicted_orders: number; is_peak_hour: boolean }>;
  daily_series: Array<{ date_label: string; actual_orders: number | null; predicted_orders: number | null; type: string }>;
  peak_hours: Array<{ hour_label: string; predicted_orders: number; historical_avg_orders: number }>;
  outlet_forecasts: Array<{ outlet_code: string; historical_daily_avg: number; tomorrow_forecast_orders: number; share_pct: number }>;
  tomorrow_total_predicted_orders: number;
}

export function ForecastingPage() {
  const [data, setData] = useState<ForecastResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.get<ForecastResponse>('/forecasting').then(setData).finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Running chronological demand forecast...</div>;
  if (!data) return null;

  return (
    <div className="space-y-6">
      <PrototypeBanner message={data.data_disclosure} />

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Tomorrow Projected Volume</div>
          <div className="text-2xl font-bold font-mono text-white mt-1">{data.tomorrow_total_predicted_orders} orders</div>
          <div className="text-xs text-blue-300 mt-1">Model: {data.best_model}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Peak Demand Window</div>
          <div className="text-2xl font-bold font-mono text-amber-300 mt-1">{data.peak_hours[0]?.hour_label}</div>
          <div className="text-xs text-slate-400 mt-1">~{data.peak_hours[0]?.predicted_orders} orders/hr</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Chronological Validation MAE</div>
          <div className="text-2xl font-bold font-mono text-emerald-300 mt-1">{data.benchmarks[0]?.['Hourly MAE (orders)']} orders/hr</div>
          <div className="text-xs text-slate-400 mt-1">RMSE: {data.benchmarks[0]?.['Hourly RMSE (orders)']}</div>
        </div>
      </div>

      {/* Hourly 24h Forecast Chart */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h2 className="text-sm font-semibold text-white mb-1">Next 24-Hour Order Volume Forecast vs Historical Average</h2>
        <p className="text-xs text-slate-400 mb-4">Identifies lunch (12–14h) and dinner (19–22h) peak demand surges</p>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={data.hourly_forecast_24h}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="hour_label" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="predicted_orders" name="Predicted Orders" fill="#3b82f6" radius={[4, 4, 0, 0]} />
              <Line type="monotone" dataKey="historical_avg_orders" name="Historical Mean" stroke="#a78bfa" strokeWidth={2} dot={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Daily Historical + 7-Day Forecast */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h2 className="text-sm font-semibold text-white mb-4">30-Day Historical Volume + 7-Day Daily Projection</h2>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={data.daily_series}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="date_label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="actual_orders" name="Historical Daily Orders" fill="#1e40af" />
              <Bar dataKey="predicted_orders" name="7-Day Forecast" fill="#8b5cf6" />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Outlet Split & Model Error Metrics */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Outlet-Level Demand Forecast</h3>
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr><th className="py-2">Outlet Code</th><th className="py-2">Hist Daily Avg</th><th className="py-2">Tomorrow Est</th><th className="py-2">Share</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.outlet_forecasts.map((o) => (
                <tr key={o.outlet_code}>
                  <td className="py-2 text-white">{o.outlet_code}</td>
                  <td className="py-2">{o.historical_daily_avg}</td>
                  <td className="py-2 text-blue-300">{o.tomorrow_forecast_orders}</td>
                  <td className="py-2">{o.share_pct}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Chronological Validation Error Metrics</h3>
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr><th className="py-2">Model</th><th className="py-2">MAE</th><th className="py-2">RMSE</th><th className="py-2">sMAPE</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.benchmarks.map((b) => (
                <tr key={b.Model}>
                  <td className="py-2 font-sans text-white">{b.Model}</td>
                  <td className="py-2">{b['Hourly MAE (orders)']}</td>
                  <td className="py-2 text-emerald-300">{b['Hourly RMSE (orders)']}</td>
                  <td className="py-2">{b['sMAPE (%)']}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
