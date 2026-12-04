import { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { Package, Clock, TrendingUp, ShieldCheck, AlertTriangle, Star } from 'lucide-react';
import { api } from '../api/client';
import { PrototypeBanner } from '../components/RiskBadge';

interface OverviewResponse {
  project_title: string;
  data_disclosure: string;
  dataset_counts: {
    raw_records: number;
    cleaned_records: number;
    duplicates_removed: number;
    unrated_orders_preserved_nan: number;
  };
  kpis: {
    total_raw_orders: number;
    total_cleaned_orders: number;
    avg_delivery_min: number;
    median_delivery_min: number;
    avg_prep_min: number;
    best_regressor_name: string;
    best_regressor_mae: number;
    best_regressor_rmse: number;
    best_regressor_r2: number;
    conformal_coverage_pct: number;
    conformal_margin_min: number;
    satisfied_count: number;
    dissatisfied_count: number;
    dissatisfaction_rate_pct: number;
    mean_customer_rating: number;
    sla_breach_pct: number;
  };
  splits: {
    regression_train: number;
    regression_calibration: number;
    regression_test: number;
    classification_train: number;
    classification_test: number;
  };
  regression_comparison: Array<Record<string, unknown>>;
  classification_comparison: Array<Record<string, unknown>>;
  delivery_time_tiers: Array<{ tier: string; orders: number; avg_rating: number }>;
  global_shap: {
    delivery_time_drivers: Array<{ label: string; mean_abs_shap: number }>;
  };
}

export function OverviewPage() {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .get<OverviewResponse>('/overview')
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load overview'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading project overview...</div>;
  if (error) return <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">{error}</div>;
  if (!data) return null;

  const k = data.kpis;
  const kpiCards = [
    {
      label: 'Total Orders (Cleaned)',
      value: k.total_cleaned_orders.toLocaleString(),
      sub: `From ${k.total_raw_orders.toLocaleString()} raw records (${data.dataset_counts.duplicates_removed.toLocaleString()} duplicates removed)`,
      icon: Package,
      color: 'text-blue-400',
    },
    {
      label: 'Average Delivery Time',
      value: `${k.avg_delivery_min} min`,
      sub: `Median: ${k.median_delivery_min}m · ${k.sla_breach_pct}% > 40m SLA`,
      icon: Clock,
      color: 'text-emerald-400',
    },
    {
      label: 'Delivery Prediction Accuracy',
      value: `MAE ${k.best_regressor_mae}m`,
      sub: `${k.best_regressor_name} · RMSE ${k.best_regressor_rmse}m · R² ${k.best_regressor_r2}`,
      icon: TrendingUp,
      color: 'text-violet-400',
    },
    {
      label: '90% Conformal Coverage',
      value: `${k.conformal_coverage_pct}%`,
      sub: `Margin ±${k.conformal_margin_min} min on ${data.splits.regression_test.toLocaleString()} test orders`,
      icon: ShieldCheck,
      color: 'text-cyan-400',
    },
    {
      label: 'Customer Dissatisfaction',
      value: `${k.dissatisfaction_rate_pct}%`,
      sub: `${k.dissatisfied_count.toLocaleString()} Not Satisfied / ${k.satisfied_count.toLocaleString()} Satisfied (<4★)`,
      icon: AlertTriangle,
      color: 'text-amber-400',
    },
    {
      label: 'Mean Customer Rating',
      value: `${k.mean_customer_rating} / 5.0`,
      sub: `Avg Prep: ${k.avg_prep_min}m · ${data.dataset_counts.unrated_orders_preserved_nan.toLocaleString()} unrated preserved as NaN`,
      icon: Star,
      color: 'text-yellow-400',
    },
  ];

  return (
    <div className="space-y-6">
      <PrototypeBanner message={data.data_disclosure} />

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
        {kpiCards.map((c) => {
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

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Average Customer Rating by Delivery Time Tier</h2>
          <p className="text-xs text-slate-400 mb-4">Empirical drop in customer rating once delivery exceeds 45 minutes</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.delivery_time_tiers}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="tier" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis domain={[0, 5]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                <Bar dataKey="avg_rating" name="Mean Rating (★)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Global Feature Drivers (SHAP Mean |Impact|)</h2>
          <p className="text-xs text-slate-400 mb-4">Top factors shifting predicted delivery duration in minutes</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.global_shap.delivery_time_drivers.slice(0, 7)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} unit="m" />
                <YAxis type="category" dataKey="label" width={150} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP| (min)" fill="#8b5cf6" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Regression Benchmark Summary */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-sm font-semibold text-white">Regression Model Benchmark (Held-Out Test N = {data.splits.regression_test})</h2>
            <p className="text-xs text-slate-400">Train: {data.splits.regression_train} | Conformal Calibration: {data.splits.regression_calibration} | Test: {data.splits.regression_test}</p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">MAE (min)</th>
                <th className="py-2 pr-4">RMSE (min)</th>
                <th className="py-2 pr-4">R² Score</th>
                <th className="py-2 pr-4">Median AE</th>
                <th className="py-2">MAPE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.regression_comparison.map((r, i) => (
                <tr key={i} className={i === 0 ? 'bg-blue-500/10' : ''}>
                  <td className="py-2 pr-4 font-sans font-medium text-white">{String(r['Model'])}</td>
                  <td className="py-2 pr-4 text-emerald-300">{String(r['MAE (min)'])}</td>
                  <td className="py-2 pr-4">{String(r['RMSE (min)'])}</td>
                  <td className="py-2 pr-4 text-blue-300">{String(r['R² Score'])}</td>
                  <td className="py-2 pr-4">{String(r['Median AE (min)'])}</td>
                  <td className="py-2">{String(r['MAPE (%)'])}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
