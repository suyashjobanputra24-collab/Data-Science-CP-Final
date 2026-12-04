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
import { api } from '../api/client';
import { PrototypeBanner } from '../components/RiskBadge';

interface DataAnalysisResponse {
  cleaning_summary: {
    raw_records: number;
    cleaned_records: number;
    duplicates_removed: number;
    columns_count: number;
    unrated_orders_preserved_nan: number;
    rated_orders_count: number;
    missing_before_cleaning: Record<string, { missing_count: number; missing_pct: number }>;
  };
  descriptive_stats: Array<{
    column: string;
    count: number;
    mean: number;
    median: number;
    std: number;
    min: number;
    q1: number;
    q3: number;
    max: number;
    iqr: number;
  }>;
  delivery_histogram: Array<{ range: string; count: number }>;
  traffic_distribution: Array<{ traffic: string; count: number; avg_delivery_min: number }>;
  weather_distribution: Array<{ weather: string; count: number; avg_delivery_min: number }>;
  correlation_matrix: {
    columns: string[];
    rows: Array<Record<string, string | number>>;
  };
  statistical_tests: {
    time_vs_rating_pearson_r: number;
    time_vs_rating_spearman_rho: number;
    distance_vs_time_r: number;
    prep_vs_time_r: number;
    items_vs_value_r: number;
    disclaimer: string;
  };
  charts: string[];
}

export function DataAnalysisPage() {
  const [data, setData] = useState<DataAnalysisResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [selectedChart, setSelectedChart] = useState<string | null>(null);

  useEffect(() => {
    api.get<DataAnalysisResponse>('/data-analysis').then(setData).finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading dataset analysis &amp; EDA...</div>;
  if (!data) return null;

  const cs = data.cleaning_summary;
  const corrColor = (v: number) => {
    if (v >= 0.6) return 'bg-blue-600/50 text-white';
    if (v >= 0.25) return 'bg-blue-500/20 text-blue-200';
    if (v <= -0.4) return 'bg-rose-600/45 text-white';
    if (v <= -0.15) return 'bg-rose-500/20 text-rose-200';
    return 'bg-slate-900 text-slate-400';
  };

  return (
    <div className="space-y-6">
      <PrototypeBanner message={`Exploratory Data Analysis & Preprocessing Audit computed directly from food_delivery_orders_raw.csv (${cs.raw_records.toLocaleString()} raw) and food_delivery_orders_cleaned.csv (${cs.cleaned_records.toLocaleString()} cleaned).`} />

      {/* Dataset Overview Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Raw Records</div>
          <div className="text-2xl font-bold font-mono text-white mt-1">{cs.raw_records.toLocaleString()}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Cleaned Records</div>
          <div className="text-2xl font-bold font-mono text-emerald-300 mt-1">{cs.cleaned_records.toLocaleString()}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Duplicates Removed</div>
          <div className="text-2xl font-bold font-mono text-amber-300 mt-1">{cs.duplicates_removed}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Total Columns</div>
          <div className="text-2xl font-bold font-mono text-blue-300 mt-1">{cs.columns_count}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Unrated (NaN Preserved)</div>
          <div className="text-2xl font-bold font-mono text-violet-300 mt-1">{cs.unrated_orders_preserved_nan}</div>
        </div>
      </div>

      {/* Delivery Distribution & Traffic Impact */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h2 className="text-sm font-semibold text-white mb-3">Actual Delivery Duration Distribution</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.delivery_histogram}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="range" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                <Bar dataKey="count" name="Orders" fill="#3b82f6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h2 className="text-sm font-semibold text-white mb-3">Mean Delivery Time by Traffic Level</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.traffic_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="traffic" tick={{ fill: '#94a3b8', fontSize: 12 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} unit="m" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                <Bar dataKey="avg_delivery_min" name="Avg Delivery (min)" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Missing Value Audit & Statistical Tests */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Missing Values Audit (Before Imputation)</h3>
          <div className="overflow-x-auto max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr><th className="py-1.5">Column</th><th className="py-1.5">Missing Count</th><th className="py-1.5">Missing %</th></tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {Object.entries(cs.missing_before_cleaning).map(([col, st]) => (
                  <tr key={col}>
                    <td className="py-1.5 text-white">{col}</td>
                    <td className="py-1.5">{st.missing_count}</td>
                    <td className="py-1.5 text-amber-300">{st.missing_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-3">
          <h3 className="text-sm font-semibold text-white">Statistical Correlation Hypothesis Tests</h3>
          <div className="space-y-2 text-xs font-mono">
            <div className="flex justify-between rounded-lg bg-slate-900/70 p-2.5">
              <span className="font-sans text-slate-300">Delivery Time vs Customer Rating (Pearson r)</span>
              <span className="text-rose-300 font-bold">{data.statistical_tests.time_vs_rating_pearson_r}</span>
            </div>
            <div className="flex justify-between rounded-lg bg-slate-900/70 p-2.5">
              <span className="font-sans text-slate-300">Delivery Time vs Customer Rating (Spearman ρ)</span>
              <span className="text-rose-300 font-bold">{data.statistical_tests.time_vs_rating_spearman_rho}</span>
            </div>
            <div className="flex justify-between rounded-lg bg-slate-900/70 p-2.5">
              <span className="font-sans text-slate-300">Distance (km) vs Delivery Time</span>
              <span className="text-blue-300 font-bold">+{data.statistical_tests.distance_vs_time_r}</span>
            </div>
            <div className="flex justify-between rounded-lg bg-slate-900/70 p-2.5">
              <span className="font-sans text-slate-300">Prep Time vs Delivery Time</span>
              <span className="text-blue-300 font-bold">+{data.statistical_tests.prep_vs_time_r}</span>
            </div>
            <div className="flex justify-between rounded-lg bg-slate-900/70 p-2.5">
              <span className="font-sans text-slate-300">Items vs Order Value</span>
              <span className="text-emerald-300 font-bold">+{data.statistical_tests.items_vs_value_r}</span>
            </div>
          </div>
          <p className="text-[11px] text-slate-400 italic">{data.statistical_tests.disclaimer}</p>
        </div>
      </div>

      {/* Correlation Heatmap Table */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Pearson Correlation Heatmap</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-center text-[11px] font-mono border-collapse">
            <thead>
              <tr className="text-slate-400">
                <th className="p-2 text-left">Feature</th>
                {data.correlation_matrix.columns.map((c) => (
                  <th key={c} className="p-2">{c.replace('_', ' ')}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.correlation_matrix.rows.map((row) => (
                <tr key={String(row.feature)}>
                  <td className="p-2 text-left text-slate-200 font-semibold">{String(row.feature)}</td>
                  {data.correlation_matrix.columns.map((col) => {
                    const val = Number(row[col]);
                    return (
                      <td key={col} className={`p-2 border border-slate-800/60 ${corrColor(val)}`}>
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Descriptive Stats */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Descriptive Statistics (Cleaned Dataset)</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3">Column</th><th className="py-2 pr-3">Count</th><th className="py-2 pr-3">Mean</th><th className="py-2 pr-3">Median</th><th className="py-2 pr-3">Std</th><th className="py-2 pr-3">Min</th><th className="py-2 pr-3">Q1</th><th className="py-2 pr-3">Q3</th><th className="py-2 pr-3">Max</th><th className="py-2">IQR</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.descriptive_stats.map((s) => (
                <tr key={s.column}>
                  <td className="py-2 pr-3 text-white">{s.column}</td>
                  <td className="py-2 pr-3">{s.count}</td>
                  <td className="py-2 pr-3">{s.mean}</td>
                  <td className="py-2 pr-3">{s.median}</td>
                  <td className="py-2 pr-3">{s.std}</td>
                  <td className="py-2 pr-3">{s.min}</td>
                  <td className="py-2 pr-3">{s.q1}</td>
                  <td className="py-2 pr-3">{s.q3}</td>
                  <td className="py-2 pr-3">{s.max}</td>
                  <td className="py-2">{s.iqr}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Generated 300 DPI Matplotlib/Seaborn Charts */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Python EDA &amp; Model Charts (outputs/charts)</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {data.charts.map((ch) => (
            <button
              key={ch}
              onClick={() => setSelectedChart(ch)}
              className="text-left rounded-lg border border-slate-800 bg-slate-900/70 hover:border-blue-500/50 overflow-hidden transition"
            >
              <img src={`/charts/${ch}`} alt={ch} className="w-full h-44 object-cover bg-white" loading="lazy" />
              <div className="p-2.5 text-xs font-mono text-slate-300 truncate">{ch}</div>
            </button>
          ))}
        </div>
      </div>

      {selectedChart && (
        <div
          onClick={() => setSelectedChart(null)}
          className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
        >
          <div className="max-w-4xl w-full rounded-xl bg-[#0f172a] border border-slate-700 p-4" onClick={(e) => e.stopPropagation()}>
            <div className="flex justify-between items-center mb-3">
              <span className="font-mono text-xs text-white">{selectedChart}</span>
              <button onClick={() => setSelectedChart(null)} className="text-xs text-slate-400 hover:text-white">Close ✕</button>
            </div>
            <img src={`/charts/${selectedChart}`} alt={selectedChart} className="w-full max-h-[75vh] object-contain bg-white rounded" />
          </div>
        </div>
      )}
    </div>
  );
}
