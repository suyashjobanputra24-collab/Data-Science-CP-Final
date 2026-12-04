import React, { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { BrainCircuit, Sparkles } from 'lucide-react';
import { api } from '../api/client';
import { RiskBadge } from '../components/RiskBadge';
import type { ShapExplanation, StructuredRecommendation } from '../types/foodops';

interface BenchmarksResponse {
  regression_comparison: Array<Record<string, unknown>>;
  classification_comparison: Array<Record<string, unknown>>;
  prep_time_benchmarks: Array<Record<string, unknown>>;
  prep_time_best_model: string;
  prep_time_note: string;
  global_shap: {
    method: string;
    sample_size: number;
    delivery_time_drivers: Array<{ label: string; mean_abs_shap: number }>;
    dissatisfaction_drivers: Array<{ label: string; mean_abs_shap: number }>;
  };
  anomaly_summary: {
    algorithm: string;
    anomalies_detected: number;
    anomaly_rate_pct: number;
    top_anomaly_patterns: Array<{ pattern: string; count: number }>;
  };
}

interface SinglePredictResponse {
  predicted_prep_min: number;
  used_prep_min: number;
  baseline_platform_eta_min: number;
  predicted_delivery_min: number;
  conformal_lower_min: number;
  conformal_upper_min: number;
  delay_probability: number;
  dissatisfaction_probability: number;
  priority_risk_score: number;
  risk_category: string;
  shap_explanation: ShapExplanation;
  structured_recommendations: StructuredRecommendation[];
}

export function PredictionsPage() {
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [tab, setTab] = useState<'predictor' | 'benchmarks' | 'shap'>('predictor');

  const [form, setForm] = useState({
    distance_km: 6.2,
    preparation_time_min: 24,
    traffic: 'High',
    weather: 'Rainy',
    hour: 20,
    number_of_items: 3,
    order_value: 640,
    restaurant_rating: 4.1,
    courier_rating: 4.3,
  });
  const [prediction, setPrediction] = useState<SinglePredictResponse | null>(null);
  const [loadingPred, setLoadingPred] = useState(false);

  useEffect(() => {
    api.get<BenchmarksResponse>('/predictions/benchmarks').then(setBenchmarks).catch(() => {});
    runInference();
  }, []);

  async function runInference(e?: React.FormEvent) {
    e?.preventDefault();
    setLoadingPred(true);
    try {
      const res = await api.post<SinglePredictResponse>('/predictions/predict', form);
      setPrediction(res);
    } finally {
      setLoadingPred(false);
    }
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap gap-2">
        {[
          { id: 'predictor', label: 'Live AI Predictor + Local SHAP' },
          { id: 'benchmarks', label: 'Model Benchmarks (Reg / Clf / Prep)' },
          { id: 'shap', label: 'Global SHAP Explainability & Anomalies' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id as 'predictor' | 'benchmarks' | 'shap')}
            className={`rounded-lg px-3.5 py-2 text-xs font-medium border transition ${
              tab === t.id
                ? 'bg-blue-600/20 border-blue-500/50 text-blue-200'
                : 'bg-[#0f172a] border-slate-800 text-slate-400 hover:text-white'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'predictor' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <form onSubmit={runInference} className="xl:col-span-5 rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <BrainCircuit className="h-4 w-4 text-blue-400" />
              Order Inference Parameters
            </h2>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <label className="text-slate-400 block mb-1">Distance (km)</label>
                <input type="number" step="0.1" value={form.distance_km} onChange={(e) => setForm({ ...form, distance_km: parseFloat(e.target.value) || 1 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
              </div>
              <div>
                <label className="text-slate-400 block mb-1">Prep Time (min)</label>
                <input type="number" step="1" value={form.preparation_time_min} onChange={(e) => setForm({ ...form, preparation_time_min: parseFloat(e.target.value) || 10 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
              </div>
              <div>
                <label className="text-slate-400 block mb-1">Traffic</label>
                <select value={form.traffic} onChange={(e) => setForm({ ...form, traffic: e.target.value })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white">
                  <option>Low</option><option>Medium</option><option>High</option><option>Jam</option>
                </select>
              </div>
              <div>
                <label className="text-slate-400 block mb-1">Weather</label>
                <select value={form.weather} onChange={(e) => setForm({ ...form, weather: e.target.value })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white">
                  <option>Clear</option><option>Cloudy</option><option>Foggy</option><option>Rainy</option><option>Stormy</option>
                </select>
              </div>
              <div>
                <label className="text-slate-400 block mb-1">Hour (0–23)</label>
                <input type="number" min="0" max="23" value={form.hour} onChange={(e) => setForm({ ...form, hour: parseInt(e.target.value) || 12 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
              </div>
              <div>
                <label className="text-slate-400 block mb-1">Items</label>
                <input type="number" min="1" max="20" value={form.number_of_items} onChange={(e) => setForm({ ...form, number_of_items: parseInt(e.target.value) || 1 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
              </div>
              <div>
                <label className="text-slate-400 block mb-1">Order Value (₹)</label>
                <input type="number" value={form.order_value} onChange={(e) => setForm({ ...form, order_value: parseFloat(e.target.value) || 100 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
              </div>
              <div>
                <label className="text-slate-400 block mb-1">Courier Rating</label>
                <input type="number" step="0.1" min="1" max="5" value={form.courier_rating} onChange={(e) => setForm({ ...form, courier_rating: parseFloat(e.target.value) || 4 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
              </div>
            </div>

            <button
              type="submit"
              disabled={loadingPred}
              className="w-full rounded-lg bg-blue-600 hover:bg-blue-500 px-4 py-2.5 text-xs font-semibold text-white transition"
            >
              {loadingPred ? 'Running ML + SHAP Inference...' : 'Run Real-Time Prediction & SHAP Explanation'}
            </button>
          </form>

          <div className="xl:col-span-7 space-y-4">
            {prediction && (
              <>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                    <div className="text-xs text-slate-400">Predicted ETA</div>
                    <div className="text-2xl font-bold font-mono text-white mt-1">{prediction.predicted_delivery_min}m</div>
                    <div className="text-[11px] text-cyan-300 font-mono">90% CI [{prediction.conformal_lower_min}, {prediction.conformal_upper_min}]m</div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                    <div className="text-xs text-slate-400">Model Prep Est.</div>
                    <div className="text-2xl font-bold font-mono text-violet-300 mt-1">{prediction.predicted_prep_min}m</div>
                    <div className="text-[11px] text-slate-400">Used: {prediction.used_prep_min}m</div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                    <div className="text-xs text-slate-400">Delay / Dissat</div>
                    <div className="text-xl font-bold font-mono text-amber-300 mt-1">
                      {(prediction.delay_probability * 100).toFixed(0)}% / {(prediction.dissatisfaction_probability * 100).toFixed(0)}%
                    </div>
                    <div className="text-[11px] text-slate-400">SLA: 40.0m</div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                    <div className="text-xs text-slate-400">Priority Risk</div>
                    <div className="mt-2"><RiskBadge category={prediction.risk_category} score={prediction.priority_risk_score} /></div>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
                  <h3 className="text-sm font-semibold text-white mb-2 flex items-center gap-2">
                    <Sparkles className="h-4 w-4 text-violet-400" />
                    SHAP Individual Prediction Explanation
                  </h3>
                  <p className="text-xs text-slate-300 mb-4">{prediction.shap_explanation.narrative}</p>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={prediction.shap_explanation.delivery_contributions} layout="vertical" margin={{ left: 20, right: 20 }}>
                        <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} unit="m" />
                        <YAxis type="category" dataKey="label" width={150} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                        <Bar dataKey="impact_min" name="ETA Shift (min)">
                          {prediction.shap_explanation.delivery_contributions.map((entry, idx) => (
                            <Cell key={idx} fill={entry.impact_min >= 0 ? '#f43f5e' : '#10b981'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {tab === 'benchmarks' && benchmarks && (
        <div className="space-y-5">
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Delivery Time Regression Benchmark (Held-Out Test N=1,100)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-4">Model</th><th className="py-2 pr-4">MAE</th><th className="py-2 pr-4">RMSE</th><th className="py-2 pr-4">R²</th><th className="py-2 pr-4">Median AE</th><th className="py-2">MAPE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {benchmarks.regression_comparison.map((r, i) => (
                    <tr key={i} className={i === 0 ? 'bg-blue-500/10' : ''}>
                      <td className="py-2 pr-4 font-sans font-medium text-white">{String(r['Model'])}</td>
                      <td className="py-2 pr-4">{String(r['MAE (min)'])}m</td>
                      <td className="py-2 pr-4">{String(r['RMSE (min)'])}m</td>
                      <td className="py-2 pr-4 text-emerald-300">{String(r['R² Score'])}</td>
                      <td className="py-2 pr-4">{String(r['Median AE (min)'])}m</td>
                      <td className="py-2">{String(r['MAPE (%)'])}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Customer Satisfaction Classifier Benchmark (Held-Out Test N=968)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2 pr-4">Model</th><th className="py-2 pr-4">Accuracy</th><th className="py-2 pr-4">Recall (Dissat)</th><th className="py-2 pr-4">Prec (Dissat)</th><th className="py-2 pr-4">F1</th><th className="py-2 pr-4">ROC-AUC</th><th className="py-2">Brier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {benchmarks.classification_comparison.map((r, i) => (
                    <tr key={i}>
                      <td className="py-2 pr-4 font-sans font-medium text-white">{String(r['Model'])}</td>
                      <td className="py-2 pr-4">{(Number(r['Accuracy']) * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-emerald-300">{(Number(r['Recall (Dissatisfied)']) * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4">{(Number(r['Precision (Dissatisfied)']) * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4">{String(r['F1 (Dissatisfied)'])}</td>
                      <td className="py-2 pr-4">{String(r['ROC-AUC'])}</td>
                      <td className="py-2">{String(r['Brier Score'])}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
            <h3 className="text-sm font-semibold text-white mb-1">Dedicated Preparation Time Model Benchmark ({benchmarks.prep_time_best_model})</h3>
            <p className="text-xs text-slate-400 mb-3">{benchmarks.prep_time_note}</p>
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr><th className="py-2 pr-4">Model</th><th className="py-2 pr-4">MAE</th><th className="py-2 pr-4">RMSE</th><th className="py-2">R²</th></tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {benchmarks.prep_time_benchmarks.map((r, i) => (
                  <tr key={i}>
                    <td className="py-2 pr-4 font-sans text-white">{String(r['Model'])}</td>
                    <td className="py-2 pr-4">{String(r['MAE (min)'])}m</td>
                    <td className="py-2 pr-4">{String(r['RMSE (min)'])}m</td>
                    <td className="py-2">{String(r['R² Score'])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === 'shap' && benchmarks && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Global SHAP Drivers — Delivery Duration (min)</h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={benchmarks.global_shap.delivery_time_drivers.slice(0, 8)} layout="vertical" margin={{ left: 20 }}>
                  <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis type="category" dataKey="label" width={160} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                  <Bar dataKey="mean_abs_shap" name="Mean |SHAP| (min)" fill="#3b82f6" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Global SHAP Drivers — Dissatisfaction Risk</h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={benchmarks.global_shap.dissatisfaction_drivers.slice(0, 8)} layout="vertical" margin={{ left: 20 }}>
                  <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis type="category" dataKey="label" width={160} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                  <Bar dataKey="mean_abs_shap" name="Mean |SHAP| (prob)" fill="#8b5cf6" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
