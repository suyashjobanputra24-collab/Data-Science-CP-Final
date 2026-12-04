import { useEffect, useState } from 'react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Cell } from 'recharts';
import { ShieldAlert } from 'lucide-react';
import { api } from '../api/client';
import { RiskBadge } from '../components/RiskBadge';
import type { PredictionResult } from '../types/foodops';

interface SatisfactionResponse {
  splits: {
    eligible_rated_records: number;
    excluded_unrated_nan: number;
    train_count: number;
    test_count: number;
  };
  classification_comparison: Array<Record<string, unknown>>;
  confusion_matrix: {
    tn_dissat_caught: number;
    fp_dissat_missed: number;
    fn_sat_misclassified: number;
    tp_sat_caught: number;
  };
  global_shap_dissatisfaction: Array<{ label: string; mean_abs_shap: number }>;
  queue_evaluation: {
    baseline_failure_rate: number;
    ranking_metrics: {
      pr_auc_failure: number;
      roc_auc_failure: number;
      brier_delay: number;
      brier_dissatisfaction: number;
    };
    cutoffs: Record<string, { orders_evaluated_k: number; failures_captured: number; precision_at_k: number; recall_at_k: number; operational_lift: number }>;
  };
  priority_queue_sample: Array<{
    order_id: string;
    distance_km: number;
    preparation_time_min: number;
    traffic: string;
    weather: string;
    actual_delivery_min: number;
    predicted_delivery_min: number;
    delay_probability: number;
    dissatisfaction_probability: number;
    priority_risk_score: number;
    risk_category: string;
    actual_satisfaction: string;
    recommended_action: string;
  }>;
}

export function SatisfactionAnalysisPage() {
  const [data, setData] = useState<SatisfactionResponse | null>(null);
  const [riskFilter, setRiskFilter] = useState('ALL');

  const [form, setForm] = useState({
    distance_km: 8.5,
    preparation_time_min: 28,
    traffic: 'Jam',
    weather: 'Rainy',
    hour: 20,
    number_of_items: 4,
    order_value: 750,
    restaurant_rating: 3.8,
    courier_rating: 3.9,
  });
  const [pred, setPred] = useState<PredictionResult | null>(null);

  useEffect(() => {
    api.get<SatisfactionResponse>('/satisfaction-analysis').then(setData).catch(() => {});
    runRiskCheck();
  }, []);

  async function runRiskCheck(e?: React.FormEvent) {
    e?.preventDefault();
    const res = await api.post<PredictionResult>('/predict/satisfaction', form);
    setPred(res);
  }

  const filteredQueue = data?.priority_queue_sample.filter((o) => {
    if (riskFilter === 'ALL') return true;
    return o.risk_category.includes(riskFilter);
  }) ?? [];

  return (
    <div className="space-y-6">
      {/* Live Satisfaction Classifier Predictor */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <form onSubmit={runRiskCheck} className="xl:col-span-5 rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            Predict Customer Satisfaction Risk (Pre-Dispatch)
          </h2>
          <p className="text-xs text-slate-400">
            Strictly uses pre-dispatch features (excludes actual delivery time &amp; post-order rating to prevent data leakage).
          </p>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="text-slate-400 block mb-1">Distance (km)</label>
              <input type="number" step="0.1" value={form.distance_km} onChange={(e) => setForm({ ...form, distance_km: parseFloat(e.target.value) || 1 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Prep Time (min)</label>
              <input type="number" value={form.preparation_time_min} onChange={(e) => setForm({ ...form, preparation_time_min: parseFloat(e.target.value) || 10 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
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
              <label className="text-slate-400 block mb-1">Restaurant Rating</label>
              <input type="number" step="0.1" min="3" max="5" value={form.restaurant_rating} onChange={(e) => setForm({ ...form, restaurant_rating: parseFloat(e.target.value) || 4 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Courier Rating</label>
              <input type="number" step="0.1" min="3" max="5" value={form.courier_rating} onChange={(e) => setForm({ ...form, courier_rating: parseFloat(e.target.value) || 4 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
          </div>

          <button type="submit" className="w-full rounded-lg bg-violet-600 hover:bg-violet-500 px-4 py-2.5 text-xs font-semibold text-white">
            Evaluate Satisfaction &amp; Risk Score
          </button>
        </form>

        <div className="xl:col-span-7 space-y-4">
          {pred && (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                  <div className="text-xs text-slate-400">Dissatisfaction Risk</div>
                  <div className="text-3xl font-bold font-mono text-rose-300 mt-1">
                    {(pred.dissatisfaction_probability * 100).toFixed(1)}%
                  </div>
                  <div className="text-xs text-slate-400 mt-1">Class: {pred.predicted_satisfaction}</div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                  <div className="text-xs text-slate-400">Composite Priority Score</div>
                  <div className="mt-2"><RiskBadge category={pred.risk_category} score={pred.priority_risk_score} /></div>
                  <div className="text-xs text-slate-400 mt-2">Projected ETA: {pred.predicted_delivery_min}m</div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                  <div className="text-xs text-slate-400">Recommended Action</div>
                  <div className="text-xs text-slate-200 mt-1 leading-relaxed">{pred.recommended_action}</div>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
                <h3 className="text-sm font-semibold text-white mb-2">Factors Contributing to Dissatisfaction Risk (SHAP)</h3>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={pred.shap_explanation.dissatisfaction_contributions} layout="vertical" margin={{ left: 20, right: 20 }}>
                      <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <YAxis type="category" dataKey="label" width={150} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                      <Bar dataKey="impact_risk" name="Dissatisfaction Shift">
                        {pred.shap_explanation.dissatisfaction_contributions.map((entry, idx) => (
                          <Cell key={idx} fill={entry.impact_risk >= 0 ? '#f43f5e' : '#10b981'} />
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

      {/* Classification Benchmark + Confusion Matrix + Risk Ranking Lift */}
      {data && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-[#0f172a] p-5">
              <h3 className="text-sm font-semibold text-white mb-1">
                Satisfaction Classifier Benchmark (Eligible Rated: {data.splits.eligible_rated_records}, Test: {data.splits.test_count})
              </h3>
              <p className="text-xs text-slate-400 mb-3">
                Excluded {data.splits.excluded_unrated_nan} unrated orders. Cost-sensitive balancing solves the minority recall blind spot.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="border-b border-slate-800 text-slate-400">
                    <tr><th className="py-2 pr-3">Model</th><th className="py-2 pr-3">Acc</th><th className="py-2 pr-3">Recall (Dissat)</th><th className="py-2 pr-3">Prec</th><th className="py-2 pr-3">ROC-AUC</th><th className="py-2">Brier</th></tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {data.classification_comparison.map((r, i) => (
                      <tr key={i}>
                        <td className="py-2 pr-3 font-sans text-white">{String(r['Model'])}</td>
                        <td className="py-2 pr-3">{(Number(r['Accuracy']) * 100).toFixed(1)}%</td>
                        <td className="py-2 pr-3 text-emerald-300">{(Number(r['Recall (Dissatisfied)']) * 100).toFixed(1)}%</td>
                        <td className="py-2 pr-3">{(Number(r['Precision (Dissatisfied)']) * 100).toFixed(1)}%</td>
                        <td className="py-2 pr-3 text-blue-300">{String(r['ROC-AUC'])}</td>
                        <td className="py-2">{String(r['Brier Score'])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
              <h3 className="text-sm font-semibold text-white">Calibrated RF Confusion Matrix (N={data.splits.test_count})</h3>
              <div className="grid grid-cols-2 gap-2 text-center text-xs font-mono">
                <div className="rounded-lg bg-emerald-500/15 border border-emerald-500/30 p-3">
                  <div className="text-lg font-bold text-emerald-300">{data.confusion_matrix.tn_dissat_caught}</div>
                  <div className="text-[11px] text-slate-300">True Not Satisfied</div>
                </div>
                <div className="rounded-lg bg-rose-500/15 border border-rose-500/30 p-3">
                  <div className="text-lg font-bold text-rose-300">{data.confusion_matrix.fp_dissat_missed}</div>
                  <div className="text-[11px] text-slate-300">Missed Not Satisfied</div>
                </div>
                <div className="rounded-lg bg-amber-500/15 border border-amber-500/30 p-3">
                  <div className="text-lg font-bold text-amber-300">{data.confusion_matrix.fn_sat_misclassified}</div>
                  <div className="text-[11px] text-slate-300">False Alarm</div>
                </div>
                <div className="rounded-lg bg-blue-500/15 border border-blue-500/30 p-3">
                  <div className="text-lg font-bold text-blue-300">{data.confusion_matrix.tp_sat_caught}</div>
                  <div className="text-[11px] text-slate-300">True Satisfied</div>
                </div>
              </div>

              <div className="pt-2 border-t border-slate-800 text-xs space-y-1">
                <div className="font-semibold text-white">Risk Queue Ranking Quality</div>
                <div className="flex justify-between font-mono text-slate-300">
                  <span>PR-AUC (Failure):</span><span className="text-emerald-300">{data.queue_evaluation.ranking_metrics.pr_auc_failure}</span>
                </div>
                <div className="flex justify-between font-mono text-slate-300">
                  <span>Top 20% Precision / Lift:</span>
                  <span className="text-blue-300">
                    {((data.queue_evaluation.cutoffs['top_20%']?.precision_at_k ?? 0) * 100).toFixed(1)}% ({data.queue_evaluation.cutoffs['top_20%']?.operational_lift}x)
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Prioritized Test Queue */}
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">Prioritized Held-Out Test Orders (Risk Queue)</h3>
              <div className="flex gap-2">
                {['ALL', 'CRITICAL', 'HIGH', 'MODERATE', 'LOW'].map((rf) => (
                  <button
                    key={rf}
                    onClick={() => setRiskFilter(rf)}
                    className={`rounded px-2.5 py-1 text-xs font-mono border ${
                      riskFilter === rf ? 'bg-blue-600/20 border-blue-500/50 text-blue-200' : 'bg-slate-900 border-slate-800 text-slate-400'
                    }`}
                  >
                    {rf}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto max-h-80 overflow-y-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr><th className="py-2 pr-3">Order</th><th className="py-2 pr-3">Conditions</th><th className="py-2 pr-3">Pred / Actual</th><th className="py-2 pr-3">Delay %</th><th className="py-2 pr-3">Dissat %</th><th className="py-2 pr-3">Risk Score</th><th className="py-2">Ground Truth</th></tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredQueue.map((o) => (
                    <tr key={o.order_id}>
                      <td className="py-2 pr-3 text-blue-300">{o.order_id}</td>
                      <td className="py-2 pr-3 font-sans">{o.distance_km}km · {o.traffic} · {o.weather}</td>
                      <td className="py-2 pr-3">{o.predicted_delivery_min}m / {o.actual_delivery_min}m</td>
                      <td className="py-2 pr-3">{(o.delay_probability * 100).toFixed(0)}%</td>
                      <td className="py-2 pr-3">{(o.dissatisfaction_probability * 100).toFixed(0)}%</td>
                      <td className="py-2 pr-3"><RiskBadge category={o.risk_category} score={o.priority_risk_score} /></td>
                      <td className="py-2 font-sans">{o.actual_satisfaction}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
