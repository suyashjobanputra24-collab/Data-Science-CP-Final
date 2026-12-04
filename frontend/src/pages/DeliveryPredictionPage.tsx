import { useEffect, useState } from 'react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Cell } from 'recharts';
import { Clock, Sparkles } from 'lucide-react';
import { api } from '../api/client';
import type { PredictionResult } from '../types/foodops';

interface OverviewSampleResponse {
  sample_test_predictions: Array<{
    order_id: string;
    distance_km: number;
    preparation_time_min: number;
    traffic: string;
    weather: string;
    actual_delivery_min: number;
    predicted_delivery_min: number;
    conformal_lower_min: number;
    conformal_upper_min: number;
    abs_error_min: number;
  }>;
}

export function DeliveryPredictionPage() {
  const [form, setForm] = useState({
    distance_km: 5.5,
    preparation_time_min: 22,
    traffic: 'High',
    weather: 'Clear',
    hour: 20,
    number_of_items: 3,
    order_value: 580,
    restaurant_rating: 4.2,
    courier_rating: 4.4,
  });

  const [result, setResult] = useState<PredictionResult | null>(null);
  const [samples, setSamples] = useState<OverviewSampleResponse['sample_test_predictions']>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api.get<OverviewSampleResponse>('/overview').then((r) => setSamples(r.sample_test_predictions)).catch(() => {});
    handlePredict();
  }, []);

  async function handlePredict(e?: React.FormEvent) {
    e?.preventDefault();
    setLoading(true);
    try {
      const res = await api.post<PredictionResult>('/predict/delivery-time', form);
      setResult(res);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <form onSubmit={handlePredict} className="xl:col-span-5 rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <Clock className="h-4 w-4 text-blue-400" />
            Enter Order Details
          </h2>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="text-slate-400 block mb-1">Distance (km)</label>
              <input type="number" step="0.1" min="0.5" max="25" value={form.distance_km} onChange={(e) => setForm({ ...form, distance_km: parseFloat(e.target.value) || 1 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Preparation Time (min)</label>
              <input type="number" step="1" min="5" max="60" value={form.preparation_time_min} onChange={(e) => setForm({ ...form, preparation_time_min: parseFloat(e.target.value) || 10 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Traffic Condition</label>
              <select value={form.traffic} onChange={(e) => setForm({ ...form, traffic: e.target.value })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white">
                <option>Low</option><option>Medium</option><option>High</option><option>Jam</option>
              </select>
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Weather Condition</label>
              <select value={form.weather} onChange={(e) => setForm({ ...form, weather: e.target.value })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white">
                <option>Clear</option><option>Cloudy</option><option>Foggy</option><option>Rainy</option><option>Stormy</option>
              </select>
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Order Hour (0–23)</label>
              <input type="number" min="0" max="23" value={form.hour} onChange={(e) => setForm({ ...form, hour: parseInt(e.target.value) || 12 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Number of Items</label>
              <input type="number" min="1" max="15" value={form.number_of_items} onChange={(e) => setForm({ ...form, number_of_items: parseInt(e.target.value) || 1 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Order Value (₹)</label>
              <input type="number" min="100" max="5000" value={form.order_value} onChange={(e) => setForm({ ...form, order_value: parseFloat(e.target.value) || 200 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Courier Rating (3.0–5.0)</label>
              <input type="number" step="0.1" min="3" max="5" value={form.courier_rating} onChange={(e) => setForm({ ...form, courier_rating: parseFloat(e.target.value) || 4.2 })} className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-blue-600 hover:bg-blue-500 px-4 py-2.5 text-xs font-semibold text-white transition"
          >
            {loading ? 'Predicting...' : 'Predict Delivery Time (HistGradientBoosting)'}
          </button>
        </form>

        <div className="xl:col-span-7 space-y-4">
          {result && (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                  <div className="text-xs text-slate-400">Predicted Delivery Time</div>
                  <div className="text-3xl font-bold font-mono text-white mt-1">{result.predicted_delivery_min} min</div>
                  <div className="text-xs text-slate-400 mt-1">Platform baseline ETA: {result.inputs.estimated_delivery_min}m</div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                  <div className="text-xs text-slate-400">90% Conformal Interval</div>
                  <div className="text-2xl font-bold font-mono text-cyan-300 mt-1">
                    [{result.conformal_lower_min}, {result.conformal_upper_min}]m
                  </div>
                  <div className="text-xs text-slate-400 mt-1">Margin: ±{(result.conformal_interval_width_min / 2).toFixed(1)}m</div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
                  <div className="text-xs text-slate-400">SLA Delay Probability (&gt;40m)</div>
                  <div className="text-3xl font-bold font-mono text-amber-300 mt-1">
                    {(result.delay_probability * 100).toFixed(1)}%
                  </div>
                  <div className="text-xs text-slate-400 mt-1">Input: {result.inputs.distance_km}km · {result.inputs.traffic}</div>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
                <h3 className="text-sm font-semibold text-white mb-2 flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-violet-400" />
                  Why This Prediction? (SHAP Feature Contributions)
                </h3>
                <p className="text-xs text-slate-300 mb-4 leading-relaxed">{result.shap_explanation.narrative}</p>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={result.shap_explanation.delivery_contributions} layout="vertical" margin={{ left: 20, right: 20 }}>
                      <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} unit="m" />
                      <YAxis type="category" dataKey="label" width={150} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                      <Bar dataKey="impact_min" name="ETA Shift (min)">
                        {result.shap_explanation.delivery_contributions.map((entry, idx) => (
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

      {/* Held-Out Test Predictions Sample */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Sample Held-Out Test Predictions vs Ground Truth</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3">Order ID</th><th className="py-2 pr-3">Dist</th><th className="py-2 pr-3">Prep</th><th className="py-2 pr-3">Traffic / Weather</th><th className="py-2 pr-3">Actual</th><th className="py-2 pr-3">Predicted</th><th className="py-2 pr-3">90% Conformal</th><th className="py-2">Abs Error</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {samples.map((s) => (
                <tr key={s.order_id}>
                  <td className="py-2 pr-3 text-blue-300">{s.order_id}</td>
                  <td className="py-2 pr-3">{s.distance_km} km</td>
                  <td className="py-2 pr-3">{s.preparation_time_min}m</td>
                  <td className="py-2 pr-3 font-sans">{s.traffic} / {s.weather}</td>
                  <td className="py-2 pr-3 text-white">{s.actual_delivery_min}m</td>
                  <td className="py-2 pr-3 text-emerald-300">{s.predicted_delivery_min}m</td>
                  <td className="py-2 pr-3 text-cyan-300">[{s.conformal_lower_min}, {s.conformal_upper_min}]m</td>
                  <td className="py-2">{s.abs_error_min}m</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
