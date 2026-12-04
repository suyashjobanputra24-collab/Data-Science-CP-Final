import { useEffect, useState } from 'react';
import { Sliders } from 'lucide-react';
import { api } from '../api/client';
import { RiskBadge } from '../components/RiskBadge';

interface SimResult {
  ml_baseline_delivery_min: number;
  operational_load_offset_min: number;
  scenario_predicted_delivery_min: number;
  conformal_lower_min: number;
  conformal_upper_min: number;
  kitchen_utilization_pct: number;
  delay_probability: number;
  dissatisfaction_probability: number;
  priority_risk_score: number;
  risk_category: string;
  recommended_action: string;
  causal_disclaimer: string;
}

export function SimulatorPage() {
  const [params, setParams] = useState({
    distance_km: 5.5,
    preparation_time_min: 22,
    order_volume_per_hr: 24,
    kitchen_capacity_per_hr: 30,
    courier_availability_pct: 100,
    traffic: 'High',
    weather: 'Clear',
  });
  const [res, setRes] = useState<SimResult | null>(null);

  useEffect(() => {
    const t = setTimeout(() => {
      api.post<SimResult>('/simulate', params).then(setRes).catch(() => {});
    }, 150);
    return () => clearTimeout(t);
  }, [params]);

  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 px-4 py-3 text-xs text-amber-200">
        <strong>Model-Based Simulation Notice:</strong> Adjusting sliders updates statistical model estimates and sensitivity heuristics—it is <strong>not</strong> a guaranteed real-world causal outcome.
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-6 rounded-xl border border-slate-800 bg-[#0f172a] p-6 space-y-4">
          <div className="flex items-center gap-2 mb-2">
            <Sliders className="h-4 w-4 text-blue-400" />
            <h2 className="text-sm font-semibold text-white">Adjust Order &amp; Environment Parameters</h2>
          </div>

          {[
            { key: 'distance_km', label: 'Delivery Distance', min: 1, max: 20, step: 0.5, unit: 'km' },
            { key: 'preparation_time_min', label: 'Kitchen Preparation Time', min: 8, max: 50, step: 1, unit: 'min' },
            { key: 'order_volume_per_hr', label: 'Simulated Incoming Volume / Hr', min: 5, max: 60, step: 1, unit: 'orders' },
            { key: 'kitchen_capacity_per_hr', label: 'Kitchen Capacity / Hr', min: 10, max: 60, step: 1, unit: 'orders' },
            { key: 'courier_availability_pct', label: 'Delivery Partner Availability', min: 40, max: 100, step: 5, unit: '%' },
          ].map((ctrl) => (
            <div key={ctrl.key} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-slate-300">{ctrl.label}</span>
                <span className="font-mono text-blue-300">
                  {String(params[ctrl.key as keyof typeof params])} {ctrl.unit}
                </span>
              </div>
              <input
                type="range"
                min={ctrl.min}
                max={ctrl.max}
                step={ctrl.step}
                value={Number(params[ctrl.key as keyof typeof params])}
                onChange={(e) => setParams({ ...params, [ctrl.key]: parseFloat(e.target.value) })}
                className="w-full accent-blue-500"
              />
            </div>
          ))}

          <div className="grid grid-cols-2 gap-3 pt-2 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">Traffic Condition</label>
              <select
                value={params.traffic}
                onChange={(e) => setParams({ ...params, traffic: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white"
              >
                <option>Low</option><option>Medium</option><option>High</option><option>Jam</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Weather Condition</label>
              <select
                value={params.weather}
                onChange={(e) => setParams({ ...params, weather: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white"
              >
                <option>Clear</option><option>Cloudy</option><option>Foggy</option><option>Rainy</option><option>Stormy</option>
              </select>
            </div>
          </div>
        </div>

        <div className="xl:col-span-6">
          {res && (
            <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-6 space-y-5">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-xs text-slate-400">Simulated Delivery Time</div>
                  <div className="text-4xl font-bold font-mono text-white mt-1">
                    {res.scenario_predicted_delivery_min} <span className="text-base text-slate-400">min</span>
                  </div>
                  <div className="text-xs font-mono text-cyan-300 mt-1">
                    90% Conformal Interval: [{res.conformal_lower_min}, {res.conformal_upper_min}] min
                  </div>
                </div>
                <RiskBadge category={res.risk_category} score={res.priority_risk_score} />
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                  <div className="text-slate-400">ML Base ETA</div>
                  <div className="font-mono font-bold text-white mt-1">{res.ml_baseline_delivery_min}m</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                  <div className="text-slate-400">Load Offset</div>
                  <div className="font-mono font-bold text-amber-300 mt-1">+{res.operational_load_offset_min}m</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                  <div className="text-slate-400">Delay Prob</div>
                  <div className="font-mono font-bold text-rose-300 mt-1">{(res.delay_probability * 100).toFixed(0)}%</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                  <div className="text-slate-400">Dissat Risk</div>
                  <div className="font-mono font-bold text-violet-300 mt-1">{(res.dissatisfaction_probability * 100).toFixed(0)}%</div>
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3.5 text-xs text-slate-200">
                <strong className="text-blue-300">Suggested Action:</strong> {res.recommended_action}
              </div>

              <p className="text-[11px] text-slate-400 italic">{res.causal_disclaimer}</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
