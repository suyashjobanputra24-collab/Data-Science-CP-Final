import { useEffect, useState } from 'react';
import { api } from '../api/client';
import type { OrderRecord } from '../types/foodops';
import { RiskBadge } from '../components/RiskBadge';

interface RiskQueueResponse {
  queue: OrderRecord[];
  ranking_evaluation: {
    total_test_orders: number;
    baseline_failure_rate: number;
    ranking_metrics: {
      pr_auc_failure: number;
      roc_auc_failure: number;
      brier_delay: number;
      brier_dissatisfaction: number;
      optimal_risk_threshold: number;
      optimal_f1_at_threshold: number;
    };
    calibration_bins: Array<{
      bin: string;
      count: number;
      mean_predicted_delay_prob: number;
      observed_delay_rate: number;
    }>;
    segment_evaluation: {
      traffic?: Array<{ segment: string; orders: number; failure_rate: number; precision_at_20: number; lift_at_20: number }>;
    };
    cutoffs: Record<string, { orders_evaluated_k: number; failures_captured: number; precision_at_k: number; recall_at_k: number; operational_lift: number }>;
  };
  resolution_history: Array<{
    id: number;
    order_id: string;
    actor_email: string;
    previous_status: string;
    new_status: string;
    action_taken: string;
    notes: string;
    created_at: string;
  }>;
}

export function RiskInterventionsPage({ onInspectOrder }: { onInspectOrder: (orderId: string) => void }) {
  const [riskFilter, setRiskFilter] = useState('ALL');
  const [data, setData] = useState<RiskQueueResponse | null>(null);
  const [loading, setLoading] = useState(true);

  function loadQueue(rf: string) {
    setLoading(true);
    api
      .get<RiskQueueResponse>(`/risk-queue?risk_filter=${rf}&limit=50`)
      .then(setData)
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    loadQueue(riskFilter);
  }, [riskFilter]);

  return (
    <div className="space-y-6">
      {/* Ranking Quality Metrics */}
      {data && (
        <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
            <div className="text-xs text-slate-400">Queue PR-AUC</div>
            <div className="text-xl font-bold font-mono text-emerald-300 mt-1">
              {data.ranking_evaluation.ranking_metrics.pr_auc_failure}
            </div>
            <div className="text-[11px] text-slate-400">ROC-AUC: {data.ranking_evaluation.ranking_metrics.roc_auc_failure}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
            <div className="text-xs text-slate-400">Top 10% Precision</div>
            <div className="text-xl font-bold font-mono text-white mt-1">
              {((data.ranking_evaluation.cutoffs['top_10%']?.precision_at_k ?? 0) * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-blue-300">Lift: {data.ranking_evaluation.cutoffs['top_10%']?.operational_lift}x</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
            <div className="text-xs text-slate-400">Top 20% Precision</div>
            <div className="text-xl font-bold font-mono text-white mt-1">
              {((data.ranking_evaluation.cutoffs['top_20%']?.precision_at_k ?? 0) * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-blue-300">Recall@20%: {((data.ranking_evaluation.cutoffs['top_20%']?.recall_at_k ?? 0) * 100).toFixed(1)}%</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
            <div className="text-xs text-slate-400">Optimal Risk Cutoff</div>
            <div className="text-xl font-bold font-mono text-violet-300 mt-1">
              {data.ranking_evaluation.ranking_metrics.optimal_risk_threshold} / 100
            </div>
            <div className="text-[11px] text-slate-400">F1: {data.ranking_evaluation.ranking_metrics.optimal_f1_at_threshold}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-4">
            <div className="text-xs text-slate-400">Brier Calibration</div>
            <div className="text-xl font-bold font-mono text-white mt-1">
              {data.ranking_evaluation.ranking_metrics.brier_delay}
            </div>
            <div className="text-[11px] text-slate-400">Dissat Brier: {data.ranking_evaluation.ranking_metrics.brier_dissatisfaction}</div>
          </div>
        </div>
      )}

      {/* Filter Pills */}
      <div className="flex flex-wrap gap-2">
        {['ALL', 'CRITICAL', 'HIGH', 'MODERATE', 'LOW'].map((rf) => (
          <button
            key={rf}
            onClick={() => setRiskFilter(rf)}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-medium border transition ${
              riskFilter === rf
                ? 'bg-blue-600/20 border-blue-500/50 text-blue-200'
                : 'bg-[#0f172a] border-slate-800 text-slate-400 hover:text-white'
            }`}
          >
            {rf === 'ALL' ? 'All Priority Orders' : `${rf} Risk`}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        {/* Prioritized Queue */}
        <div className="xl:col-span-2 rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h2 className="text-sm font-semibold text-white mb-3">Prioritized Operational Intervention Queue</h2>
          <div className="space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
            {loading ? (
              <div className="text-xs text-slate-400 py-6">Loading queue...</div>
            ) : (
              data?.queue.map((o) => (
                <div
                  key={o.order_id}
                  onClick={() => onInspectOrder(o.order_id)}
                  className="cursor-pointer rounded-lg border border-slate-800 bg-slate-900/60 hover:border-blue-500/50 p-3.5 transition"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-bold text-white">{o.order_id}</span>
                      <span className="text-xs text-slate-400">{o.outlet_name}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                        {o.intervention_status}
                      </span>
                      <RiskBadge category={o.risk_category} score={o.priority_risk_score} />
                    </div>
                  </div>
                  <div className="text-xs text-slate-300 mt-2">{o.recommended_action}</div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Calibration + Resolution History */}
        <div className="space-y-5">
          {data && (
            <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
              <h3 className="text-sm font-semibold text-white mb-3">Delay Probability Calibration Bins</h3>
              <table className="w-full text-left text-xs font-mono">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr><th className="py-1.5">Bin</th><th className="py-1.5">N</th><th className="py-1.5">Pred</th><th className="py-1.5">Actual</th></tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {data.ranking_evaluation.calibration_bins.map((b, i) => (
                    <tr key={i}>
                      <td className="py-1.5 text-slate-300">{b.bin}</td>
                      <td className="py-1.5">{b.count}</td>
                      <td className="py-1.5 text-blue-300">{(b.mean_predicted_delay_prob * 100).toFixed(0)}%</td>
                      <td className="py-1.5 text-emerald-300">{(b.observed_delay_rate * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Resolution History</h3>
            {data?.resolution_history.length === 0 ? (
              <p className="text-xs text-slate-500">No resolutions recorded yet.</p>
            ) : (
              <div className="space-y-2 max-h-64 overflow-y-auto">
                {data?.resolution_history.map((h) => (
                  <div key={h.id} className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 text-xs">
                    <div className="flex justify-between">
                      <span className="font-mono text-blue-300">{h.order_id}</span>
                      <span className="font-mono text-[11px] text-emerald-300">{h.new_status}</span>
                    </div>
                    <div className="text-slate-300 mt-1">{h.action_taken}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5">{h.actor_email}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
