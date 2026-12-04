import React, { useEffect, useState } from 'react';
import { X, ShieldAlert, CheckCircle2, Clock, Sparkles } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { api } from '../api/client';
import type { OrderRecord, ShapExplanation, StructuredRecommendation } from '../types/foodops';
import { RiskBadge } from './RiskBadge';

interface Props {
  orderId: string | null;
  onClose: () => void;
  onUpdated?: () => void;
}

interface OrderDetailResponse {
  order: OrderRecord;
  shap_explanation: ShapExplanation;
  structured_recommendations: StructuredRecommendation[];
  intervention_history: Array<{
    id: number;
    actor_email: string;
    previous_status: string;
    new_status: string;
    action_taken: string;
    notes: string;
    created_at: string;
  }>;
}

export function OrderDetailDrawer({ orderId, onClose, onUpdated }: Props) {
  const [data, setData] = useState<OrderDetailResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const [newStatus, setNewStatus] = useState('ACKNOWLEDGED');
  const [actionTaken, setActionTaken] = useState('Reviewed kitchen queue & alerted dispatch');
  const [notes, setNotes] = useState('');
  const [saving, setSaving] = useState(false);
  const [saveMsg, setSaveMsg] = useState('');

  useEffect(() => {
    if (!orderId) return;
    setLoading(true);
    setError('');
    setSaveMsg('');
    api
      .get<OrderDetailResponse>(`/orders/${orderId}`)
      .then((res) => {
        setData(res);
        setNewStatus(res.order.intervention_status === 'OPEN' ? 'ACKNOWLEDGED' : res.order.intervention_status);
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load order details'))
      .finally(() => setLoading(false));
  }, [orderId]);

  if (!orderId) return null;

  async function handleIntervene(e: React.FormEvent) {
    e.preventDefault();
    if (!orderId) return;
    setSaving(true);
    setSaveMsg('');
    try {
      await api.post(`/orders/${orderId}/intervene`, {
        new_status: newStatus,
        action_taken: actionTaken,
        notes,
      });
      const refreshed = await api.get<OrderDetailResponse>(`/orders/${orderId}`);
      setData(refreshed);
      setNotes('');
      setSaveMsg('Intervention logged successfully.');
      onUpdated?.();
    } catch (err) {
      setSaveMsg(err instanceof Error ? err.message : 'Could not update status (check RBAC permissions)');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70">
      <div className="w-full max-w-3xl bg-[#0f172a] border-l border-slate-800 h-full overflow-y-auto p-6">
        <div className="flex items-center justify-between border-b border-slate-800 pb-4 mb-5">
          <div>
            <div className="text-xs font-mono text-blue-400">ORDER INTELLIGENCE DETAIL</div>
            <h2 className="text-xl font-bold text-white mt-0.5">{orderId}</h2>
          </div>
          <button onClick={onClose} className="rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:text-white">
            <X className="h-5 w-5" />
          </button>
        </div>

        {loading && <div className="text-sm text-slate-400 py-8">Loading SHAP explanation &amp; order profile...</div>}
        {error && <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-300">{error}</div>}

        {data && !loading && (
          <div className="space-y-6">
            {/* Summary Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                <div className="text-[11px] text-slate-400">Predicted Delivery</div>
                <div className="text-lg font-bold font-mono text-white">{data.order.predicted_delivery_min?.toFixed(1)}m</div>
                <div className="text-[11px] text-slate-400 font-mono">
                  90% CI [{data.order.conformal_lower_min}, {data.order.conformal_upper_min}]m
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                <div className="text-[11px] text-slate-400">Actual / Prep</div>
                <div className="text-lg font-bold font-mono text-white">
                  {data.order.actual_delivery_min ?? '—'}m
                </div>
                <div className="text-[11px] text-slate-400">Prep: {data.order.preparation_time_min}m (Pred {data.order.predicted_prep_min}m)</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                <div className="text-[11px] text-slate-400">Delay / Dissat Risk</div>
                <div className="text-lg font-bold font-mono text-amber-300">
                  {((data.order.delay_probability ?? 0) * 100).toFixed(0)}% / {((data.order.dissatisfaction_probability ?? 0) * 100).toFixed(0)}%
                </div>
                <div className="text-[11px] text-slate-400">{data.order.traffic} · {data.order.weather}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                <div className="text-[11px] text-slate-400">Priority Risk</div>
                <div className="mt-1"><RiskBadge category={data.order.risk_category} score={data.order.priority_risk_score} /></div>
                <div className="text-[11px] text-slate-400 mt-1">{data.order.outlet_name}</div>
              </div>
            </div>

            {data.order.is_anomaly && (
              <div className="flex items-start gap-2.5 rounded-lg border border-rose-500/30 bg-rose-950/25 p-3 text-xs text-rose-200">
                <ShieldAlert className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
                <div>
                  <strong>Isolation Forest Anomaly Detected (Score {data.order.anomaly_score}/100):</strong>{' '}
                  {data.order.anomaly_reason}
                </div>
              </div>
            )}

            {/* Local SHAP Explanation */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-violet-400" />
                  Explainable AI — Individual SHAP Attribution
                </h3>
                <span className="text-[11px] font-mono text-slate-400">
                  Base: {data.shap_explanation.delivery_base_min} min
                </span>
              </div>
              <p className="text-xs text-slate-300 mb-4 leading-relaxed">{data.shap_explanation.narrative}</p>

              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.shap_explanation.delivery_contributions}
                    layout="vertical"
                    margin={{ left: 20, right: 20, top: 5, bottom: 5 }}
                  >
                    <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} unit="m" />
                    <YAxis type="category" dataKey="label" width={150} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                    />
                    <Bar dataKey="impact_min" name="Delivery Time Shift (min)">
                      {data.shap_explanation.delivery_contributions.map((entry, idx) => (
                        <Cell key={idx} fill={entry.impact_min >= 0 ? '#f43f5e' : '#10b981'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Structured AI Recommendations */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
              <h3 className="text-sm font-semibold text-white">AI Action Recommendations (Human-Controlled)</h3>
              {data.structured_recommendations.map((rec, i) => (
                <div key={i} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white">{rec.identified_problem}</span>
                    <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-blue-500/15 text-blue-300">
                      {rec.priority_level}
                    </span>
                  </div>
                  <div className="text-slate-400"><strong>Evidence:</strong> {rec.supporting_evidence}</div>
                  <div className="text-blue-300"><strong>Suggested Action:</strong> {rec.suggested_action}</div>
                  <div className="text-slate-500"><strong>Impact Note:</strong> {rec.expected_impact}</div>
                </div>
              ))}
            </div>

            {/* Intervention Workflow Form */}
            <form onSubmit={handleIntervene} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                Log Operator Intervention
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-slate-400 mb-1">Intervention Status</label>
                  <select
                    value={newStatus}
                    onChange={(e) => setNewStatus(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                  >
                    <option value="OPEN">OPEN</option>
                    <option value="ACKNOWLEDGED">ACKNOWLEDGED</option>
                    <option value="IN_PROGRESS">IN_PROGRESS</option>
                    <option value="RESOLVED">RESOLVED</option>
                    <option value="DISMISSED">DISMISSED</option>
                  </select>
                </div>
                <div>
                  <label className="block text-xs text-slate-400 mb-1">Action Taken</label>
                  <input
                    required
                    value={actionTaken}
                    onChange={(e) => setActionTaken(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                  />
                </div>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Operator Notes</label>
                <input
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Optional resolution notes..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-xs text-emerald-400">{saveMsg}</span>
                <button
                  type="submit"
                  disabled={saving}
                  className="rounded-lg bg-blue-600 hover:bg-blue-500 px-4 py-1.5 text-xs font-semibold text-white"
                >
                  {saving ? 'Saving...' : 'Save Intervention'}
                </button>
              </div>
            </form>

            {/* History */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
              <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
                <Clock className="h-4 w-4 text-slate-400" />
                Resolution History
              </h3>
              {data.intervention_history.length === 0 ? (
                <p className="text-xs text-slate-500">No interventions logged yet for this order.</p>
              ) : (
                <div className="space-y-2">
                  {data.intervention_history.map((h) => (
                    <div key={h.id} className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 text-xs">
                      <div className="flex justify-between text-slate-300">
                        <span><strong>{h.actor_email}</strong> · {h.previous_status} → <span className="text-blue-300">{h.new_status}</span></span>
                        <span className="font-mono text-[11px] text-slate-500">{new Date(h.created_at).toLocaleString()}</span>
                      </div>
                      <div className="text-slate-400 mt-1">{h.action_taken} {h.notes ? `— ${h.notes}` : ''}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
