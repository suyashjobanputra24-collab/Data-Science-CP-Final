import React, { useEffect, useState } from 'react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';
import { Plus } from 'lucide-react';
import { api } from '../api/client';

interface OutletItem {
  id: number;
  code: string;
  name: string;
  brand_name: string;
  city: string;
  zone_name: string;
  hourly_capacity: number;
  sla_target_min: number;
  total_orders: number;
  avg_delivery_min: number;
  avg_prep_min: number;
  avg_rating: number | null;
  avg_risk_score: number;
  sla_breach_pct: number;
  reliability_score: number;
  gross_revenue_inr: number;
}

export function OutletsPage() {
  const [outlets, setOutlets] = useState<OutletItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [showForm, setShowForm] = useState(false);
  const [msg, setMsg] = useState('');
  const [newOutlet, setNewOutlet] = useState({
    code: '',
    name: '',
    city: 'Bengaluru',
    zone_name: '',
    hourly_capacity: 30,
    sla_target_min: 40,
  });

  function loadOutlets() {
    setLoading(true);
    api.get<{ outlets: OutletItem[] }>('/outlets').then((r) => setOutlets(r.outlets)).finally(() => setLoading(false));
  }

  useEffect(() => { loadOutlets(); }, []);

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    setMsg('');
    try {
      await api.post('/outlets', newOutlet);
      setShowForm(false);
      setNewOutlet({ code: '', name: '', city: 'Bengaluru', zone_name: '', hourly_capacity: 30, sla_target_min: 40 });
      loadOutlets();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : 'Failed to create outlet');
    }
  }

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading outlet benchmarking...</div>;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-white">Multi-Outlet Reliability &amp; Performance Comparison</h2>
          <p className="text-xs text-slate-400">Cross-outlet SLA adherence, prep efficiency, and revenue metrics</p>
        </div>
        <button
          onClick={() => setShowForm(!showForm)}
          className="flex items-center gap-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 px-3.5 py-2 text-xs font-semibold text-white"
        >
          <Plus className="h-4 w-4" /> Add Outlet
        </button>
      </div>

      {showForm && (
        <form onSubmit={handleCreate} className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <input required placeholder="Code (e.g. OUT-BLR-WHT)" value={newOutlet.code} onChange={(e) => setNewOutlet({ ...newOutlet, code: e.target.value })} className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            <input required placeholder="Outlet Name" value={newOutlet.name} onChange={(e) => setNewOutlet({ ...newOutlet, name: e.target.value })} className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            <input required placeholder="Zone Name" value={newOutlet.zone_name} onChange={(e) => setNewOutlet({ ...newOutlet, zone_name: e.target.value })} className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            <input required placeholder="City" value={newOutlet.city} onChange={(e) => setNewOutlet({ ...newOutlet, city: e.target.value })} className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            <input type="number" placeholder="Hourly Capacity" value={newOutlet.hourly_capacity} onChange={(e) => setNewOutlet({ ...newOutlet, hourly_capacity: parseInt(e.target.value) || 30 })} className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-white" />
            <button type="submit" className="rounded-lg bg-emerald-600 hover:bg-emerald-500 px-4 py-2 font-semibold text-white">Create Outlet</button>
          </div>
          {msg && <div className="text-xs text-rose-400">{msg}</div>}
        </form>
      )}

      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h3 className="text-sm font-semibold text-white mb-4">Reliability Score vs SLA Breach Rate (%)</h3>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={outlets}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="code" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
              <Bar dataKey="reliability_score" name="Reliability Score (0-100)" fill="#3b82f6" />
              <Bar dataKey="sla_breach_pct" name="SLA Breach %" fill="#f43f5e" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-[#0f172a] overflow-x-auto">
        <table className="w-full text-left text-xs font-mono">
          <thead className="bg-slate-900 border-b border-slate-800 text-slate-400">
            <tr>
              <th className="px-4 py-3">Code / Name</th>
              <th className="px-4 py-3">Brand</th>
              <th className="px-4 py-3">Orders</th>
              <th className="px-4 py-3">Avg Prep</th>
              <th className="px-4 py-3">Avg Deliv</th>
              <th className="px-4 py-3">SLA Breach</th>
              <th className="px-4 py-3">Reliability</th>
              <th className="px-4 py-3">Gross Rev</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {outlets.map((o) => (
              <tr key={o.id} className="hover:bg-slate-900/60">
                <td className="px-4 py-2.5 font-sans">
                  <div className="font-medium text-white">{o.name}</div>
                  <div className="text-[11px] text-slate-500 font-mono">{o.code} · {o.zone_name}</div>
                </td>
                <td className="px-4 py-2.5 font-sans text-slate-300">{o.brand_name}</td>
                <td className="px-4 py-2.5">{o.total_orders.toLocaleString()}</td>
                <td className="px-4 py-2.5">{o.avg_prep_min}m</td>
                <td className="px-4 py-2.5">{o.avg_delivery_min}m</td>
                <td className="px-4 py-2.5 text-amber-300">{o.sla_breach_pct}%</td>
                <td className="px-4 py-2.5 text-emerald-300">{o.reliability_score}/100</td>
                <td className="px-4 py-2.5">₹{o.gross_revenue_inr.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
