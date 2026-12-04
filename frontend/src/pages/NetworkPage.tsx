import { useEffect, useState } from 'react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';
import { MapPin } from 'lucide-react';
import { api } from '../api/client';
import { PrototypeBanner } from '../components/RiskBadge';

interface NetworkResponse {
  disclosure: string;
  zones: Array<{ zone_name: string; order_count: number; avg_delivery_min: number; avg_distance_km: number; delay_rate_pct: number; avg_risk_score: number }>;
  traffic_impact: Array<{ traffic: string; order_count: number; avg_delivery_min: number; delay_rate_pct: number }>;
  distance_bands: Array<{ band: string; orders: number; avg_delivery_min: number; delay_rate_pct: number }>;
  couriers: Array<{ courier_id: string; deliveries: number; avg_rating: number; avg_delivery_min: number; on_time_pct: number }>;
  hub_points: Array<{ label: string; zone: string; lat: number; lng: number; capacity: number }>;
  drop_points: Array<{ order_id: string; zone: string; lat: number; lng: number; risk_score: number; delayed: boolean }>;
}

export function NetworkPage() {
  const [data, setData] = useState<NetworkResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.get<NetworkResponse>('/delivery-network').then(setData).finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-400 py-8">Loading delivery network analytics...</div>;
  if (!data) return null;

  // Normalize lat/lng coordinates to an SVG viewport (0..600 x 0..320)
  const allPts = [
    ...data.hub_points.map((h) => ({ lat: h.lat, lng: h.lng })),
    ...data.drop_points.map((d) => ({ lat: d.lat, lng: d.lng })),
  ];
  const minLat = Math.min(...allPts.map((p) => p.lat));
  const maxLat = Math.max(...allPts.map((p) => p.lat));
  const minLng = Math.min(...allPts.map((p) => p.lng));
  const maxLng = Math.max(...allPts.map((p) => p.lng));

  const projectX = (lng: number) => 40 + ((lng - minLng) / Math.max(0.001, maxLng - minLng)) * 520;
  const projectY = (lat: number) => 280 - ((lat - minLat) / Math.max(0.001, maxLat - minLat)) * 240;

  return (
    <div className="space-y-6">
      <PrototypeBanner message={data.disclosure} />

      {/* Spatial Zone Map + Zone Comparison */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <MapPin className="h-4 w-4 text-blue-400" />
              Delivery Zone Spatial Plot (Hubs &amp; Order Drop Density)
            </h2>
            <span className="text-[11px] font-mono text-slate-400">Blue=Hub · Red=Delayed · Green=On-Time</span>
          </div>
          <svg viewBox="0 0 600 320" className="w-full h-72 rounded-lg border border-slate-800 bg-[#080d1a]">
            {/* Grid */}
            {[60, 120, 180, 240].map((y) => (
              <line key={y} x1="0" y1={y} x2="600" y2={y} stroke="#1e293b" strokeWidth="1" />
            ))}
            {[120, 240, 360, 480].map((x) => (
              <line key={x} x1={x} y1="0" x2={x} y2="320" stroke="#1e293b" strokeWidth="1" />
            ))}
            {/* Order drop points */}
            {data.drop_points.map((d) => (
              <circle
                key={d.order_id}
                cx={projectX(d.lng)}
                cy={projectY(d.lat)}
                r={d.risk_score >= 70 ? 4.5 : 3}
                fill={d.delayed ? '#f43f5e' : '#10b981'}
                fillOpacity={0.65}
              >
                <title>{`${d.order_id} (${d.zone}) Risk: ${d.risk_score}`}</title>
              </circle>
            ))}
            {/* Outlet Hubs */}
            {data.hub_points.map((h) => (
              <g key={h.label}>
                <circle cx={projectX(h.lng)} cy={projectY(h.lat)} r={8} fill="#3b82f6" stroke="#ffffff" strokeWidth={2} />
                <text x={projectX(h.lng) + 11} y={projectY(h.lat) + 4} fill="#e2e8f0" fontSize="10" fontFamily="monospace">
                  {h.zone}
                </text>
              </g>
            ))}
          </svg>
        </div>

        {/* Traffic Impact Chart */}
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h2 className="text-sm font-semibold text-white mb-3">Traffic Condition Impact on Delivery Duration &amp; Delay %</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.traffic_impact}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="traffic" tick={{ fill: '#94a3b8', fontSize: 12 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} />
                <Bar dataKey="avg_delivery_min" name="Avg Delivery (min)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="delay_rate_pct" name="SLA Breach Rate (%)" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Zones + Distance Bands + Couriers */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Zone-Level Performance &amp; Delay Hotspots</h3>
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr><th className="py-2">Zone</th><th className="py-2">Orders</th><th className="py-2">Avg Dist</th><th className="py-2">Avg Time</th><th className="py-2">Delay %</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.zones.map((z) => (
                <tr key={z.zone_name}>
                  <td className="py-2 font-sans text-white">{z.zone_name}</td>
                  <td className="py-2">{z.order_count}</td>
                  <td className="py-2">{z.avg_distance_km} km</td>
                  <td className="py-2">{z.avg_delivery_min}m</td>
                  <td className="py-2 text-rose-300">{z.delay_rate_pct}%</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h4 className="text-xs font-semibold text-slate-300 mt-5 mb-2">Distance-to-Delivery Scaling</h4>
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr><th className="py-1.5">Distance Band</th><th className="py-1.5">Orders</th><th className="py-1.5">Avg Time</th><th className="py-1.5">Delay %</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.distance_bands.map((b) => (
                <tr key={b.band}>
                  <td className="py-1.5 text-white">{b.band}</td>
                  <td className="py-1.5">{b.orders}</td>
                  <td className="py-1.5">{b.avg_delivery_min}m</td>
                  <td className="py-1.5 text-amber-300">{b.delay_rate_pct}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Delivery Partner Analytics (Top Fleet Cohort)</h3>
          <div className="overflow-x-auto max-h-80 overflow-y-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr><th className="py-2">Courier ID</th><th className="py-2">Trips</th><th className="py-2">Rating</th><th className="py-2">Avg ETA</th><th className="py-2">On-Time %</th></tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.couriers.map((c) => (
                  <tr key={c.courier_id}>
                    <td className="py-2 text-blue-300">{c.courier_id}</td>
                    <td className="py-2">{c.deliveries}</td>
                    <td className="py-2">{c.avg_rating} ★</td>
                    <td className="py-2">{c.avg_delivery_min}m</td>
                    <td className="py-2 text-emerald-300">{c.on_time_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
