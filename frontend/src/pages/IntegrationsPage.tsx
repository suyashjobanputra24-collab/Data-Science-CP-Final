import { useEffect, useState } from 'react';
import { Plug } from 'lucide-react';
import { api } from '../api/client';
import { PrototypeBanner } from '../components/RiskBadge';

interface IntegrationItem {
  id: number;
  provider_type: string;
  provider_name: string;
  is_mock: boolean;
  status: string;
  required_env_vars: string[];
  config: Record<string, unknown>;
}

export function IntegrationsPage() {
  const [items, setItems] = useState<IntegrationItem[]>([]);
  const [disclosure, setDisclosure] = useState('');
  const [msg, setMsg] = useState('');

  function load() {
    api.get<{ disclosure: string; integrations: IntegrationItem[] }>('/integrations').then((r) => {
      setDisclosure(r.disclosure);
      setItems(r.integrations);
    });
  }

  useEffect(() => { load(); }, []);

  async function toggleStatus(item: IntegrationItem) {
    setMsg('');
    const next = item.status === 'MOCK_SANDBOX' ? 'READY_FOR_CREDENTIALS' : 'MOCK_SANDBOX';
    try {
      await api.patch(`/integrations/${item.id}`, { status: next });
      load();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : 'Admin role required to change integrations');
    }
  }

  return (
    <div className="space-y-5">
      <PrototypeBanner message={disclosure || 'All integrations run in explicit mock/sandbox mode until backend credentials are provided.'} />
      {msg && <div className="text-xs text-rose-400">{msg}</div>}

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {items.map((item) => (
          <div key={item.id} className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-3 flex flex-col justify-between">
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-mono text-blue-300 uppercase">{item.provider_type}</span>
                <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${
                  item.status === 'MOCK_SANDBOX'
                    ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                    : 'bg-slate-800 text-slate-300 border-slate-700'
                }`}>
                  {item.status} (SIMULATED)
                </span>
              </div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Plug className="h-4 w-4 text-slate-400" />
                {item.provider_name}
              </h3>
              <div className="text-[11px] text-slate-400">
                Required backend env credentials:
                <div className="mt-1 flex flex-wrap gap-1">
                  {item.required_env_vars.map((v) => (
                    <code key={v} className="rounded bg-slate-900 border border-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                      {v}
                    </code>
                  ))}
                </div>
              </div>
            </div>

            <button
              onClick={() => toggleStatus(item)}
              className="mt-3 w-full rounded-lg border border-slate-700 bg-slate-900 hover:bg-slate-800 py-1.5 text-xs text-slate-200 transition"
            >
              Switch to {item.status === 'MOCK_SANDBOX' ? 'Ready for Credentials' : 'Mock Sandbox'}
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
