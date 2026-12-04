import React, { useEffect, useState } from 'react';
import { KeyRound, UserPlus, Shield } from 'lucide-react';
import { api } from '../api/client';

interface AdminPayload {
  organization: { id: number; name: string; slug: string; environment_mode: string; plan_tier: string };
  users: Array<{ id: number; email: string; full_name: string; role: string; is_active: boolean }>;
  api_keys: Array<{ id: number; name: string; key_prefix: string; scopes: string; is_active: boolean; created_by: string }>;
  audit_logs: Array<{ id: number; actor_email: string; actor_role: string; action: string; resource: string; created_at: string }>;
}

export function SettingsPage() {
  const [data, setData] = useState<AdminPayload | null>(null);
  const [newKeyName, setNewKeyName] = useState('');
  const [createdKey, setCreatedKey] = useState('');
  const [newUser, setNewUser] = useState({ full_name: '', email: '', password: '', role: 'analyst' });
  const [msg, setMsg] = useState('');

  function load() {
    api.get<AdminPayload>('/admin/organization').then(setData).catch(() => {});
  }

  useEffect(() => { load(); }, []);

  async function handleCreateKey(e: React.FormEvent) {
    e.preventDefault();
    setMsg('');
    try {
      const res = await api.post<{ plaintext_key_once: string }>('/admin/api-keys', { name: newKeyName });
      setCreatedKey(res.plaintext_key_once);
      setNewKeyName('');
      load();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : 'Admin permission required');
    }
  }

  async function handleCreateUser(e: React.FormEvent) {
    e.preventDefault();
    setMsg('');
    try {
      await api.post('/admin/users', newUser);
      setNewUser({ full_name: '', email: '', password: '', role: 'analyst' });
      load();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : 'Admin permission required');
    }
  }

  if (!data) return <div className="text-sm text-slate-400 py-8">Loading tenant administration...</div>;

  return (
    <div className="space-y-6">
      {msg && <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-300">{msg}</div>}

      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 grid grid-cols-1 sm:grid-cols-4 gap-4 text-xs">
        <div><div className="text-slate-400">Organization</div><div className="text-sm font-semibold text-white mt-1">{data.organization.name}</div></div>
        <div><div className="text-slate-400">Tenant Slug</div><div className="font-mono text-blue-300 mt-1">{data.organization.slug}</div></div>
        <div><div className="text-slate-400">Environment Mode</div><div className="font-mono text-violet-300 mt-1">{data.organization.environment_mode}</div></div>
        <div><div className="text-slate-400">Plan Tier</div><div className="font-mono text-emerald-300 mt-1">{data.organization.plan_tier}</div></div>
      </div>

      {/* Users & RBAC */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <UserPlus className="h-4 w-4 text-blue-400" /> Team Members &amp; RBAC Roles
          </h3>
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400 font-mono">
              <tr><th className="py-1.5">Name</th><th className="py-1.5">Email</th><th className="py-1.5">Role</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.users.map((u) => (
                <tr key={u.id}>
                  <td className="py-2 text-white">{u.full_name}</td>
                  <td className="py-2 font-mono text-slate-400">{u.email}</td>
                  <td className="py-2 font-mono text-violet-300">{u.role}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <form onSubmit={handleCreateUser} className="pt-3 border-t border-slate-800 grid grid-cols-2 gap-2 text-xs">
            <input required placeholder="Full name" value={newUser.full_name} onChange={(e) => setNewUser({ ...newUser, full_name: e.target.value })} className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-white" />
            <input required type="email" placeholder="Email" value={newUser.email} onChange={(e) => setNewUser({ ...newUser, email: e.target.value })} className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-white" />
            <input required type="password" placeholder="Temp password" value={newUser.password} onChange={(e) => setNewUser({ ...newUser, password: e.target.value })} className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-white" />
            <select value={newUser.role} onChange={(e) => setNewUser({ ...newUser, role: e.target.value })} className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-white">
              <option value="analyst">analyst</option>
              <option value="kitchen_manager">kitchen_manager</option>
              <option value="ops_manager">ops_manager</option>
              <option value="org_admin">org_admin</option>
            </select>
            <button type="submit" className="col-span-2 rounded bg-blue-600 hover:bg-blue-500 py-1.5 font-semibold text-white">
              Invite User (Org Admin Only)
            </button>
          </form>
        </div>

        {/* API Keys */}
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-violet-400" /> Tenant API Keys
          </h3>
          <div className="space-y-2">
            {data.api_keys.map((k) => (
              <div key={k.id} className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 text-xs flex justify-between">
                <div>
                  <div className="font-medium text-white">{k.name}</div>
                  <div className="font-mono text-slate-400 text-[11px]">{k.key_prefix}••••••••</div>
                </div>
                <span className="font-mono text-[11px] text-emerald-300">{k.is_active ? 'ACTIVE' : 'REVOKED'}</span>
              </div>
            ))}
          </div>

          {createdKey && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/30 p-3 text-xs">
              <div className="text-emerald-300 font-semibold">Copy API Key Now (Shown Once):</div>
              <code className="block mt-1 font-mono text-white break-all">{createdKey}</code>
            </div>
          )}

          <form onSubmit={handleCreateKey} className="flex gap-2 text-xs pt-2 border-t border-slate-800">
            <input required placeholder="Key label (e.g. POS Webhook)" value={newKeyName} onChange={(e) => setNewKeyName(e.target.value)} className="flex-1 rounded border border-slate-700 bg-slate-900 px-3 py-1.5 text-white" />
            <button type="submit" className="rounded bg-violet-600 hover:bg-violet-500 px-4 py-1.5 font-semibold text-white">Generate Key</button>
          </form>
        </div>
      </div>

      {/* Audit Logs */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
          <Shield className="h-4 w-4 text-emerald-400" /> Tenant Security &amp; Operations Audit Trail
        </h3>
        <div className="overflow-x-auto max-h-64 overflow-y-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr><th className="py-1.5">Actor</th><th className="py-1.5">Role</th><th className="py-1.5">Action</th><th className="py-1.5">Resource</th><th className="py-1.5">Timestamp</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.audit_logs.map((l) => (
                <tr key={l.id}>
                  <td className="py-1.5 text-white">{l.actor_email}</td>
                  <td className="py-1.5 text-violet-300">{l.actor_role}</td>
                  <td className="py-1.5 text-blue-300">{l.action}</td>
                  <td className="py-1.5 text-slate-400">{l.resource}</td>
                  <td className="py-1.5 text-slate-500">{new Date(l.created_at).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
