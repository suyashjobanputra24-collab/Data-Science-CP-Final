import React, { useState } from 'react';
import { ShieldCheck, ChefHat, Building2, ArrowRight, Lock } from 'lucide-react';
import { api, setToken } from '../api/client';
import type { AuthUser } from '../types/foodops';

interface Props {
  onAuthenticated: (user: AuthUser) => void;
}

const DEMO_ACCOUNTS = [
  { label: 'CloudBite Ops Manager', email: 'ops@cloudbite.ai', role: 'ops_manager', org: 'CloudBite Kitchens' },
  { label: 'CloudBite Kitchen Mgr', email: 'kitchen@cloudbite.ai', role: 'kitchen_manager', org: 'CloudBite Kitchens' },
  { label: 'CloudBite Org Admin', email: 'orgadmin@cloudbite.ai', role: 'org_admin', org: 'CloudBite Kitchens' },
  { label: 'CloudBite Analyst', email: 'analyst@cloudbite.ai', role: 'analyst', org: 'CloudBite Kitchens' },
  { label: 'MetroEats Network (Tenant 2)', email: 'ops@metroeats.ai', role: 'org_admin', org: 'MetroEats Network' },
];

export function LoginView({ onAuthenticated }: Props) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('ops@cloudbite.ai');
  const [password, setPassword] = useState('FoodOps@2026');
  const [orgName, setOrgName] = useState('');
  const [fullName, setFullName] = useState('');
  const [envMode, setEnvMode] = useState<'KITCHEN' | 'ENTERPRISE'>('KITCHEN');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      if (mode === 'login') {
        const res = await api.post<{ access_token: string; user: AuthUser }>('/auth/login', { email, password });
        setToken(res.access_token);
        onAuthenticated(res.user);
      } else {
        const res = await api.post<{ access_token: string; user: AuthUser }>('/auth/register', {
          organization_name: orgName,
          environment_mode: envMode,
          full_name: fullName,
          email,
          password,
        });
        setToken(res.access_token);
        onAuthenticated(res.user);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#080d1a] text-slate-100 flex items-center justify-center p-4">
      <div className="w-full max-w-4xl grid grid-cols-1 lg:grid-cols-5 rounded-2xl border border-slate-800 bg-[#0f172a] shadow-2xl overflow-hidden">
        {/* Left Branding Panel */}
        <div className="lg:col-span-2 bg-gradient-to-b from-slate-900 to-[#0b1120] p-8 border-b lg:border-b-0 lg:border-r border-slate-800 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2.5 mb-6">
              <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-blue-600 to-violet-600 flex items-center justify-center font-bold text-white text-sm">
                FO
              </div>
              <div>
                <div className="text-sm font-bold tracking-wide text-white">FOODOPS AI</div>
                <div className="text-[11px] text-slate-400">Operations Intelligence</div>
              </div>
            </div>

            <h1 className="text-2xl font-bold text-white leading-snug mb-3">
              AI-Powered Food Delivery Operations &amp; Risk Intelligence
            </h1>
            <p className="text-sm text-slate-400 leading-relaxed mb-6">
              Unified multi-tenant platform combining gradient-boosted ETA forecasting, 90% Split Conformal bounds, SHAP explainability, demand forecasting, and anomaly detection.
            </p>

            <div className="space-y-3 text-xs text-slate-300">
              <div className="flex items-center gap-2.5">
                <ChefHat className="h-4 w-4 text-blue-400 shrink-0" />
                <span><strong>FoodOps Kitchen:</strong> Prep time, capacity &amp; outlet analytics</span>
              </div>
              <div className="flex items-center gap-2.5">
                <Building2 className="h-4 w-4 text-violet-400 shrink-0" />
                <span><strong>FoodOps Enterprise:</strong> Zone SLA, fleet &amp; network risk</span>
              </div>
              <div className="flex items-center gap-2.5">
                <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0" />
                <span><strong>Tenant-Isolated RBAC:</strong> Org-level data boundaries</span>
              </div>
            </div>
          </div>

          <div className="mt-8 pt-4 border-t border-slate-800 text-[11px] text-slate-500">
            Demo environment seeded with 5,500 canonical prototype records across two isolated tenants.
          </div>
        </div>

        {/* Right Auth Panel */}
        <div className="lg:col-span-3 p-8">
          <div className="flex items-center justify-between mb-6">
            <div>
              <h2 className="text-lg font-semibold text-white">
                {mode === 'login' ? 'Sign in to workspace' : 'Create organization'}
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {mode === 'login' ? 'Access your tenant operations console' : 'Provision a new isolated FoodOps tenant'}
              </p>
            </div>
            <button
              type="button"
              onClick={() => { setMode(mode === 'login' ? 'register' : 'login'); setError(''); }}
              className="text-xs font-medium text-blue-400 hover:text-blue-300"
            >
              {mode === 'login' ? 'Register new org' : 'Back to sign in'}
            </button>
          </div>

          {error && (
            <div className="mb-4 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'register' && (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1">Organization Name</label>
                    <input
                      required
                      value={orgName}
                      onChange={(e) => setOrgName(e.target.value)}
                      placeholder="SpiceRoute Kitchens"
                      className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1">Environment</label>
                    <select
                      value={envMode}
                      onChange={(e) => setEnvMode(e.target.value as 'KITCHEN' | 'ENTERPRISE')}
                      className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none"
                    >
                      <option value="KITCHEN">FoodOps Kitchen</option>
                      <option value="ENTERPRISE">FoodOps Enterprise</option>
                    </select>
                  </div>
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1">Your Name</label>
                  <input
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Operations Lead"
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none"
                  />
                </div>
              </>
            )}

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">Work Email</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">Password</label>
              <input
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2.5 text-sm font-semibold text-white transition"
            >
              <Lock className="h-4 w-4" />
              {loading ? 'Authenticating...' : mode === 'login' ? 'Sign In' : 'Create Organization & Sign In'}
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          {mode === 'login' && (
            <div className="mt-6 pt-5 border-t border-slate-800">
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400 mb-2.5">
                Quick-Fill Demo Accounts (Password: <code className="text-slate-300">FoodOps@2026</code>)
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {DEMO_ACCOUNTS.map((acc) => (
                  <button
                    key={acc.email}
                    type="button"
                    onClick={() => { setEmail(acc.email); setPassword('FoodOps@2026'); }}
                    className={`text-left rounded-lg border px-2.5 py-2 text-xs transition ${
                      email === acc.email
                        ? 'border-blue-500/60 bg-blue-500/10 text-blue-200'
                        : 'border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700'
                    }`}
                  >
                    <div className="font-medium truncate">{acc.label}</div>
                    <div className="text-[11px] text-slate-400 font-mono truncate">{acc.email}</div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
