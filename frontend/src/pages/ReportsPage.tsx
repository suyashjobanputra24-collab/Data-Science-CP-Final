import React, { useEffect, useState } from 'react';
import { Download, Upload, FileSpreadsheet } from 'lucide-react';
import { api, downloadFile } from '../api/client';

interface UploadResult {
  import_id: number;
  filename: string;
  total_rows: number;
  columns_detected: string[];
  missing_required_columns: string[];
  missing_value_report: Record<string, { missing_count: number; missing_pct: number }>;
  status: string;
  ingested_rows: number;
  preview: Array<Record<string, unknown>>;
}

export function ReportsPage() {
  const [file, setFile] = useState<File | null>(null);
  const [mappingJson, setMappingJson] = useState('{}');
  const [ingest, setIngest] = useState(false);
  const [uploadRes, setUploadRes] = useState<UploadResult | null>(null);
  const [history, setHistory] = useState<Array<{ id: number; filename: string; uploaded_by: string; total_rows: number; status: string; created_at: string }>>([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  function loadHistory() {
    api.get<{ imports: typeof history }>('/data-import/history').then((r) => setHistory(r.imports)).catch(() => {});
  }

  useEffect(() => { loadHistory(); }, []);

  async function handleUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError('');
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('column_mapping_json', mappingJson);
      fd.append('ingest_into_tenant', String(ingest));
      const res = await api.post<UploadResult>('/data-import/upload', fd);
      setUploadRes(res);
      loadHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Export Reports */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold text-white">Executive Reports &amp; Operational Exports</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Download live tenant-scoped PDF executive summaries or CSV order intelligence exports.
          </p>
        </div>
        <div className="flex gap-3">
          <button
            onClick={() => downloadFile('/reports/export/csv', 'foodops_orders_report.csv')}
            className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 hover:bg-slate-800 px-4 py-2 text-xs font-medium text-white"
          >
            <Download className="h-4 w-4 text-blue-400" /> Export Orders CSV
          </button>
          <button
            onClick={() => downloadFile('/reports/export/pdf', 'foodops_executive_report.pdf')}
            className="flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-500 px-4 py-2 text-xs font-semibold text-white"
          >
            <Download className="h-4 w-4" /> Download Executive PDF
          </button>
        </div>
      </div>

      {/* Dataset Upload & Validation */}
      <form onSubmit={handleUpload} className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
        <div className="flex items-center gap-2">
          <FileSpreadsheet className="h-4 w-4 text-violet-400" />
          <h3 className="text-sm font-semibold text-white">Dataset Import, Column Mapping &amp; Validation</h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div>
            <label className="block text-slate-400 mb-1">CSV or Excel File (.csv, .xlsx)</label>
            <input
              type="file"
              accept=".csv,.xlsx,.xls"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-slate-300"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Optional Column Mapping JSON (e.g. {`{"dist": "distance_km"}`})</label>
            <input
              value={mappingJson}
              onChange={(e) => setMappingJson(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-white"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input type="checkbox" checked={ingest} onChange={(e) => setIngest(e.target.checked)} />
            Score with FoodOps ML &amp; ingest valid rows into active tenant
          </label>
          <button
            type="submit"
            disabled={!file || busy}
            className="flex items-center gap-2 rounded-lg bg-violet-600 hover:bg-violet-500 disabled:opacity-40 px-4 py-2 text-xs font-semibold text-white"
          >
            <Upload className="h-4 w-4" /> {busy ? 'Validating...' : 'Validate & Upload'}
          </button>
        </div>

        {error && <div className="text-xs text-rose-400">{error}</div>}
      </form>

      {uploadRes && (
        <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-white">Validation Report: {uploadRes.filename} ({uploadRes.total_rows} rows)</span>
            <span className="font-mono px-2 py-0.5 rounded bg-blue-500/15 text-blue-300">{uploadRes.status}</span>
          </div>
          {uploadRes.missing_required_columns.length > 0 && (
            <div className="text-xs text-amber-300">
              Missing required columns: {uploadRes.missing_required_columns.join(', ')}
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr><th className="py-1.5">Column</th><th className="py-1.5">Missing Count</th><th className="py-1.5">Missing %</th></tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {Object.entries(uploadRes.missing_value_report).map(([col, stats]) => (
                  <tr key={col}>
                    <td className="py-1.5 text-white">{col}</td>
                    <td className="py-1.5">{stats.missing_count}</td>
                    <td className="py-1.5">{stats.missing_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Import History */}
      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Dataset Import History</h3>
        {history.length === 0 ? (
          <p className="text-xs text-slate-500">No dataset uploads recorded for this tenant yet.</p>
        ) : (
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr><th className="py-2">File</th><th className="py-2">Rows</th><th className="py-2">Status</th><th className="py-2">Uploaded By</th><th className="py-2">Time</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {history.map((h) => (
                <tr key={h.id}>
                  <td className="py-2 font-sans text-white">{h.filename}</td>
                  <td className="py-2">{h.total_rows}</td>
                  <td className="py-2 text-blue-300">{h.status}</td>
                  <td className="py-2 font-sans text-slate-400">{h.uploaded_by}</td>
                  <td className="py-2 text-slate-500">{new Date(h.created_at).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
