export function RiskBadge({ category, score }: { category?: string | null; score?: number | null }) {
  const s = score ?? 0;
  const label = category || (s >= 70 ? 'CRITICAL RISK' : s >= 50 ? 'HIGH RISK' : s >= 30 ? 'MODERATE RISK' : 'LOW RISK');

  let cls = 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
  if (s >= 70 || label.includes('CRITICAL')) {
    cls = 'bg-rose-500/15 text-rose-300 border-rose-500/30';
  } else if (s >= 50 || label.includes('HIGH')) {
    cls = 'bg-amber-500/15 text-amber-300 border-amber-500/30';
  } else if (s >= 30 || label.includes('MODERATE')) {
    cls = 'bg-blue-500/15 text-blue-300 border-blue-500/30';
  }

  return (
    <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium font-mono ${cls}`}>
      {score !== undefined && score !== null ? `${score.toFixed(0)} · ` : ''}
      {label.replace(' RISK', '')}
    </span>
  );
}

export function PrototypeBanner({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-2.5 rounded-lg border border-blue-500/20 bg-blue-950/25 px-3.5 py-2.5 text-xs text-slate-300">
      <span className="mt-0.5 inline-block h-2 w-2 shrink-0 rounded-full bg-blue-400" />
      <span>{message}</span>
    </div>
  );
}
