import React from 'react';

const TONES = {
  // Severity
  none: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  low: 'bg-sky-50 text-sky-700 border-sky-200',
  medium: 'bg-amber-50 text-amber-700 border-amber-200',
  high: 'bg-orange-50 text-orange-700 border-orange-200',
  critical: 'bg-rose-50 text-rose-700 border-rose-200',
  // Decisions & statuses
  approved: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  deployed: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  success: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  completed: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  champion: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  baseline: 'bg-sky-50 text-sky-700 border-sky-200',
  challenger: 'bg-indigo-50 text-indigo-700 border-indigo-200',
  trained: 'bg-slate-100 text-slate-700 border-slate-200',
  superseded: 'bg-slate-100 text-slate-600 border-slate-200',
  archived: 'bg-slate-100 text-slate-600 border-slate-200',
  rejected: 'bg-rose-50 text-rose-700 border-rose-200',
  failed: 'bg-rose-50 text-rose-700 border-rose-200',
  error: 'bg-rose-50 text-rose-700 border-rose-200',
  rolled_back: 'bg-amber-50 text-amber-700 border-amber-200',
  warning: 'bg-amber-50 text-amber-700 border-amber-200',
  running: 'bg-amber-50 text-amber-700 border-amber-200',
  pending: 'bg-amber-50 text-amber-700 border-amber-200',
  labeled: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  skipped: 'bg-slate-100 text-slate-500 border-slate-200',
  info: 'bg-sky-50 text-sky-700 border-sky-200',
  ready: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  idle: 'bg-slate-100 text-slate-600 border-slate-200',
};

export default function StatusBadge({ status, label }) {
  const key = String(status || 'idle').toLowerCase();
  const cls = TONES[key] || 'bg-slate-100 text-slate-700 border-slate-200';
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide whitespace-nowrap ${cls}`}
    >
      {(label || String(status || 'idle')).replace(/_/g, ' ')}
    </span>
  );
}
