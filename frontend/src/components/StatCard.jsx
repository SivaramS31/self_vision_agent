import React from 'react';

export default function StatCard({ label, value, subtext, icon: Icon, tone = 'neutral' }) {
  const iconTone = {
    neutral: 'bg-slate-100 text-slate-600',
    green: 'bg-emerald-50 text-emerald-600',
    amber: 'bg-amber-50 text-amber-600',
    rose: 'bg-rose-50 text-rose-600',
    blue: 'bg-sky-50 text-sky-600',
  }[tone];

  return (
    <div className="card p-4 flex items-start justify-between gap-3">
      <div className="min-w-0">
        <p className="text-xs font-medium text-slate-500 truncate">{label}</p>
        <p className="mt-1.5 text-2xl font-bold tracking-tight text-slate-900 truncate">
          {value}
        </p>
        {subtext && <p className="mt-1 text-xs text-slate-500 truncate">{subtext}</p>}
      </div>
      {Icon && (
        <div className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ${iconTone}`}>
          <Icon className="h-5 w-5" />
        </div>
      )}
    </div>
  );
}
