import React from 'react';
import { Loader2, AlertCircle, Inbox } from 'lucide-react';

export function LoadingState({ message = 'Loading data...' }) {
  return (
    <div className="card p-10 flex flex-col items-center justify-center text-slate-500 gap-2.5">
      <Loader2 className="h-6 w-6 animate-spin text-emerald-600" />
      <p className="text-sm">{message}</p>
    </div>
  );
}

export function EmptyState({ title, description, action, icon: Icon = Inbox }) {
  return (
    <div className="card p-10 flex flex-col items-center justify-center text-center gap-2">
      <div className="flex h-11 w-11 items-center justify-center rounded-full bg-slate-100 text-slate-400">
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="text-sm font-semibold text-slate-800">{title}</h3>
      {description && <p className="max-w-md text-xs text-slate-500">{description}</p>}
      {action && <div className="mt-3">{action}</div>}
    </div>
  );
}

export function ErrorState({ message, onRetry }) {
  return (
    <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 flex items-start gap-3 text-rose-800">
      <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
      <div className="flex-1">
        <p className="text-sm font-semibold">Something went wrong</p>
        <p className="mt-0.5 text-xs text-rose-700">{message}</p>
      </div>
      {onRetry && (
        <button onClick={onRetry} className="btn-secondary text-xs py-1.5 px-3">
          Retry
        </button>
      )}
    </div>
  );
}
