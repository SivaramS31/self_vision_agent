import React from 'react';
import {
  LayoutDashboard,
  ScanSearch,
  Activity,
  Tags,
  RefreshCw,
  Scale,
  Layers,
  FlaskConical,
  Cpu,
} from 'lucide-react';

export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'classification', label: 'Image Classification', icon: ScanSearch },
  { id: 'drift', label: 'Drift Monitoring', icon: Activity },
  { id: 'active-learning', label: 'Active Learning', icon: Tags },
  { id: 'retraining', label: 'Retraining', icon: RefreshCw },
  { id: 'evaluation', label: 'Model Evaluation', icon: Scale },
  { id: 'models', label: 'Model Versions', icon: Layers },
  { id: 'research', label: 'Research Evaluation', icon: FlaskConical },
];

export default function Sidebar({ activePage, onSelect, health }) {
  const state = health?.workflow_state || 'IDLE';
  const modelVer = health?.active_model_version || 'No model';
  const device = (health?.device || 'cpu').toUpperCase();

  return (
    <aside className="fixed inset-y-0 left-0 z-30 flex w-64 flex-col bg-[#0B1426] text-slate-300 border-r border-slate-800/80">
      {/* Brand */}
      <div className="flex items-center gap-3 px-5 py-5 border-b border-white/10">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-400 ring-1 ring-emerald-500/30">
          <Cpu className="h-5 w-5" />
        </div>
        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold text-white tracking-tight">
            Vision Agent
          </h1>
          <p className="truncate text-[11px] text-slate-400">
            Self-Retraining Framework
          </p>
        </div>
      </div>

      {/* Workflow Status Pill */}
      <div className="mx-4 mt-4 rounded-lg bg-white/[0.04] border border-white/10 px-3 py-2.5">
        <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <span>Agent State</span>
          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-400">
            {device}
          </span>
        </div>
        <div className="mt-1.5 flex items-center gap-2">
          <span
            className={`h-2 w-2 rounded-full ${
              state === 'RETRAINING' || state === 'EVALUATING'
                ? 'bg-amber-400 animate-pulse'
                : state === 'DRIFT_DETECTED' || state === 'DEPLOYMENT_REJECTED'
                ? 'bg-rose-400'
                : state === 'IDLE'
                ? 'bg-slate-400'
                : 'bg-emerald-400'
            }`}
          />
          <span className="truncate text-xs font-medium text-white">
            {state.replace(/_/g, ' ')}
          </span>
        </div>
        <div className="mt-1 text-[11px] text-slate-400">
          Active: <span className="font-mono text-slate-200">{modelVer}</span>
        </div>
      </div>

      {/* Navigation */}
      <nav className="mt-5 flex-1 space-y-1 px-3 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelect(item.id)}
              className={`group flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition ${
                active
                  ? 'bg-emerald-600/20 text-emerald-300 ring-1 ring-emerald-500/30'
                  : 'text-slate-300 hover:bg-white/[0.06] hover:text-white'
              }`}
            >
              <Icon
                className={`h-4 w-4 shrink-0 ${
                  active ? 'text-emerald-400' : 'text-slate-400 group-hover:text-slate-200'
                }`}
              />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Footer */}
      <div className="border-t border-white/10 px-5 py-3.5 text-[11px] text-slate-400">
        <div className="flex items-center justify-between">
          <span>Dataset</span>
          <span className="font-medium uppercase text-slate-200">
            {health?.dataset_name || 'CIFAR-10'}
          </span>
        </div>
        <div className="mt-1 flex items-center justify-between">
          <span>Backbone</span>
          <span className="font-medium text-slate-200">ResNet18</span>
        </div>
      </div>
    </aside>
  );
}
