import React, { useEffect, useState } from 'react';
import { Layers, RotateCcw, Rocket } from 'lucide-react';
import { extractError, visionApi } from '../api/client';
import PageHeader from '../components/PageHeader';
import StatusBadge from '../components/StatusBadge';
import { EmptyState } from '../components/States';
import { useToast } from '../components/Toast';

const fmtPct = (v) => (v == null ? '—' : `${(v * 100).toFixed(2)}%`);

export default function ModelsPage({ onRefreshHealth }) {
  const toast = useToast();
  const [models, setModels] = useState([]);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    try {
      const res = await visionApi.listModels();
      setModels(res.models || []);
      setHistory(res.deployment_history || []);
      onRefreshHealth?.();
    } catch (e) {
      toast.error(extractError(e));
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleDeploy = async (version, force = false) => {
    try {
      setBusy(true);
      const res = await visionApi.deployModel({ version, force, reason: force ? 'Operator override deployment' : 'Approved deployment' });
      toast[res.status === 'rejected' ? 'warning' : 'success'](
        res.status === 'rejected' ? `Rejected ${version}: ${res.reasons?.[0]}` : `Deployed ${version} safely!`
      );
      await load();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRollback = async (targetVersion = null) => {
    try {
      setBusy(true);
      const res = await visionApi.rollbackModel({ target_version: targetVersion });
      toast.warning(`Rolled back to ${res.active_version}`);
      await load();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Version Management"
        subtitle="Audit trained ResNet18 checkpoints, inspect rejected candidates, and perform atomic rollback."
        actions={
          <button onClick={() => handleRollback()} disabled={busy || models.length < 2} className="btn-secondary">
            <RotateCcw className="h-4 w-4" /> Rollback to Previous
          </button>
        }
      />

      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Registered Model Versions</h3>
        {models.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-left text-slate-500">
                  <th className="py-2 pr-3">Version</th>
                  <th className="py-2 pr-3">Role</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Dataset</th>
                  <th className="py-2 pr-3">Orig Acc</th>
                  <th className="py-2 pr-3">Drift Acc</th>
                  <th className="py-2 pr-3">Latency</th>
                  <th className="py-2 pr-3">Created</th>
                  <th className="py-2 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {models.map((m) => (
                  <tr key={m.version} className={m.is_active ? 'bg-emerald-50/40' : ''}>
                    <td className="py-2.5 pr-3 font-mono font-bold text-slate-900">
                      {m.version}
                      {m.is_active && <span className="ml-2 rounded bg-emerald-600 px-1.5 py-0.5 text-[9px] text-white font-sans">ACTIVE</span>}
                    </td>
                    <td className="py-2.5 pr-3"><StatusBadge status={m.role} /></td>
                    <td className="py-2.5 pr-3"><StatusBadge status={m.deployment_status} /></td>
                    <td className="py-2.5 pr-3 font-mono text-slate-500">{m.dataset_version || '—'}</td>
                    <td className="py-2.5 pr-3 font-semibold">{fmtPct(m.orig_test_accuracy)}</td>
                    <td className="py-2.5 pr-3 font-semibold text-emerald-700">{fmtPct(m.drift_test_accuracy)}</td>
                    <td className="py-2.5 pr-3">{m.avg_latency_ms != null ? `${m.avg_latency_ms.toFixed(1)} ms` : '—'}</td>
                    <td className="py-2.5 pr-3 text-slate-400">{m.created_at?.slice(0, 16).replace('T', ' ')}</td>
                    <td className="py-2.5 text-right whitespace-nowrap">
                      {!m.is_active && (
                        <div className="inline-flex gap-1.5">
                          <button onClick={() => handleDeploy(m.version, false)} disabled={busy} className="btn-primary py-1 px-2.5 text-xs">
                            <Rocket className="h-3 w-3" /> Deploy
                          </button>
                          {m.deployment_status === 'superseded' || m.deployment_status === 'rolled_back' ? (
                            <button onClick={() => handleRollback(m.version)} disabled={busy} className="btn-secondary py-1 px-2.5 text-xs">
                              <RotateCcw className="h-3 w-3" /> Restore
                            </button>
                          ) : null}
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="No model versions found" description="Train the initial baseline model to populate the registry." icon={Layers} />
        )}
      </div>

      {/* Deployment History */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Deployment & Rejection Audit History</h3>
        {history.length ? (
          <div className="space-y-2">
            {history.map((h) => (
              <div key={h.id} className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 rounded-lg border border-slate-100 bg-slate-50 px-3.5 py-2.5 text-xs">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <span className="font-semibold capitalize text-slate-800">{h.action.replace(/_/g, ' ')}</span>
                    <span className="font-mono text-slate-500">{h.from_version || 'NONE'} → {h.to_version}</span>
                    <StatusBadge status={h.status} />
                  </div>
                  {h.reasons?.length > 0 && <p className="text-slate-500">{h.reasons.join(' ')}</p>}
                </div>
                <span className="text-slate-400 whitespace-nowrap">{h.created_at?.slice(0, 19).replace('T', ' ')}</span>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-slate-500">No deployment events recorded yet.</p>
        )}
      </div>
    </div>
  );
}
