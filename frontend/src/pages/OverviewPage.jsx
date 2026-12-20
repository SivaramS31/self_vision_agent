import React, { useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Database,
  Layers,
  Play,
  RefreshCw,
  ShieldAlert,
  Tags,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { extractError, visionApi } from '../api/client';
import PageHeader from '../components/PageHeader';
import StatCard from '../components/StatCard';
import StatusBadge from '../components/StatusBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/States';
import { useToast } from '../components/Toast';

const PIPELINE_STEPS = [
  'IDLE',
  'MONITORING',
  'DRIFT_DETECTED',
  'SAMPLE_SELECTION',
  'WAITING_FOR_LABELS',
  'RETRAINING',
  'EVALUATING',
  'DEPLOYMENT_APPROVED',
];

const pct = (v) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(1)}%`);

export default function OverviewPage({ onNavigate, onRefreshHealth }) {
  const toast = useToast();
  const [data, setData] = useState(null);
  const [agentState, setAgentState] = useState(null);
  const [logs, setLogs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [trainingInit, setTrainingInit] = useState(false);

  const loadAll = async () => {
    try {
      setError('');
      const [m, a, l] = await Promise.all([
        visionApi.monitoringMetrics(),
        visionApi.agentsStatus(),
        visionApi.logs(12),
      ]);
      setData(m);
      setAgentState(a);
      setLogs(l);
      onRefreshHealth?.();
    } catch (e) {
      setError(extractError(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
    const timer = setInterval(loadAll, 8000);
    return () => clearInterval(timer);
  }, []);

  const handleInitBaseline = async () => {
    try {
      setTrainingInit(true);
      await visionApi.trainInitial({ epochs: 5, batch_size: 64, prepare_data_if_missing: true, background: true });
      toast.success('Initial ResNet18 baseline training started! Track progress on Retraining page.');
      onNavigate('retraining');
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setTrainingInit(false);
    }
  };

  if (loading) return <LoadingState message="Loading overview metrics..." />;
  if (error) return <ErrorState message={error} onRetry={loadAll} />;

  const s = data?.summary || {};
  const modelChart = (data?.model_comparison || []).map((m) => ({
    version: m.version,
    Original: m.orig_test_accuracy != null ? Number((m.orig_test_accuracy * 100).toFixed(1)) : 0,
    Drifted: m.drift_test_accuracy != null ? Number((m.drift_test_accuracy * 100).toFixed(1)) : 0,
  }));
  const driftChart = (data?.drift_series || []).map((d, idx) => ({
    name: d.created_at ? d.created_at.slice(11, 19) : `#${idx + 1}`,
    MMD: Number((d.mmd_score || 0).toFixed(4)),
    JS: Number((d.js_divergence || 0).toFixed(4)),
  }));
  const currState = s.workflow_state || 'IDLE';

  return (
    <div className="space-y-6">
      <PageHeader
        title="Overview Dashboard"
        subtitle="Real-time status of autonomous drift detection, active learning, retraining, and safe deployment."
        actions={
          <>
            <button onClick={loadAll} className="btn-secondary">
              <RefreshCw className="h-4 w-4" /> Refresh
            </button>
            {!s.active_model_version && (
              <button onClick={handleInitBaseline} disabled={trainingInit} className="btn-primary">
                <Play className="h-4 w-4" />
                {trainingInit ? 'Starting...' : 'Train Baseline Model'}
              </button>
            )}
          </>
        }
      />

      {/* Workflow State Machine Bar */}
      <div className="card p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Central Agent Orchestrator Workflow
          </h3>
          <StatusBadge status={currState === 'DEPLOYMENT_REJECTED' ? 'rejected' : currState === 'DRIFT_DETECTED' ? 'warning' : 'success'} label={currState} />
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {PIPELINE_STEPS.map((st, idx) => {
            const active = currState === st || (st === 'DEPLOYMENT_APPROVED' && currState === 'DEPLOYMENT_REJECTED');
            const label = st === 'DEPLOYMENT_APPROVED' && currState === 'DEPLOYMENT_REJECTED' ? 'REJECTED' : st.replace(/_/g, ' ');
            return (
              <React.Fragment key={st}>
                <span
                  className={`rounded-md px-2.5 py-1 text-[11px] font-medium border transition ${
                    active
                      ? currState === 'DEPLOYMENT_REJECTED'
                        ? 'bg-rose-600 text-white border-rose-600'
                        : 'bg-emerald-600 text-white border-emerald-600 shadow-sm'
                      : 'bg-slate-50 text-slate-500 border-slate-200'
                  }`}
                >
                  {label}
                </span>
                {idx < PIPELINE_STEPS.length - 1 && <span className="text-slate-300 text-xs">→</span>}
              </React.Fragment>
            );
          })}
        </div>
        {agentState?.workflow?.last_transition_reason && (
          <p className="mt-2.5 text-xs text-slate-500">{agentState.workflow.last_transition_reason}</p>
        )}
      </div>

      {/* Primary KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Active Deployed Model"
          value={s.active_model_version || 'Not Trained'}
          subtext={s.active_orig_accuracy != null ? `Orig ${pct(s.active_orig_accuracy)} · Drift ${pct(s.active_drift_accuracy)}` : 'Train initial ResNet18'}
          icon={Layers}
          tone="green"
        />
        <StatCard
          label="Baseline Accuracy"
          value={pct(s.baseline_accuracy)}
          subtext={s.current_measured_accuracy != null ? `Current batch: ${pct(s.current_measured_accuracy)}` : 'Awaiting labeled batch'}
          icon={TrendingUp}
          tone="blue"
        />
        <StatCard
          label="Current Drift Score (MMD)"
          value={(s.current_drift_score ?? 0).toFixed(4)}
          subtext={`Severity: ${(s.drift_status || 'none').toUpperCase()}`}
          icon={Activity}
          tone={s.drift_status === 'critical' || s.drift_status === 'high' ? 'rose' : s.drift_status === 'medium' ? 'amber' : 'green'}
        />
        <StatCard
          label="Images Processed"
          value={(s.total_images_processed || 0).toLocaleString()}
          subtext={`Compute: ${(s.device || 'cpu').toUpperCase()}`}
          icon={Database}
          tone="neutral"
        />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Selected for Labeling"
          value={s.images_selected_for_labeling || 0}
          subtext={`${s.images_labeled || 0} labeled · ${s.images_pending_label || 0} pending`}
          icon={Tags}
          tone="amber"
        />
        <StatCard
          label="Retraining Runs"
          value={s.total_retraining_runs || 0}
          subtext="Automated & manual fine-tunes"
          icon={RefreshCw}
          tone="blue"
        />
        <StatCard
          label="Successful Deployments"
          value={s.successful_deployments || 0}
          subtext="Passed policy acceptance gate"
          icon={CheckCircle2}
          tone="green"
        />
        <StatCard
          label="Rejected Candidates"
          value={s.rejected_models || 0}
          subtext="Blocked to prevent regression"
          icon={XCircle}
          tone="rose"
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">Accuracy & Confidence Over Time</h3>
          <p className="text-xs text-slate-500 mb-4">Real measurements logged by the Performance Monitoring Agent</p>
          {data?.monitoring_series?.length ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data.monitoring_series}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="accuracy" name="Measured Accuracy %" stroke="#10b981" strokeWidth={2.5} dot={{ r: 3 }} connectNulls />
                  <Line type="monotone" dataKey="baseline_accuracy" name="Baseline %" stroke="#64748b" strokeDasharray="4 4" strokeWidth={1.5} dot={false} />
                  <Line type="monotone" dataKey="confidence" name="Mean Confidence %" stroke="#0ea5e9" strokeWidth={2} dot={{ r: 2.5 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              title="No monitoring history yet"
              description="Run drift detection or analyze a batch on the Drift Monitoring page to populate accuracy trends."
              icon={TrendingUp}
            />
          )}
        </div>

        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">Drift Score Over Time</h3>
          <p className="text-xs text-slate-500 mb-4">RBF-Kernel MMD and prediction JS divergence</p>
          {driftChart.length ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={driftChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="MMD" name="MMD Score" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="JS" name="JS Divergence" stroke="#6366f1" strokeWidth={2} dot={{ r: 2.5 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              title="No drift events recorded"
              description="Simulate a drifted batch and run drift detection to measure feature distribution shifts."
              icon={ShieldAlert}
            />
          )}
        </div>
      </div>

      {/* Model Comparison & Agent Status */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">Model Version Comparison</h3>
          <p className="text-xs text-slate-500 mb-4">Fixed original vs fixed drifted test accuracy (%)</p>
          {modelChart.length ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modelChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="version" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Original" fill="#0f172a" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Drifted" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState title="No models trained yet" description="Train the initial ResNet18 model to compare versions." icon={Layers} />
          )}
        </div>

        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Modular Agent Fleet (9 Agents)</h3>
          <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
            {(agentState?.agents || []).map((a) => (
              <div key={a.name} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2">
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-800 truncate">{a.name}</p>
                  <p className="text-[11px] text-slate-500 truncate">{a.last_message || a.role}</p>
                </div>
                <StatusBadge status={a.status} />
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Recent Audit Log & Deployment History */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Model Update History</h3>
          {data?.deployment_history?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-left text-slate-500">
                    <th className="py-2 pr-3 font-semibold">Action</th>
                    <th className="py-2 pr-3 font-semibold">Version</th>
                    <th className="py-2 pr-3 font-semibold">Status</th>
                    <th className="py-2 font-semibold">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.deployment_history.slice(0, 6).map((h) => (
                    <tr key={h.id}>
                      <td className="py-2 pr-3 font-medium capitalize text-slate-700">{h.action.replace(/_/g, ' ')}</td>
                      <td className="py-2 pr-3 font-mono text-slate-600">{h.to_version}</td>
                      <td className="py-2 pr-3"><StatusBadge status={h.status} /></td>
                      <td className="py-2 text-slate-400">{h.created_at?.slice(11, 19)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-xs text-slate-500">No deployment events recorded yet.</p>
          )}
        </div>

        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">Recent Agent Activity Log</h3>
          {logs.length ? (
            <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
              {logs.map((l) => (
                <div key={l.id} className="flex items-start gap-2 text-xs border-b border-slate-100 pb-2">
                  <span className="font-mono text-[10px] text-slate-400 shrink-0 mt-0.5">{l.created_at?.slice(11, 19)}</span>
                  <div className="min-w-0 flex-1">
                    <span className="font-semibold text-slate-700">{l.agent_name}</span>
                    <span className="mx-1.5 text-slate-300">·</span>
                    <span className="text-slate-600">{l.message}</span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">No activity logs yet.</p>
          )}
        </div>
      </div>
    </div>
  );
}
