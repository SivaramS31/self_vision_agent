import React, { useEffect, useState } from 'react';
import { Database, Layers, Play, RefreshCw, Zap } from 'lucide-react';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { extractError, visionApi } from '../api/client';
import PageHeader from '../components/PageHeader';
import StatCard from '../components/StatCard';
import StatusBadge from '../components/StatusBadge';
import { EmptyState } from '../components/States';
import { useToast } from '../components/Toast';

export default function RetrainingPage() {
  const toast = useToast();
  const [status, setStatus] = useState(null);
  const [busy, setBusy] = useState(false);

  const [epochs, setEpochs] = useState(3);
  const [batchSize, setBatchSize] = useState(64);
  const [learningRate, setLearningRate] = useState(0.00025);
  const [replayRatio, setReplayRatio] = useState(0.5);
  const [freezeBackbone, setFreezeBackbone] = useState(false);

  const load = async () => {
    try {
      const s = await visionApi.retrainingStatus();
      setStatus(s);
    } catch {
      // silent
    }
  };

  useEffect(() => {
    load();
    const timer = setInterval(load, 2500);
    return () => clearInterval(timer);
  }, []);

  const startManual = async (autoDeploy = false) => {
    try {
      setBusy(true);
      await visionApi.startRetraining({
        epochs: Number(epochs),
        batch_size: Number(batchSize),
        learning_rate: Number(learningRate),
        replay_ratio: Number(replayRatio),
        freeze_backbone: freezeBackbone,
        auto_evaluate: true,
        auto_deploy: autoDeploy,
        trigger_source: autoDeploy ? 'automatic_pipeline' : 'manual',
        background: true,
      });
      toast.success(autoDeploy ? 'Autonomous retrain -> evaluate -> deploy pipeline started!' : 'Manual retraining started!');
      await load();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  const startInitial = async () => {
    try {
      setBusy(true);
      await visionApi.trainInitial({ epochs: 5, batch_size: 64, prepare_data_if_missing: true, background: true });
      toast.success('Initial baseline ResNet18 training started!');
      await load();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  const run = status?.latest_run;
  const ds = status?.dataset_summary || {};
  const isRunning = Boolean(status?.is_running);

  const curveData = (run?.train_loss_history || []).map((loss, idx) => ({
    epoch: `Ep ${idx + 1}`,
    Loss: Number(loss.toFixed(4)),
    ValAcc: run?.val_acc_history?.[idx] != null ? Number((run.val_acc_history[idx] * 100).toFixed(2)) : null,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Retraining Pipeline"
        subtitle="Combine verified newly labeled samples with stratified original replay data to fine-tune ResNet18 without catastrophic forgetting."
        actions={
          !status?.active_model_version && (
            <button onClick={startInitial} disabled={busy || isRunning} className="btn-primary">
              <Play className="h-4 w-4" /> Train Initial Baseline
            </button>
          )
        }
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Current Champion" value={status?.active_model_version || 'None'} icon={Layers} tone="green" />
        <StatCard label="Verified New Labels" value={ds.unique_labeled_count || 0} subtext={`${ds.pending_queue_count || 0} pending review`} icon={Database} tone="blue" />
        <StatCard label="Latest Candidate" value={run?.model_version || '—'} subtext={run ? `Status: ${run.status}` : 'No run yet'} tone={isRunning ? 'amber' : 'neutral'} />
        <StatCard label="Job Progress" value={`${Math.round(run?.progress_pct || 0)}%`} subtext={run ? `Epoch ${run.current_epoch}/${run.epochs}` : 'Idle'} icon={RefreshCw} tone={isRunning ? 'amber' : 'green'} />
      </div>

      {/* Config Panel */}
      <div className="card p-5 space-y-4">
        <h3 className="text-sm font-semibold text-slate-900">Retraining Configuration</h3>
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <div>
            <label className="label-text">Epochs</label>
            <input type="number" min={1} max={50} value={epochs} onChange={(e) => setEpochs(e.target.value)} className="input-field" />
          </div>
          <div>
            <label className="label-text">Batch Size</label>
            <input type="number" min={16} max={256} step={16} value={batchSize} onChange={(e) => setBatchSize(e.target.value)} className="input-field" />
          </div>
          <div>
            <label className="label-text">Learning Rate</label>
            <input type="number" min={0.00001} max={0.01} step={0.00005} value={learningRate} onChange={(e) => setLearningRate(e.target.value)} className="input-field" />
          </div>
          <div>
            <label className="label-text">Replay Ratio ({Math.round(replayRatio * 100)}%)</label>
            <input type="range" min={0.1} max={1.0} step={0.1} value={replayRatio} onChange={(e) => setReplayRatio(e.target.value)} className="w-full accent-emerald-600 mt-2.5" />
          </div>
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 pt-5 cursor-pointer">
            <input type="checkbox" checked={freezeBackbone} onChange={(e) => setFreezeBackbone(e.target.checked)} className="rounded accent-emerald-600 h-4 w-4" />
            Freeze early layers
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <button onClick={() => startManual(false)} disabled={busy || isRunning || !status?.active_model_version} className="btn-secondary">
            <RefreshCw className={`h-4 w-4 ${isRunning ? 'animate-spin' : ''}`} />
            Start Manual Retraining
          </button>
          <button onClick={() => startManual(true)} disabled={busy || isRunning || !status?.active_model_version} className="btn-primary">
            <Zap className="h-4 w-4" />
            Auto Retrain → Evaluate → Safe Deploy
          </button>
        </div>
      </div>

      {/* Live Progress */}
      {run && (
        <div className="card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Training Run <span className="font-mono text-slate-600">{run.run_id}</span>
              </h3>
              <p className="text-xs text-slate-500">
                Type: {run.run_type} · Device: {(run.device || 'cpu').toUpperCase()} · Dataset: {run.dataset_version || '—'} · Total Samples: {run.total_train_samples || 0}
              </p>
            </div>
            <StatusBadge status={run.status} />
          </div>
          <div className="h-2.5 w-full rounded-full bg-slate-100 overflow-hidden">
            <div
              className={`h-full transition-all duration-300 ${run.status === 'failed' ? 'bg-rose-500' : 'bg-emerald-500'}`}
              style={{ width: `${Math.min(100, Math.max(0, run.progress_pct || 0))}%` }}
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2">
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">Training Loss & Validation Accuracy</h4>
              {curveData.length ? (
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={curveData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                      <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
                      <YAxis yAxisId="right" orientation="right" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Line yAxisId="left" type="monotone" dataKey="Loss" stroke="#f59e0b" strokeWidth={2.5} />
                      <Line yAxisId="right" type="monotone" dataKey="ValAcc" name="Val Accuracy %" stroke="#10b981" strokeWidth={2.5} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-xs text-slate-500 py-8">Waiting for first epoch to complete...</p>
              )}
            </div>
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">Live Training Logs</h4>
              <div className="rounded-lg bg-[#0B1426] text-emerald-300 font-mono text-[11px] p-3 h-60 overflow-y-auto space-y-1">
                {(run.logs || []).length ? (
                  run.logs.map((line, i) => <div key={i}>{line}</div>)
                ) : (
                  <div className="text-slate-400">Initializing worker...</div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Recent Runs Table */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Training Run History</h3>
        {status?.recent_runs?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-left text-slate-500">
                  <th className="py-2 pr-3">Run ID</th>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2 pr-3">Output Model</th>
                  <th className="py-2 pr-3">New / Replay</th>
                  <th className="py-2 pr-3">Duration</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {status.recent_runs.map((r) => (
                  <tr key={r.run_id}>
                    <td className="py-2 pr-3 font-mono text-slate-700">{r.run_id}</td>
                    <td className="py-2 pr-3 capitalize">{r.run_type}</td>
                    <td className="py-2 pr-3 font-mono font-semibold text-slate-800">{r.model_version || '—'}</td>
                    <td className="py-2 pr-3">{r.new_labeled_samples} / {r.replay_samples}</td>
                    <td className="py-2 pr-3">{r.duration_sec != null ? `${r.duration_sec}s` : '—'}</td>
                    <td className="py-2"><StatusBadge status={r.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="No training runs yet" description="Start initial baseline training to create v1.0.0." icon={RefreshCw} />
        )}
      </div>
    </div>
  );
}
