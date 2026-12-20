import React, { useEffect, useState } from 'react';
import { Download, FlaskConical, Play } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { extractError, visionApi } from '../api/client';
import PageHeader from '../components/PageHeader';
import StatusBadge from '../components/StatusBadge';
import { EmptyState } from '../components/States';
import { useToast } from '../components/Toast';

export default function ResearchPage() {
  const toast = useToast();
  const [experiments, setExperiments] = useState([]);
  const [busy, setBusy] = useState(false);

  const [name, setName] = useState('Controlled Drift Adaptation Study');
  const [driftType, setDriftType] = useState('combined');
  const [intensities, setIntensities] = useState('0.4, 0.7');
  const [budget, setBudget] = useState(0.1);
  const [poolSize, setPoolSize] = useState(400);
  const [epochs, setEpochs] = useState(2);

  const load = async () => {
    try {
      const list = await visionApi.experiments();
      setExperiments(list);
    } catch {
      // silent
    }
  };

  useEffect(() => {
    load();
    const timer = setInterval(load, 4000);
    return () => clearInterval(timer);
  }, []);

  const handleRun = async () => {
    try {
      setBusy(true);
      const parsed = intensities
        .split(',')
        .map((x) => parseFloat(x.trim()))
        .filter((x) => !Number.isNaN(x) && x > 0 && x <= 1);
      await visionApi.runExperiment({
        name,
        drift_type: driftType,
        drift_intensities: parsed.length ? parsed : [0.5],
        labeling_budget: Number(budget),
        pool_size: Number(poolSize),
        retrain_epochs: Number(epochs),
        background: true,
      });
      toast.success('4-approach controlled research experiment started! Computing real PyTorch benchmarks...');
      await load();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  const latestCompleted = experiments.find((e) => e.status === 'completed' && e.results?.length);
  const activeExp = latestCompleted || experiments[0];

  const chartData = (activeExp?.results || []).map((r) => ({
    label: `${r.approach.replace('Proposed Self-Retraining Agent', 'Self-Retrain Agent').replace('Periodic Retraining (Full Labels)', 'Periodic (100%)').replace('Active Learning + Retraining', 'AL + Retrain')} (${r.drift_intensity})`,
    OriginalAcc: Number((r.original_accuracy * 100).toFixed(1)),
    DriftedAcc: Number((r.drifted_accuracy * 100).toFixed(1)),
    RecoveryPct: Number((r.accuracy_recovery * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Evaluation & Ablation Study"
        subtitle="Real controlled benchmark comparing Static, Periodic Full-Label Retraining, Active Learning, and the Proposed Self-Retraining Vision Agent."
      />

      {/* Experiment Runner */}
      <div className="card p-5 space-y-4">
        <h3 className="text-sm font-semibold text-slate-900">Launch Controlled Experiment</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-4">
          <div className="md:col-span-2">
            <label className="label-text">Experiment Name</label>
            <input value={name} onChange={(e) => setName(e.target.value)} className="input-field" />
          </div>
          <div>
            <label className="label-text">Drift Type</label>
            <select value={driftType} onChange={(e) => setDriftType(e.target.value)} className="input-field">
              <option value="combined">combined</option>
              <option value="brightness">brightness</option>
              <option value="contrast">contrast</option>
              <option value="gaussian_blur">gaussian blur</option>
              <option value="gaussian_noise">gaussian noise</option>
              <option value="rotation">rotation</option>
              <option value="compression">compression</option>
              <option value="color_shift">color shift</option>
            </select>
          </div>
          <div>
            <label className="label-text">Intensities</label>
            <input value={intensities} onChange={(e) => setIntensities(e.target.value)} className="input-field" placeholder="0.4, 0.7" />
          </div>
          <div>
            <label className="label-text">AL Budget</label>
            <select value={budget} onChange={(e) => setBudget(Number(e.target.value))} className="input-field">
              <option value={0.05}>5%</option>
              <option value={0.1}>10%</option>
              <option value={0.2}>20%</option>
            </select>
          </div>
          <div>
            <label className="label-text">Epochs / Pool</label>
            <div className="flex gap-2">
              <input type="number" min={1} max={10} value={epochs} onChange={(e) => setEpochs(e.target.value)} className="input-field w-16" title="Epochs" />
              <input type="number" min={100} max={2000} step={100} value={poolSize} onChange={(e) => setPoolSize(e.target.value)} className="input-field" title="Pool Size" />
            </div>
          </div>
        </div>
        <div className="flex items-center justify-between flex-wrap gap-3">
          <p className="text-xs text-slate-500">All 4 strategies run sequentially from the identical baseline ResNet18 checkpoint and fixed test sets. Zero fabricated values.</p>
          <button onClick={handleRun} disabled={busy} className="btn-primary">
            <Play className="h-4 w-4" />
            {busy ? 'Starting...' : 'Run 4-Approach Benchmark'}
          </button>
        </div>
      </div>

      {/* Results Charts & Table */}
      {activeExp ? (
        <div className="space-y-6">
          <div className="card p-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-base font-bold text-slate-900">{activeExp.name}</h3>
                <StatusBadge status={activeExp.status} />
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                ID: {activeExp.experiment_id} · Drift: {activeExp.drift_type} · Intensities: {(activeExp.drift_intensities || []).join(', ')} · Budget: {Math.round((activeExp.labeling_budget || 0.1) * 100)}%
              </p>
            </div>
            {activeExp.csv_available && (
              <a href={visionApi.experimentCsvUrl(activeExp.experiment_id)} className="btn-secondary">
                <Download className="h-4 w-4" /> Export CSV Report
              </a>
            )}
          </div>

          {activeExp.status === 'running' && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-800">
              Benchmark is currently executing real PyTorch training & evaluation across all 4 approaches. Results will appear automatically when finished...
            </div>
          )}

          {activeExp.results?.length > 0 && (
            <>
              <div className="card p-5">
                <h4 className="text-sm font-semibold text-slate-900 mb-3">Original vs Drifted Accuracy by Approach (%)</h4>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" tick={{ fontSize: 10 }} interval={0} angle={-12} textAnchor="end" height={60} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="OriginalAcc" name="Original Acc %" fill="#0f172a" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="DriftedAcc" name="Drifted Acc %" fill="#10b981" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="card p-5 overflow-x-auto">
                <h4 className="text-sm font-semibold text-slate-900 mb-3">Measured Research Comparison Table</h4>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-left text-slate-500">
                      <th className="py-2 pr-3">Approach</th>
                      <th className="py-2 pr-3">Intensity</th>
                      <th className="py-2 pr-3">Orig Acc</th>
                      <th className="py-2 pr-3">Drifted Acc</th>
                      <th className="py-2 pr-3">Recovery</th>
                      <th className="py-2 pr-3">Forgetting</th>
                      <th className="py-2 pr-3">Labels Used</th>
                      <th className="py-2 pr-3">Retrain Time</th>
                      <th className="py-2 pr-3">Latency</th>
                      <th className="py-2">Update Gate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {activeExp.results.map((r, i) => (
                      <tr key={i} className={r.approach.startsWith('Proposed') ? 'bg-emerald-50/40 font-medium' : ''}>
                        <td className="py-2 pr-3 text-slate-800">{r.approach}</td>
                        <td className="py-2 pr-3">{r.drift_intensity}</td>
                        <td className="py-2 pr-3">{(r.original_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 pr-3 text-emerald-700 font-semibold">{(r.drifted_accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 pr-3">{(r.accuracy_recovery * 100).toFixed(1)}%</td>
                        <td className="py-2 pr-3">{(r.catastrophic_forgetting * 100).toFixed(2)}%</td>
                        <td className="py-2 pr-3">{r.labeled_samples} ({r.labeling_budget_pct}%)</td>
                        <td className="py-2 pr-3">{r.retraining_time_sec}s</td>
                        <td className="py-2 pr-3">{r.inference_latency_ms} ms</td>
                        <td className="py-2">
                          <StatusBadge status={r.update_accepted ? 'approved' : r.retraining_cycles ? 'rejected' : 'idle'} label={r.update_accepted ? 'Accepted' : r.retraining_cycles ? 'Rejected' : 'Static'} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      ) : (
        <EmptyState
          title="No research experiments run yet"
          description="Click Run 4-Approach Benchmark to execute a real controlled evaluation and export CSV reports."
          icon={FlaskConical}
        />
      )}
    </div>
  );
}
