import React, { useEffect, useState } from 'react';
import { Activity, Play, ShieldAlert, Sliders } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { extractError, visionApi } from '../api/client';
import PageHeader from '../components/PageHeader';
import StatCard from '../components/StatCard';
import StatusBadge from '../components/StatusBadge';
import { EmptyState } from '../components/States';
import { useToast } from '../components/Toast';

const DRIFT_TYPES = [
  'brightness',
  'contrast',
  'gaussian_blur',
  'gaussian_noise',
  'rotation',
  'compression',
  'color_shift',
  'combined',
];

const CLASSES = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse', 'Ship', 'Truck'];

export default function DriftMonitoringPage() {
  const toast = useToast();
  const [batches, setBatches] = useState([]);
  const [events, setEvents] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [simResult, setSimResult] = useState(null);
  const [busySim, setBusySim] = useState(false);
  const [busyDetect, setBusyDetect] = useState(false);

  // Simulator controls
  const [driftType, setDriftType] = useState('combined');
  const [intensity, setIntensity] = useState(0.65);
  const [affectedRatio, setAffectedRatio] = useState(1.0);
  const [numSamples, setNumSamples] = useState(320);

  // Detection controls
  const [selectedTarget, setSelectedTarget] = useState('fixed_drifted_test');
  const [autoTrigger, setAutoTrigger] = useState(true);

  const loadData = async () => {
    try {
      const [b, ev] = await Promise.all([visionApi.driftBatches(), visionApi.driftEvents(25)]);
      setBatches(b);
      setEvents(ev);
    } catch {
      // silent
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleSimulate = async () => {
    try {
      setBusySim(true);
      const res = await visionApi.simulateDrift({
        drift_type: driftType,
        intensity: Number(intensity),
        affected_ratio: Number(affectedRatio),
        num_samples: Number(numSamples),
        evaluate_current_model: true,
      });
      setSimResult(res);
      setSelectedTarget(res.batch_id);
      toast.success(`Generated drifted batch ${res.batch_id}`);
      await loadData();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusySim(false);
    }
  };

  const handleDetect = async () => {
    try {
      setBusyDetect(true);
      const isBatch = selectedTarget.startsWith('dbatch-');
      const res = await visionApi.detectDrift({
        batch_id: isBatch ? selectedTarget : null,
        dataset_split: isBatch ? 'drifted_batch' : selectedTarget,
        max_samples: 300,
        auto_trigger: autoTrigger,
      });
      setAnalysis(res);
      toast[res.drift.drift_detected ? 'warning' : 'success'](
        `MMD=${res.drift.mmd_score.toFixed(4)} (${res.drift.severity.toUpperCase()})${
          res.workflow_triggered ? ' — Active Learning triggered!' : ''
        }`
      );
      await loadData();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusyDetect(false);
    }
  };

  const driftReport = analysis?.drift;
  const distBins = driftReport?.details?.feature_distribution_bins || [];
  const refDist = driftReport?.details?.ref_class_distribution || [];
  const currDist = driftReport?.details?.curr_class_distribution || [];
  const predDistData = CLASSES.map((c, i) => ({
    class: c.slice(0, 5),
    Reference: refDist[i] != null ? Number((refDist[i] * 100).toFixed(1)) : 0,
    Current: currDist[i] != null ? Number((currDist[i] * 100).toFixed(1)) : 0,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Drift Monitoring & Simulation Lab"
        subtitle="Generate reproducible image distribution shifts and run statistical feature-embedding drift detection (RBF MMD², KS, JS)."
      />

      {/* Drift Simulator Card */}
      <div className="card p-5 space-y-4">
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-emerald-600" />
          <h3 className="text-sm font-semibold text-slate-900">Controlled Drift Simulator</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div>
            <label className="label-text">Drift Type</label>
            <select value={driftType} onChange={(e) => setDriftType(e.target.value)} className="input-field">
              {DRIFT_TYPES.map((t) => (
                <option key={t} value={t}>
                  {t.replace(/_/g, ' ')}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label-text">Intensity: {Number(intensity).toFixed(2)}</label>
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.05"
              value={intensity}
              onChange={(e) => setIntensity(e.target.value)}
              className="w-full accent-emerald-600 mt-2"
            />
          </div>
          <div>
            <label className="label-text">Affected Images: {Math.round(affectedRatio * 100)}%</label>
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.1"
              value={affectedRatio}
              onChange={(e) => setAffectedRatio(e.target.value)}
              className="w-full accent-emerald-600 mt-2"
            />
          </div>
          <div>
            <label className="label-text">Batch Size</label>
            <input
              type="number"
              min={40}
              max={1500}
              step={20}
              value={numSamples}
              onChange={(e) => setNumSamples(e.target.value)}
              className="input-field"
            />
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button onClick={handleSimulate} disabled={busySim} className="btn-primary">
            <Play className="h-4 w-4" />
            {busySim ? 'Generating...' : 'Generate Drifted Batch & Compare'}
          </button>
          {simResult && (
            <div className="text-xs text-slate-600 flex flex-wrap items-center gap-3">
              <span className="font-mono font-semibold text-slate-800">{simResult.batch_id}</span>
              {simResult.original_accuracy != null && (
                <span>
                  Original Acc: <strong>{(simResult.original_accuracy * 100).toFixed(1)}%</strong> → Drifted Acc:{' '}
                  <strong className="text-rose-600">{(simResult.drifted_accuracy * 100).toFixed(1)}%</strong>
                </span>
              )}
            </div>
          )}
        </div>
        {simResult?.preview_paths?.length > 0 && (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3 pt-2">
            {simResult.preview_paths.map((pair, idx) => (
              <div key={idx} className="rounded-lg border border-slate-200 p-1.5 bg-slate-50">
                <div className="grid grid-cols-2 gap-1">
                  <img src={pair.original_url} alt="orig" className="h-14 w-full rounded object-cover" />
                  <img src={pair.drifted_url} alt="drifted" className="h-14 w-full rounded object-cover" />
                </div>
                <p className="mt-1 text-[10px] text-center text-slate-500">Orig / Drifted</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Drift Analysis Controls */}
      <div className="card p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-end gap-4">
          <div className="flex-1">
            <label className="label-text">Dataset / Batch to Analyze</label>
            <select value={selectedTarget} onChange={(e) => setSelectedTarget(e.target.value)} className="input-field">
              <option value="original_val">Original Validation Split (Control — No Drift)</option>
              <option value="fixed_drifted_test">Fixed Drifted Test Set (Combined Shift)</option>
              {batches.map((b) => (
                <option key={b.batch_id} value={b.batch_id}>
                  Simulated: {b.name} [{b.batch_id}]
                </option>
              ))}
            </select>
          </div>
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 pb-2.5 cursor-pointer">
            <input
              type="checkbox"
              checked={autoTrigger}
              onChange={(e) => setAutoTrigger(e.target.checked)}
              className="rounded accent-emerald-600 h-4 w-4"
            />
            Auto-trigger Active Learning if drift detected
          </label>
          <button onClick={handleDetect} disabled={busyDetect} className="btn-primary">
            <Activity className="h-4 w-4" />
            {busyDetect ? 'Analyzing...' : 'Run Drift Detection'}
          </button>
        </div>

        {driftReport && (
          <div className="space-y-5 pt-2">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <StatCard
                label="RBF-Kernel MMD Score"
                value={driftReport.mmd_score.toFixed(4)}
                subtext={`p-value = ${driftReport.p_value}`}
                tone={driftReport.drift_detected ? 'rose' : 'green'}
              />
              <StatCard
                label="Drift Severity"
                value={driftReport.severity.toUpperCase()}
                subtext={driftReport.degradation_confirmed ? 'Accuracy drop confirmed' : 'Feature shift metric'}
                icon={ShieldAlert}
                tone={driftReport.severity === 'critical' || driftReport.severity === 'high' ? 'rose' : driftReport.severity === 'medium' ? 'amber' : 'green'}
              />
              <StatCard
                label="JS Divergence (Preds)"
                value={driftReport.js_divergence.toFixed(4)}
                subtext={`Centroid shift: ${driftReport.centroid_shift.toFixed(4)}`}
                tone="blue"
              />
              <StatCard
                label="Mean KS Statistic"
                value={(driftReport.mean_feature_ks || 0).toFixed(4)}
                subtext={`Acc drop: ${driftReport.accuracy_drop != null ? (driftReport.accuracy_drop * 100).toFixed(1) + '%' : 'N/A'}`}
              />
            </div>

            <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs text-slate-700 flex flex-wrap items-center justify-between gap-2">
              <span>{driftReport.details?.interpretation}</span>
              <div className="flex items-center gap-2">
                <StatusBadge status={driftReport.drift_detected ? 'warning' : 'none'} label={driftReport.drift_detected ? 'Drift Detected' : 'In-Distribution'} />
                {analysis.workflow_triggered && <StatusBadge status="info" label="AL Queued" />}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Embedding Distribution Projection (Reference vs Current)
                </h4>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={distBins}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Legend />
                      <Area type="monotone" dataKey="reference" name="Reference" stroke="#0f172a" fill="#0f172a" fillOpacity={0.18} />
                      <Area type="monotone" dataKey="current" name="Current" stroke="#10b981" fill="#10b981" fillOpacity={0.28} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Predicted Class Distribution Shift (%)
                </h4>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={predDistData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="class" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} unit="%" />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="Reference" fill="#334155" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="Current" fill="#10b981" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Historical Drift Events */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Historical Drift Events</h3>
        {events.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-left text-slate-500">
                  <th className="py-2 pr-3">Dataset / Batch</th>
                  <th className="py-2 pr-3">MMD</th>
                  <th className="py-2 pr-3">JS Div</th>
                  <th className="py-2 pr-3">KS</th>
                  <th className="py-2 pr-3">Severity</th>
                  <th className="py-2 pr-3">Acc Drop</th>
                  <th className="py-2 pr-3">Workflow</th>
                  <th className="py-2">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {events.map((ev) => (
                  <tr key={ev.event_id}>
                    <td className="py-2 pr-3 font-medium text-slate-700">{ev.dataset_name}</td>
                    <td className="py-2 pr-3 font-mono">{Number(ev.mmd_score).toFixed(4)}</td>
                    <td className="py-2 pr-3 font-mono">{Number(ev.js_divergence).toFixed(4)}</td>
                    <td className="py-2 pr-3 font-mono">{Number(ev.mean_feature_ks || 0).toFixed(4)}</td>
                    <td className="py-2 pr-3"><StatusBadge status={ev.severity} /></td>
                    <td className="py-2 pr-3">{ev.accuracy_drop != null ? `${(ev.accuracy_drop * 100).toFixed(1)}%` : 'Unlabeled'}</td>
                    <td className="py-2 pr-3">{ev.workflow_triggered ? <StatusBadge status="info" label="Triggered" /> : '—'}</td>
                    <td className="py-2 text-slate-400">{ev.created_at?.slice(0, 19).replace('T', ' ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="No drift events yet" description="Run drift detection above to analyze incoming data distributions." icon={Activity} />
        )}
      </div>
    </div>
  );
}
