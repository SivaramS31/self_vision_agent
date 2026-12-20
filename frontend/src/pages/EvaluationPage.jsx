import React, { useEffect, useState } from 'react';
import { CheckCircle2, Scale, Settings2, XCircle, ShieldCheck } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { extractError, visionApi } from '../api/client';
import ConfusionMatrix from '../components/ConfusionMatrix';
import PageHeader from '../components/PageHeader';
import StatCard from '../components/StatCard';
import StatusBadge from '../components/StatusBadge';
import { EmptyState } from '../components/States';
import { useToast } from '../components/Toast';

const fmtPct = (v) => (v == null ? '—' : `${(v * 100).toFixed(2)}%`);

export default function EvaluationPage() {
  const toast = useToast();
  const [models, setModels] = useState([]);
  const [evals, setEvals] = useState([]);
  const [policy, setPolicy] = useState(null);
  const [selectedChallenger, setSelectedChallenger] = useState('');
  const [showPolicy, setShowPolicy] = useState(false);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    try {
      const [m, ev, s] = await Promise.all([
        visionApi.listModels(),
        visionApi.evaluationHistory(20),
        visionApi.getSettings(),
      ]);
      setModels(m.models || []);
      setEvals(ev);
      setPolicy(s);
      if (!selectedChallenger && m.models?.length) {
        setSelectedChallenger(m.models[0].version);
      }
    } catch (e) {
      toast.error(extractError(e));
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleRunEval = async (applyPolicy = false) => {
    if (!selectedChallenger) return;
    try {
      setBusy(true);
      const res = await visionApi.runEvaluation({
        challenger_version: selectedChallenger,
        apply_deployment_policy: applyPolicy,
      });
      toast[res.decision === 'rejected' ? 'warning' : 'success'](
        `Evaluation ${res.decision.toUpperCase()} for ${selectedChallenger}`
      );
      await load();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  const savePolicy = async () => {
    try {
      const updated = await visionApi.updateSettings({
        min_overall_accuracy: Number(policy.min_overall_accuracy),
        min_drift_improvement: Number(policy.min_drift_improvement),
        max_original_accuracy_drop: Number(policy.max_original_accuracy_drop),
        min_per_class_accuracy: Number(policy.min_per_class_accuracy),
      });
      setPolicy(updated);
      setShowPolicy(false);
      toast.success('Acceptance policy thresholds saved!');
    } catch (e) {
      toast.error(extractError(e));
    }
  };

  const latest = evals[0];
  const perClassData = (latest?.challenger_drifted?.per_class || []).map((c, idx) => ({
    class: c.class_name.slice(0, 5),
    ChallengerDrift: Number((c.accuracy * 100).toFixed(1)),
    ChampionDrift:
      latest?.champion_drifted?.per_class?.[idx] != null
        ? Number((latest.champion_drifted.per_class[idx].accuracy * 100).toFixed(1))
        : null,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Evaluation & Acceptance Gate"
        subtitle="Compare champion vs challenger on identical fixed original and drifted test sets before safe deployment."
        actions={
          <button onClick={() => setShowPolicy((v) => !v)} className="btn-secondary">
            <Settings2 className="h-4 w-4" /> Policy Thresholds
          </button>
        }
      />

      {/* Configurable Acceptance Policy Drawer */}
      {showPolicy && policy && (
        <div className="card p-5 space-y-4 border-emerald-200 bg-emerald-50/30">
          <h3 className="text-sm font-semibold text-slate-900">Configurable Deployment Acceptance Criteria</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div>
              <label className="label-text">Min Overall Acc (0–1)</label>
              <input type="number" step="0.01" min="0" max="1" value={policy.min_overall_accuracy} onChange={(e) => setPolicy({ ...policy, min_overall_accuracy: e.target.value })} className="input-field" />
            </div>
            <div>
              <label className="label-text">Min Drift Gain (0–1)</label>
              <input type="number" step="0.01" min="-0.5" max="1" value={policy.min_drift_improvement} onChange={(e) => setPolicy({ ...policy, min_drift_improvement: e.target.value })} className="input-field" />
            </div>
            <div>
              <label className="label-text">Max Orig Drop (0–1)</label>
              <input type="number" step="0.01" min="0" max="0.5" value={policy.max_original_accuracy_drop} onChange={(e) => setPolicy({ ...policy, max_original_accuracy_drop: e.target.value })} className="input-field" />
            </div>
            <div>
              <label className="label-text">Min Per-Class Acc (0–1)</label>
              <input type="number" step="0.01" min="0" max="1" value={policy.min_per_class_accuracy} onChange={(e) => setPolicy({ ...policy, min_per_class_accuracy: e.target.value })} className="input-field" />
            </div>
          </div>
          <div className="flex justify-end gap-2">
            <button onClick={() => setShowPolicy(false)} className="btn-secondary">Cancel</button>
            <button onClick={savePolicy} className="btn-primary">Save Criteria</button>
          </div>
        </div>
      )}

      {/* Run Evaluation Bar */}
      <div className="card p-5 flex flex-col md:flex-row md:items-end gap-4">
        <div className="flex-1">
          <label className="label-text">Select Challenger Model</label>
          <select value={selectedChallenger} onChange={(e) => setSelectedChallenger(e.target.value)} className="input-field">
            {models.map((m) => (
              <option key={m.version} value={m.version}>
                {m.version} — {m.role} ({m.deployment_status})
              </option>
            ))}
          </select>
        </div>
        <button onClick={() => handleRunEval(false)} disabled={busy || !selectedChallenger} className="btn-secondary">
          <Scale className="h-4 w-4" /> Evaluate Only
        </button>
        <button onClick={() => handleRunEval(true)} disabled={busy || !selectedChallenger} className="btn-primary">
          <ShieldCheck className="h-4 w-4" /> Evaluate & Apply Policy Gate
        </button>
      </div>

      {latest ? (
        <>
          {/* Summary Banner */}
          <div className="card p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <div className="flex items-center gap-2.5">
                <h3 className="text-base font-bold text-slate-900">
                  {latest.challenger_version} vs {latest.champion_version || 'No Champion'}
                </h3>
                <StatusBadge status={latest.decision} />
              </div>
              <p className="mt-1 text-xs text-slate-600">{(latest.reasons || []).join(' ')}</p>
            </div>
            <span className="font-mono text-xs text-slate-400">{latest.eval_id}</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard
              label="Challenger Orig Acc"
              value={fmtPct(latest.challenger_original?.accuracy)}
              subtext={latest.champion_original ? `Champ: ${fmtPct(latest.champion_original.accuracy)}` : `F1: ${fmtPct(latest.challenger_original?.f1_macro)}`}
              tone="blue"
            />
            <StatCard
              label="Challenger Drifted Acc"
              value={fmtPct(latest.challenger_drifted?.accuracy)}
              subtext={latest.champion_drifted ? `Champ: ${fmtPct(latest.champion_drifted.accuracy)}` : `F1: ${fmtPct(latest.challenger_drifted?.f1_macro)}`}
              tone="green"
            />
            <StatCard
              label="Drift Gain Delta"
              value={latest.drift_gain_delta != null ? `${(latest.drift_gain_delta * 100 >= 0 ? '+' : '')}${(latest.drift_gain_delta * 100).toFixed(2)}%` : '—'}
              tone={latest.drift_gain_delta > 0 ? 'green' : 'rose'}
            />
            <StatCard
              label="Original Retention Δ"
              value={latest.forgetting_delta != null ? `${(latest.forgetting_delta * 100 >= 0 ? '+' : '')}${(latest.forgetting_delta * 100).toFixed(2)}%` : '—'}
              subtext={`Latency: ${latest.challenger_original?.avg_latency_ms ?? '—'} ms`}
              tone={latest.forgetting_delta != null && latest.forgetting_delta < -0.03 ? 'rose' : 'green'}
            />
          </div>

          {/* Acceptance Checks */}
          <div className="card p-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">Acceptance Criteria Checklist</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {(latest.checks || []).map((ch, idx) => (
                <div
                  key={idx}
                  className={`flex items-start gap-2.5 rounded-lg border p-3 ${
                    ch.passed ? 'border-emerald-200 bg-emerald-50/50' : 'border-rose-200 bg-rose-50/50'
                  }`}
                >
                  {ch.passed ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" />
                  ) : (
                    <XCircle className="h-4 w-4 text-rose-600 shrink-0 mt-0.5" />
                  )}
                  <div>
                    <p className="text-xs font-semibold text-slate-800">{ch.name}</p>
                    <p className="text-[11px] text-slate-600">{ch.detail}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Per-class Chart */}
          <div className="card p-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">Per-Class Accuracy on Drifted Test Set (%)</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perClassData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="class" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  {latest.champion_drifted && <Bar dataKey="ChampionDrift" name="Champion (Drifted)" fill="#64748b" radius={[4, 4, 0, 0]} />}
                  <Bar dataKey="ChallengerDrift" name="Challenger (Drifted)" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Confusion Matrices */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            <ConfusionMatrix
              title={`Original Test Confusion Matrix (${latest.challenger_version})`}
              matrix={latest.challenger_original?.confusion_matrix}
              classNames={latest.challenger_original?.class_names || []}
            />
            <ConfusionMatrix
              title={`Drifted Test Confusion Matrix (${latest.challenger_version})`}
              matrix={latest.challenger_drifted?.confusion_matrix}
              classNames={latest.challenger_drifted?.class_names || []}
            />
          </div>
        </>
      ) : (
        <EmptyState
          title="No evaluation records yet"
          description="Select a trained model above and click Evaluate to inspect per-class accuracy, P/R/F1, and confusion matrices."
          icon={Scale}
        />
      )}
    </div>
  );
}
