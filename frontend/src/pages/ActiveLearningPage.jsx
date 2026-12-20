import React, { useEffect, useState } from 'react';
import { Check, SkipForward, Tags, Sparkles } from 'lucide-react';
import { extractError, visionApi } from '../api/client';
import PageHeader from '../components/PageHeader';
import StatCard from '../components/StatCard';
import StatusBadge from '../components/StatusBadge';
import { EmptyState } from '../components/States';
import { useToast } from '../components/Toast';

export default function ActiveLearningPage() {
  const toast = useToast();
  const [queueData, setQueueData] = useState({ items: [], class_names: [], stats: {} });
  const [batches, setBatches] = useState([]);
  const [statusFilter, setStatusFilter] = useState('pending');
  const [selections, setSelections] = useState({});
  const [busySelect, setBusySelect] = useState(false);

  // Selector controls
  const [sourceTarget, setSourceTarget] = useState('drifted_batch');
  const [budgetRatio, setBudgetRatio] = useState(0.1);
  const [strategy, setStrategy] = useState('hybrid');

  const load = async (st = statusFilter) => {
    try {
      const [q, b] = await Promise.all([visionApi.labelingQueue(st, 60), visionApi.driftBatches()]);
      setQueueData(q);
      setBatches(b);
      const initSel = {};
      q.items.forEach((it) => {
        initSel[it.sample_id] = it.assigned_label || it.predicted_class;
      });
      setSelections((prev) => ({ ...initSel, ...prev }));
    } catch (e) {
      toast.error(extractError(e));
    }
  };

  useEffect(() => {
    load(statusFilter);
  }, [statusFilter]);

  const handleSelectSamples = async () => {
    try {
      setBusySelect(true);
      const isBatch = sourceTarget.startsWith('dbatch-');
      const res = await visionApi.selectSamples({
        batch_id: isBatch ? sourceTarget : null,
        dataset_split: isBatch ? null : sourceTarget,
        budget_ratio: Number(budgetRatio),
        strategy,
        max_pool_samples: 400,
      });
      toast.success(
        `Queued ${res.queued_count} informative samples (${Math.round(budgetRatio * 100)}% budget, skipped ${res.skipped_duplicates} duplicates)`
      );
      setStatusFilter('pending');
      await load('pending');
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusySelect(false);
    }
  };

  const handleSaveLabel = async (sampleId) => {
    const label = selections[sampleId];
    if (!label) return;
    try {
      await visionApi.submitLabel({ sample_id: sampleId, label });
      toast.success(`Saved verified label "${label}"`);
      await load(statusFilter);
    } catch (e) {
      toast.error(extractError(e));
    }
  };

  const handleSkip = async (sampleId) => {
    try {
      await visionApi.submitLabel({ sample_id: sampleId, skip: true });
      await load(statusFilter);
    } catch (e) {
      toast.error(extractError(e));
    }
  };

  const stats = queueData.stats || {};
  const totalQueued = (stats.pending || 0) + (stats.labeled || 0) + (stats.skipped || 0);
  const pctDone = totalQueued > 0 ? Math.round(((stats.labeled || 0) / totalQueued) * 100) : 0;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Active Learning & Labeling Queue"
        subtitle="Select the most uncertain & diverse samples under strict labeling budgets for human ground-truth verification."
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Pending Review" value={stats.pending || 0} tone="amber" icon={Tags} />
        <StatCard label="Verified Labels" value={stats.unique_verified_labels || 0} tone="green" icon={Check} />
        <StatCard label="Labeling Progress" value={`${pctDone}%`} subtext={`${stats.labeled || 0} / ${totalQueued} completed`} tone="blue" />
        <StatCard label="Active Budget" value={`${Math.round((stats.configured_budget_ratio || budgetRatio) * 100)}%`} subtext={`Strategy: ${stats.configured_strategy || strategy}`} />
      </div>

      {/* Progress Bar */}
      <div className="card p-4">
        <div className="flex items-center justify-between text-xs font-medium text-slate-600 mb-2">
          <span>Human Verification Progress</span>
          <span>{stats.labeled || 0} verified · {stats.pending || 0} remaining</span>
        </div>
        <div className="h-2.5 w-full rounded-full bg-slate-100 overflow-hidden">
          <div className="h-full bg-emerald-500 transition-all duration-300" style={{ width: `${pctDone}%` }} />
        </div>
      </div>

      {/* Sample Selection Controls */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Select Informative Samples</h3>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
          <div>
            <label className="label-text">Source Pool</label>
            <select value={sourceTarget} onChange={(e) => setSourceTarget(e.target.value)} className="input-field">
              <option value="drifted_batch">Latest Simulated Drifted Batch</option>
              <option value="incoming_pool">Unlabeled Incoming Pool</option>
              {batches.map((b) => (
                <option key={b.batch_id} value={b.batch_id}>
                  {b.name} [{b.batch_id}]
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label-text">Labeling Budget</label>
            <select value={budgetRatio} onChange={(e) => setBudgetRatio(Number(e.target.value))} className="input-field">
              <option value={0.05}>5% of incoming batch</option>
              <option value={0.1}>10% of incoming batch</option>
              <option value={0.2}>20% of incoming batch</option>
            </select>
          </div>
          <div>
            <label className="label-text">Sampling Strategy</label>
            <select value={strategy} onChange={(e) => setStrategy(e.target.value)} className="input-field">
              <option value="hybrid">Hybrid (Uncertainty + Diversity)</option>
              <option value="entropy">Entropy-Based Uncertainty</option>
              <option value="confidence">Least Confidence</option>
              <option value="margin">Margin Sampling</option>
            </select>
          </div>
          <button onClick={handleSelectSamples} disabled={busySelect} className="btn-primary">
            <Sparkles className="h-4 w-4" />
            {busySelect ? 'Selecting...' : 'Run Active Selection'}
          </button>
        </div>
      </div>

      {/* Filter Tabs */}
      <div className="flex items-center gap-2">
        {['pending', 'labeled', 'skipped', 'all'].map((st) => (
          <button
            key={st}
            onClick={() => setStatusFilter(st)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold capitalize transition ${
              statusFilter === st
                ? 'bg-navy-900 text-white'
                : 'bg-white border border-slate-200 text-slate-600 hover:bg-slate-50'
            }`}
          >
            {st}
          </button>
        ))}
      </div>

      {/* Queue Grid */}
      {queueData.items.length ? (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {queueData.items.map((item) => (
            <div key={item.sample_id} className="card p-4 flex flex-col gap-3">
              <div className="flex gap-3">
                <img
                  src={item.preview_url}
                  alt={item.sample_id}
                  className="h-24 w-24 rounded-lg object-cover border border-slate-200 shrink-0 bg-slate-100"
                />
                <div className="min-w-0 flex-1 space-y-1 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[10px] text-slate-400 truncate">{item.sample_id}</span>
                    <StatusBadge status={item.status} />
                  </div>
                  <p className="text-slate-700">
                    Pred: <strong className="text-slate-900">{item.predicted_class}</strong>{' '}
                    <span className="text-slate-500">({(item.confidence * 100).toFixed(1)}%)</span>
                  </p>
                  <p className="text-slate-600">
                    Uncertainty: <strong className="text-amber-700">{item.uncertainty_score.toFixed(3)}</strong> · Div:{' '}
                    {item.diversity_score.toFixed(2)}
                  </p>
                  <p className="text-[11px] text-slate-500 line-clamp-2">{item.selection_reason}</p>
                </div>
              </div>

              {item.status === 'pending' ? (
                <div className="flex items-center gap-2 pt-1 border-t border-slate-100">
                  <select
                    value={selections[item.sample_id] || item.predicted_class}
                    onChange={(e) => setSelections((prev) => ({ ...prev, [item.sample_id]: e.target.value }))}
                    className="input-field py-1.5 text-xs flex-1"
                  >
                    {(queueData.class_names || []).map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <button onClick={() => handleSaveLabel(item.sample_id)} className="btn-primary py-1.5 px-3 text-xs">
                    <Check className="h-3.5 w-3.5" /> Save
                  </button>
                  <button onClick={() => handleSkip(item.sample_id)} className="btn-secondary py-1.5 px-2.5 text-xs" title="Skip sample">
                    <SkipForward className="h-3.5 w-3.5" />
                  </button>
                </div>
              ) : (
                <div className="pt-2 border-t border-slate-100 text-xs flex items-center justify-between text-slate-600">
                  <span>Assigned Ground Truth</span>
                  <span className="font-semibold text-emerald-700">{item.assigned_label || 'Skipped'}</span>
                </div>
              )}
            </div>
          ))}
        </div>
      ) : (
        <EmptyState
          title={`No ${statusFilter} samples in queue`}
          description="Click Run Active Selection above to pick uncertain, diverse images from the incoming or drifted batch."
          icon={Tags}
        />
      )}
    </div>
  );
}
