import React, { useEffect, useState } from 'react';
import { Clock, Upload, Layers, Images, Sparkles } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { extractError, visionApi } from '../api/client';
import PageHeader from '../components/PageHeader';
import StatCard from '../components/StatCard';
import { EmptyState } from '../components/States';
import { useToast } from '../components/Toast';

export default function ClassificationPage() {
  const toast = useToast();
  const [singleFile, setSingleFile] = useState(null);
  const [singlePreview, setSinglePreview] = useState(null);
  const [batchFiles, setBatchFiles] = useState([]);
  const [result, setResult] = useState(null);
  const [batchResult, setBatchResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);

  const loadHistory = async () => {
    try {
      const h = await visionApi.predictionHistory(20);
      setHistory(h);
    } catch {
      // silent
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const handleSingleSelect = (file) => {
    if (!file) return;
    setSingleFile(file);
    setSinglePreview(URL.createObjectURL(file));
    setResult(null);
  };

  const runSingle = async () => {
    if (!singleFile) return;
    try {
      setBusy(true);
      const res = await visionApi.predictSingle(singleFile);
      setResult(res);
      toast.success(`Predicted ${res.predicted_class} (${(res.confidence * 100).toFixed(1)}%)`);
      loadHistory();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  const runBatch = async () => {
    if (!batchFiles.length) return;
    try {
      setBusy(true);
      const res = await visionApi.predictBatch(batchFiles);
      setBatchResult(res);
      toast.success(`Classified ${res.count} images (avg latency ${res.avg_latency_ms.toFixed(1)} ms)`);
      loadHistory();
    } catch (e) {
      toast.error(extractError(e));
    } finally {
      setBusy(false);
    }
  };

  const probData = (result?.probabilities || [])
    .map((p) => ({ class: p.class_name, probability: Number((p.probability * 100).toFixed(2)) }))
    .sort((a, b) => b.probability - a.probability);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Image Classification"
        subtitle="Run real-time single or batch ResNet18 inference with class probability distributions and latency tracking."
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Single Image Upload */}
        <div className="card p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-900">Single Image Inference</h3>
          <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 p-6 cursor-pointer hover:border-emerald-400 transition">
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleSingleSelect(e.target.files?.[0])}
            />
            {singlePreview ? (
              <img src={singlePreview} alt="Preview" className="h-44 w-44 rounded-lg object-cover shadow-sm" />
            ) : (
              <>
                <Upload className="h-8 w-8 text-slate-400 mb-2" />
                <p className="text-sm font-medium text-slate-700">Click to upload an image</p>
                <p className="text-xs text-slate-400">PNG, JPG, WebP supported</p>
              </>
            )}
          </label>
          <button onClick={runSingle} disabled={!singleFile || busy} className="btn-primary w-full">
            <Sparkles className="h-4 w-4" /> {busy ? 'Classifying...' : 'Classify Image'}
          </button>
        </div>

        {/* Result Panel */}
        <div className="card p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-900">Prediction Breakdown</h3>
          {result ? (
            <>
              <div className="grid grid-cols-3 gap-3">
                <StatCard label="Predicted Class" value={result.predicted_class} tone="green" />
                <StatCard label="Confidence" value={`${(result.confidence * 100).toFixed(1)}%`} tone="blue" />
                <StatCard label="Latency" value={`${result.latency_ms.toFixed(1)} ms`} icon={Clock} />
              </div>
              <div className="text-xs text-slate-500 flex items-center gap-2">
                <Layers className="h-3.5 w-3.5" />
                Model Version: <span className="font-mono font-semibold text-slate-800">{result.model_version}</span>
                <span className="mx-1">·</span>
                Entropy: <span className="font-mono">{result.entropy.toFixed(3)}</span>
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={probData} layout="vertical" margin={{ left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="class" width={85} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="probability" fill="#10b981" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>
          ) : (
            <EmptyState
              title="No prediction yet"
              description="Upload an image and click Classify Image to inspect class probabilities."
              icon={Sparkles}
            />
          )}
        </div>
      </div>

      {/* Batch Upload */}
      <div className="card p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Batch Image Classification</h3>
            <p className="text-xs text-slate-500">Upload multiple images at once to run batch inference</p>
          </div>
          <div className="flex items-center gap-2">
            <label className="btn-secondary cursor-pointer">
              <Images className="h-4 w-4" />
              {batchFiles.length ? `${batchFiles.length} files selected` : 'Select Images'}
              <input
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => setBatchFiles(Array.from(e.target.files || []))}
              />
            </label>
            <button onClick={runBatch} disabled={!batchFiles.length || busy} className="btn-primary">
              Run Batch
            </button>
          </div>
        </div>
        {batchResult && (
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3 pt-2">
            {batchResult.predictions.map((p) => (
              <div key={p.prediction_id} className="rounded-lg border border-slate-200 p-2 text-xs">
                {p.image_url && <img src={p.image_url} alt={p.filename} className="h-20 w-full rounded object-cover mb-1.5" />}
                <p className="font-semibold text-slate-800 truncate">{p.predicted_class}</p>
                <p className="text-slate-500">{(p.confidence * 100).toFixed(1)}% · {p.latency_ms.toFixed(1)}ms</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Prediction History */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-3">Recent Prediction History</h3>
        {history.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-left text-slate-500">
                  <th className="py-2 pr-3">File</th>
                  <th className="py-2 pr-3">Predicted Class</th>
                  <th className="py-2 pr-3">Confidence</th>
                  <th className="py-2 pr-3">Latency</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {history.map((h) => (
                  <tr key={h.id}>
                    <td className="py-2 pr-3 font-medium text-slate-700 truncate max-w-[180px]">{h.filename}</td>
                    <td className="py-2 pr-3 font-semibold text-emerald-700">{h.predicted_class}</td>
                    <td className="py-2 pr-3">{(h.confidence * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3">{Number(h.latency_ms).toFixed(1)} ms</td>
                    <td className="py-2 pr-3 font-mono text-slate-500">{h.model_version}</td>
                    <td className="py-2 text-slate-400">{h.created_at?.slice(11, 19)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-xs text-slate-500">No predictions stored yet.</p>
        )}
      </div>
    </div>
  );
}
