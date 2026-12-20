import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || '';

export const api = axios.create({
  baseURL: API_BASE,
  timeout: 180000,
});

export function extractError(err) {
  return (
    err?.response?.data?.detail ||
    err?.response?.data?.message ||
    err?.message ||
    'Request failed'
  );
}

export const visionApi = {
  // System & overview
  health: () => api.get('/api/health').then((r) => r.data.data ?? r.data),
  prepareDataset: (force = false) =>
    api.post(`/api/dataset/prepare?force=${force}`).then((r) => r.data.data),
  monitoringMetrics: () => api.get('/api/monitoring/metrics').then((r) => r.data.data),
  agentsStatus: () => api.get('/api/agents/status').then((r) => r.data.data),
  logs: (limit = 60, agent = '') =>
    api
      .get('/api/logs', { params: { limit, ...(agent ? { agent } : {}) } })
      .then((r) => r.data.data),
  getSettings: () => api.get('/api/settings').then((r) => r.data.data),
  updateSettings: (payload) => api.put('/api/settings', payload).then((r) => r.data.data),

  // Initial train & classification
  trainInitial: (payload = {}) => api.post('/api/train/initial', payload).then((r) => r.data.data),
  predictSingle: (file, trueClass = '') => {
    const fd = new FormData();
    fd.append('file', file);
    const url = trueClass ? `/api/predict?true_class=${encodeURIComponent(trueClass)}` : '/api/predict';
    return api.post(url, fd).then((r) => r.data.data);
  },
  predictBatch: (files) => {
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    return api.post('/api/predict/batch', fd).then((r) => r.data.data);
  },
  predictionHistory: (limit = 25) =>
    api.get('/api/predictions/history', { params: { limit } }).then((r) => r.data.data),

  // Drift
  driftTypes: () => api.get('/api/drift/types').then((r) => r.data.data),
  driftBatches: () => api.get('/api/drift/batches').then((r) => r.data.data),
  driftEvents: (limit = 30) =>
    api.get('/api/drift/events', { params: { limit } }).then((r) => r.data.data),
  simulateDrift: (payload) => api.post('/api/drift/simulate', payload).then((r) => r.data.data),
  detectDrift: (payload) => api.post('/api/drift/detect', payload).then((r) => r.data.data),

  // Active Learning & Labeling
  selectSamples: (payload) => api.post('/api/active-learning/select', payload).then((r) => r.data.data),
  labelingQueue: (status = 'pending', limit = 60) =>
    api.get('/api/labeling/queue', { params: { status, limit } }).then((r) => r.data.data),
  submitLabel: (payload) => api.post('/api/labeling/submit', payload).then((r) => r.data.data),

  // Retraining, Evaluation, Models
  startRetraining: (payload) => api.post('/api/retraining/start', payload).then((r) => r.data.data),
  retrainingStatus: () => api.get('/api/retraining/status').then((r) => r.data.data),
  runEvaluation: (payload) => api.post('/api/evaluation/run', payload).then((r) => r.data.data),
  evaluationHistory: (limit = 20) =>
    api.get('/api/evaluation/history', { params: { limit } }).then((r) => r.data.data),
  listModels: () => api.get('/api/models').then((r) => r.data.data),
  activeModel: () => api.get('/api/models/active').then((r) => r.data.data),
  deployModel: (payload) => api.post('/api/models/deploy', payload).then((r) => r.data.data),
  rollbackModel: (payload = {}) => api.post('/api/models/rollback', payload).then((r) => r.data.data),

  // Research experiments
  experiments: () => api.get('/api/experiments').then((r) => r.data.data),
  runExperiment: (payload) => api.post('/api/experiments/run', payload).then((r) => r.data.data),
  experimentCsvUrl: (expId) => `${API_BASE}/api/experiments/${expId}/csv`,
};
