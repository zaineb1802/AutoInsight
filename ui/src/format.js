const METRICS = {
  accuracy: 'Accuracy', balanced_accuracy: 'Balanced accuracy', f1: 'Weighted F1', f1_macro: 'Macro F1',
  roc_auc: 'ROC AUC', precision: 'Precision', recall: 'Recall', r2: 'R²', rmse: 'RMSE', mae: 'MAE', mape: 'MAPE',
}
const LOWER_IS_BETTER = new Set(['rmse', 'mae', 'mape'])

export const metricName = key => METRICS[key] || key || 'Score'
export const lowerIsBetter = key => LOWER_IS_BETTER.has(key)

// "RandomForestClassifier" -> "Random Forest"
export const modelName = name =>
  name.replace(/(Classifier|Regressor)$/, '').replace(/([a-z])([A-Z])/g, '$1 $2').replace('LGBM', 'LightGBM') || name

export function formatScore(value) {
  if (value == null) return '–'
  return Math.abs(value) < 10 ? value.toFixed(3) : value.toLocaleString('en-US', { maximumFractionDigits: 1 })
}

export function formatDuration(seconds) {
  if (seconds == null) return '–'
  const s = Math.max(0, Math.round(seconds))
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`
}

export const isActive = status => status === 'pending' || status === 'running'
