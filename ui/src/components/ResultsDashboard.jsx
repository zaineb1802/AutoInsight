import { Fragment } from 'react'
import { AlertTriangle } from 'lucide-react'
import { formatDuration, formatScore, lowerIsBetter, metricName, modelName } from '../format.js'

export default function ResultsDashboard({ job, threshold, onThreshold }) {
  const { metric, best_score: score, baseline_score: baseline } = job
  const beats = lowerIsBetter(metric) ? score < baseline : score > baseline

  return (
    <div className="stack">
      {job.problems.length > 0 && (
        <div role="alert" className="alert alert-warn">
          <AlertTriangle size={18} />
          <div>
            <strong>Finished with unresolved problems</strong>
            <ul>{job.problems.map(p => <li key={p}>{p}</li>)}</ul>
          </div>
        </div>
      )}

      {!job.best_model ? (
        <p className="empty">This run did not produce a model. The report explains why.</p>
      ) : (
        <>
          <section className="card hero">
            <div>
              <div className="stat-label">{metricName(metric)} on {job.n_holdout?.toLocaleString('en-US')} unseen rows</div>
              <div className="hero-value">{formatScore(score)}</div>
              <div className="muted">
                {job.cost != null && `At your cost of a miss: ${formatScore(job.cost)} per row, against ${formatScore(job.baseline_cost)} without a model. The decision threshold is set for that cost, not for ${metricName(metric).toLowerCase()}. `}
                {job.cost == null && baseline != null && `${beats ? 'Better than' : 'Not better than'} simple guessing (${formatScore(baseline)}). `}
                {job.cost == null && `Cross-validation estimated ${formatScore(job.cv_score)}.`}
                {lowerIsBetter(metric) && ' Lower is better.'}
              </div>
            </div>
            <dl className="stats">
              <Stat label="Best model" value={modelName(job.best_model)} />
              <Stat label="Training rows" value={job.n_train?.toLocaleString('en-US')} />
              <Stat label="Corrections" value={job.retries} />
              <Stat label="Time" value={formatDuration(job.elapsed_seconds)} />
            </dl>
          </section>
          {job.threshold_curve.length > 0 && <Threshold job={job} value={threshold} onChange={onThreshold} />}
          <div className="grid-2">
            <Leaderboard job={job} />
            <Importance values={job.feature_importance} />
          </div>
          <div className="grid-2">
            {Object.keys(job.confusion).length > 0 && <Confusion matrix={job.confusion} />}
            <HoldoutScores scores={job.holdout} />
          </div>
        </>
      )}
    </div>
  )
}

function Stat({ label, value }) {
  return <div><dt className="stat-label">{label}</dt><dd>{value ?? '–'}</dd></div>
}

// A table row with a bar, so the chart is its own table view. Bars start at zero.
function BarRow({ label, value, max, text, muted, detail, children }) {
  const width = max > 0 ? Math.max(0, value / max) * 100 : 0
  return (
    <tr title={detail}>
      <th scope="row">{label}</th>
      <td className="bar-cell"><span className={`bar ${muted ? 'bar-muted' : ''}`} style={{ width: `${width}%` }} /></td>
      <td className="num">{text}</td>
      {children}
    </tr>
  )
}

function Leaderboard({ job }) {
  // R² puts every regression model on one scale where longer is better.
  const regression = job.task_type === 'regression'
  const value = m => (regression ? m.r2_score : m.score)
  const shown = regression ? 'r2' : job.metric
  const second = regression && job.metric !== 'r2'
  const rows = [...job.model_results].sort((a, b) => value(b) - value(a))
  return (
    <section className="card">
      <h2>Models compared</h2>
      <p className="hint">{metricName(shown)} in cross-validation. The chosen model is highlighted.</p>
      <table className="bars">
        <thead className={second ? '' : 'sr-only'}>
          <tr><th>Model</th><th /><th className="num">{metricName(shown)}</th>{second && <th className="num">{metricName(job.metric)}</th>}</tr>
        </thead>
        <tbody>
          {rows.map(m => (
            <BarRow key={m.model_name} label={modelName(m.model_name) + (m.untuned_score != null ? ' (tuned)' : '')} value={value(m)} max={1} text={formatScore(value(m))}
              muted={m.model_name !== job.best_model}
              detail={`${metricName(job.metric)}: ${formatScore(m.score)} ± ${formatScore(m.score_std)} in cross-validation, ${formatScore(m.train_score)} on training data`}>
              {second && <td className="num">{formatScore(m.score)}</td>}
            </BarRow>
          ))}
        </tbody>
      </table>
    </section>
  )
}

// Lets long column names wrap after an underscore instead of mid-word.
const breakable = name => name.split(/(?<=_)/).map((part, i) => <Fragment key={i}>{part}<wbr /></Fragment>)

// What each threshold would have done on training rows the model had not seen.
function Threshold({ job, value, onChange }) {
  const curve = job.threshold_curve
  const index = curve.reduce((best, p, i) => (Math.abs(p.threshold - value) < Math.abs(curve[best].threshold - value) ? i : best), 0)
  const point = curve[index]
  const yes = String(job.positive)
  const changed = Math.abs(value - job.threshold) > 1e-9
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>When to predict "{yes}"</h2>
          <p className="hint">Counts are for {(point.caught + point.missed).toLocaleString('en-US')} real "{yes}" rows in cross-validation.</p>
        </div>
        {changed && <button type="button" className="button" onClick={() => onChange(null)}>Back to {job.threshold}</button>}
      </div>
      <label className="slider">
        <span>At a probability of at least <strong>{Math.round(point.threshold * 100)}%</strong></span>
        <input type="range" min={0} max={curve.length - 1} value={index} onChange={e => onChange(curve[e.target.value].threshold)}
          aria-valuetext={`${Math.round(point.threshold * 100)}%`} />
      </label>
      <dl className="stats stats-row">
        <Stat label={`"${yes}" caught`} value={point.caught.toLocaleString('en-US')} />
        <Stat label={`"${yes}" missed`} value={point.missed.toLocaleString('en-US')} />
        <Stat label="False alarms" value={point.false_alarms.toLocaleString('en-US')} />
      </dl>
      {changed && <p className="hint">The Predict tab uses this threshold. The scores on this page and the downloaded model keep {job.threshold}.</p>}
    </section>
  )
}

function Importance({ values }) {
  const rows = Object.entries(values).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]).slice(0, 8)
  return (
    <section className="card">
      <h2>What the model relies on</h2>
      <p className="hint">Share of the score lost when a column is shuffled.</p>
      {rows.length === 0 ? <p className="empty">No column stands out.</p> : (
        <table className="bars">
          <thead className="sr-only"><tr><th>Column</th><th /><th>Share</th></tr></thead>
          <tbody>
            {rows.map(([name, v]) => (
              <BarRow key={name} label={breakable(name)} value={v} max={rows[0][1]}
                text={v < 0.01 ? '<1%' : `${Math.round(v * 100)}%`} detail={`${name}: ${(v * 100).toFixed(1)}%`} />
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

function Confusion({ matrix }) {
  const labels = Object.keys(matrix)
  return (
    <section className="card">
      <h2>Right and wrong predictions</h2>
      <p className="hint">Unseen rows by actual and predicted class. Stronger colour means a larger share of the actual class.</p>
      <div className="table-scroll plain">
        <table className="confusion">
          <thead>
            <tr><td /><th colSpan={labels.length} scope="colgroup">Predicted</th></tr>
            <tr><th scope="col">Actual</th>{labels.map(l => <th key={l} scope="col">{l}</th>)}</tr>
          </thead>
          <tbody>
            {labels.map(actual => {
              const total = Object.values(matrix[actual]).reduce((a, b) => a + b, 0)
              return (
                <tr key={actual}>
                  <th scope="row">{actual}</th>
                  {labels.map(predicted => {
                    const n = matrix[actual][predicted] ?? 0
                    const share = total ? n / total : 0
                    return (
                      <td key={predicted} className={`heat heat-${Math.min(4, Math.floor(share * 5))}`}
                        title={`${n} of ${total} rows that are "${actual}" were predicted as "${predicted}"`}>
                        <strong>{n}</strong><span>{Math.round(share * 100)}%</span>
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function HoldoutScores({ scores }) {
  return (
    <section className="card">
      <h2>All scores on unseen rows</h2>
      <table className="table">
        <tbody>
          {Object.entries(scores).map(([k, v]) => <tr key={k}><th scope="row">{metricName(k)}</th><td className="num">{formatScore(v)}</td></tr>)}
        </tbody>
      </table>
    </section>
  )
}
