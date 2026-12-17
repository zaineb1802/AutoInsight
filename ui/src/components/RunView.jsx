import { useMemo, useState } from 'react'
import { Download } from 'lucide-react'
import { getModelDownloadUrl } from '../api.js'
import { formatDuration, isActive, metricName } from '../format.js'
import { summarizeTimeline } from '../timeline.js'
import PredictPanel from './PredictPanel.jsx'
import QuestionCard from './QuestionCard.jsx'
import FeatureVisualizationPanel from './FeatureVisualizationPanel.jsx'
import LogTerminal from './LogTerminal.jsx'
import ReportViewer from './ReportViewer.jsx'
import ResultsDashboard from './ResultsDashboard.jsx'
import ReviewPanel from './ReviewPanel.jsx'
import StageTracker from './StageTracker.jsx'
import StatusPill from './StatusPill.jsx'

export default function RunView({ job, stages, logs, timeline }) {
  const progress = useMemo(() => summarizeTimeline(stages, timeline), [stages, timeline])
  const live = isActive(job.status)
  const done = job.status === 'done'
  const sentBack = timeline.filter(e => e.type === 'loop').length

  const tabs = [
    done && { id: 'results', label: 'Results' },
    done && job.best_model && { id: 'predict', label: 'Predict' },
    { id: 'reviews', label: 'Reviews', count: sentBack },
    done && job.plots.length > 0 && { id: 'plots', label: 'Plots' },
    done && { id: 'report', label: 'Report' },
    { id: 'log', label: 'Log' },
  ].filter(Boolean)
  // Until the reader picks a tab, show what matters most right now.
  const [picked, setPicked] = useState(null)
  // Chosen in Results, used by Predict
  const [threshold, setThreshold] = useState(null)
  const limit = threshold ?? job.threshold
  const reviewed = timeline.some(e => e.type === 'review')
  const fallback = done ? 'results' : live || reviewed ? 'reviews' : 'log'
  const current = tabs.some(t => t.id === picked) ? picked : fallback

  function moveFocus(e) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key]
    if (!step) return
    const index = tabs.findIndex(t => t.id === current)
    const next = tabs[(index + step + tabs.length) % tabs.length]
    setPicked(next.id)
    document.getElementById(`tab-${next.id}`).focus()
  }

  const facts = [
    job.target_column && ['Target', job.target_column],
    job.task_type && ['Task', job.task_type],
    job.metric && ['Metric', metricName(job.metric)],
    job.split.kind !== 'random' && ['Tested on', job.split.kind === 'time' ? `latest rows by ${job.split.column}` : `unseen ${job.split.column}`],
    ['Time', formatDuration(live ? Date.now() / 1000 - job.created_at : job.elapsed_seconds)], // the poll re-renders it every second
  ].filter(Boolean)

  return (
    <div className="stack">
      <header className="run-head">
        <div>
          <h1>{job.goal}</h1>
          <div className="run-facts">
            <StatusPill job={job} />
            {facts.map(([k, v]) => <span key={k}><span className="muted">{k}</span> {v}</span>)}
          </div>
        </div>
        {done && job.best_model && (
          <a className="button button-primary" href={getModelDownloadUrl(job.job_id)}><Download size={15} /> Download model</a>
        )}
      </header>

      <StageTracker stages={progress} live={live} />
      <p className="sr-only" role="status">{live ? job.current_stage : `Run ${job.status}`}</p>
      {job.question && <QuestionCard key={job.question.deadline} jobId={job.job_id} question={job.question} />}
      {job.error && <div role="alert" className="alert alert-bad">{job.error}</div>}

      <div className="tabs" role="tablist" aria-label="Run details" onKeyDown={moveFocus}>
        {tabs.map(t => (
          <button key={t.id} id={`tab-${t.id}`} type="button" role="tab" aria-selected={t.id === current} aria-controls="tab-panel"
            tabIndex={t.id === current ? 0 : -1} onClick={() => setPicked(t.id)}>
            {t.label}{t.count > 0 && <span className="count">{t.count} sent back</span>}
          </button>
        ))}
      </div>
      <div id="tab-panel" role="tabpanel" aria-labelledby={`tab-${current}`}>
        {current === 'results' && <ResultsDashboard job={job} threshold={limit} onThreshold={setThreshold} />}
        {current === 'reviews' && <ReviewPanel timeline={timeline} stages={stages} live={live} />}
        {current === 'predict' && <PredictPanel job={job} threshold={limit} />}
        {current === 'plots' && <FeatureVisualizationPanel jobId={job.job_id} plots={job.plots} />}
        {current === 'report' && <ReportViewer jobId={job.job_id} />}
        {current === 'log' && <LogTerminal logs={logs} />}
      </div>
    </div>
  )
}
