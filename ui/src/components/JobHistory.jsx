import { X } from 'lucide-react'
import { deleteJob } from '../api.js'
import { formatScore, isActive, metricName } from '../format.js'
import StatusPill from './StatusPill.jsx'

export default function JobHistory({ jobs, activeJobId, onSelect, onDelete, onError }) {
  async function remove(id) {
    try {
      await deleteJob(id)
      onDelete(id)
    } catch (e) {
      onError(e.message)
    }
  }

  return (
    <nav className="history" aria-label="Runs">
      <h2>Runs</h2>
      {jobs.length === 0 && <p className="hint">Your runs appear here.</p>}
      <ul>
        {jobs.map(job => (
          <li key={job.job_id} className={job.job_id === activeJobId ? 'is-current' : undefined}>
            <button type="button" className="history-item" onClick={() => onSelect(job.job_id)}
              aria-current={job.job_id === activeJobId ? 'true' : undefined}>
              <span className="history-goal">{job.goal}</span>
              <span className="history-meta">
                <StatusPill job={job} />
                {job.best_score != null && <span>{metricName(job.metric)} {formatScore(job.best_score)}</span>}
              </span>
            </button>
            {!isActive(job.status) && (
              <button type="button" className="icon-button history-remove" onClick={() => remove(job.job_id)}
                aria-label={`Remove "${job.goal}" from the list`} title="Remove from the list"><X size={14} /></button>
            )}
          </li>
        ))}
      </ul>
    </nav>
  )
}
