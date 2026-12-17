import { AlertTriangle, Check, CornerUpLeft } from 'lucide-react'

const VERDICT = {
  pass:     { icon: Check,         tone: 'good', text: 'Approved' },
  retry:    { icon: CornerUpLeft,  tone: 'warn', text: 'Sent back' },
  degraded: { icon: AlertTriangle, tone: 'bad',  text: 'Could not be fixed' },
}

const ACTIONS = {
  retry: 'Run the stage again', set_task: 'Change the task type', set_metric: 'Choose a better metric',
  set_split: 'Hold out different test rows',
  full_profile: 'Profile the full dataset', exclude_columns: 'Exclude the column', reset_strategy: 'Write a new plan',
  drop_rare_classes: 'Drop the rare classes', keep_duplicates: 'Keep the repeated rows',
  enrich_features: 'Build richer features', reduce_features: 'Reduce the number of features',
  expand_candidates: 'Try more kinds of model', regularize: 'Use simpler model settings',
  balance_classes: 'Give rare classes more weight',
}

// Messages may mark column names with backticks.
const withCode = text => text.split('`').map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))

export default function ReviewPanel({ timeline, stages, live }) {
  const reviews = timeline.filter(e => e.type === 'review')
  const label = key => stages.find(s => s.key === key)?.label || key
  if (reviews.length === 0) {
    return <p className="empty">{live ? 'The first review appears here in a moment.' : 'The run stopped before any review.'}</p>
  }

  return (
    <ol className="reviews">
      {reviews.map((r, i) => {
        const { icon: Icon, tone, text } = VERDICT[r.verdict]
        return (
          <li key={i} className={`review review-${tone}`}>
            <span className={`review-icon tone-${tone}`}><Icon size={14} /></span>
            <div>
              <div className="review-title">
                <strong>{label(r.stage)}</strong>
                <span>{text}{r.verdict === 'retry' && ` to ${label(r.next_stage).toLowerCase()}`}</span>
              </div>
              {r.findings.map((f, j) => (
                <div key={j} className="finding">
                  <p>{withCode(f.message)}</p>
                  {r.verdict === 'retry' && f.route_to && <p className="finding-fix">Fix: {ACTIONS[f.action] || f.action}</p>}
                </div>
              ))}
            </div>
          </li>
        )
      })}
    </ol>
  )
}
