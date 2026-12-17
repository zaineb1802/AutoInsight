import { useEffect, useRef } from 'react'
import { AlertTriangle, Check, CornerUpLeft, X } from 'lucide-react'

const SHORT = {
  goal_parser: 'Goal', eda: 'Explore', strategy: 'Plan', cleaning: 'Clean', feature: 'Features',
  modeling: 'Train', evaluation: 'Evaluate', tuning: 'Tune', finalize: 'Final test', report: 'Report',
}

// The look, icon and words for one stage.
function describe(stage, live) {
  if (stage.status === 'running' && live) return ['active', <span className="spinner" />, 'Working']
  if (stage.status === 'failed') return ['bad', <X size={14} />, 'Failed']
  if (stage.verdict === 'degraded') return ['bad', <AlertTriangle size={13} />, 'Problem left']
  if (stage.verdict === 'retry') return ['again', <CornerUpLeft size={13} />, 'Sent back']
  if (stage.status === 'done') return ['good', <Check size={14} />, stage.verdict === 'pass' ? 'Approved' : 'Done']
  if (stage.runs > 0) return ['again', <CornerUpLeft size={13} />, live ? 'Runs again' : 'Stopped']
  return ['waiting', null, live ? 'Waiting' : 'Not run']
}

export default function StageTracker({ stages, live }) {
  const list = useRef(null)
  const active = live ? stages.findIndex(s => s.status === 'running') : -1

  // On narrow screens the list scrolls; keep the active stage in the middle.
  useEffect(() => {
    const step = list.current.children[active]
    if (step) list.current.scrollTo({ left: step.offsetLeft - (list.current.clientWidth - step.offsetWidth) / 2, behavior: 'smooth' })
  }, [active])

  return (
    <ol ref={list} className="tracker" aria-label="Pipeline stages" tabIndex={0}>
      {stages.map((stage, i) => {
        const [state, icon, text] = describe(stage, live)
        return (
          <li key={stage.key} className={`step step-${state}`} title={stage.label}
            aria-current={state === 'active' ? 'step' : undefined}>
            <span className="step-icon">{icon ?? i + 1}</span>
            <span className="step-name">{SHORT[stage.key] || stage.label}</span>
            <span className="step-text">{text}{stage.runs > 1 && ` (run ${stage.runs})`}</span>
          </li>
        )
      })}
    </ol>
  )
}
