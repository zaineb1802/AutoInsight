import { AlertTriangle, Check, Clock, MessageCircleQuestion, X } from 'lucide-react'

function describe(job) {
  if (job.question) return ['warn', <MessageCircleQuestion size={12} />, 'Needs your answer']
  if (job.status === 'pending') return ['plain', <Clock size={12} />, 'Queued']
  if (job.status === 'running') return ['active', <span className="spinner" />, 'Running']
  if (job.status === 'failed') return ['bad', <X size={12} />, 'Failed']
  if (job.problems.length > 0) return ['warn', <AlertTriangle size={12} />, 'Done, with problems']
  return ['good', <Check size={12} />, 'Done']
}

export default function StatusPill({ job }) {
  const [tone, icon, text] = describe(job)
  return <span className={`pill tone-${tone}`}>{icon} {text}</span>
}
