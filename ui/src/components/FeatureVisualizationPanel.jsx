import { useState } from 'react'
import { Download } from 'lucide-react'
import { getPlotUrl } from '../api.js'

// "01_support_tickets.png" -> "support_tickets"
const featureName = file => file.replace(/^\d+_/, '').replace(/\.png$/, '')

export default function FeatureVisualizationPanel({ jobId, plots }) {
  const [current, setCurrent] = useState(plots[0])
  return (
    <section className="card">
      <div className="card-head">
        <div className="chips" role="group" aria-label="Column">
          {plots.map(p => (
            <button key={p} type="button" className="chip" aria-pressed={p === current} onClick={() => setCurrent(p)}>{featureName(p)}</button>
          ))}
        </div>
        <a className="button" href={getPlotUrl(jobId, current)} download={current}><Download size={14} /> Image</a>
      </div>
      <img className="plot" src={getPlotUrl(jobId, current)} alt={`${featureName(current)} against the target`} />
    </section>
  )
}
