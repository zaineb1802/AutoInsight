import { useState } from 'react'
import { MessageCircleQuestion } from 'lucide-react'
import { answerQuestion } from '../api.js'
import { formatDuration } from '../format.js'

const withoutPrefix = reason => reason.replace(/^suspected leakage:? ?/, '')

// The run is paused here until someone answers or the deadline passes.
export default function QuestionCard({ jobId, question }) {
  const [drop, setDrop] = useState(() => new Set(question.columns.filter(c => c.drop).map(c => c.name)))
  const [sent, setSent] = useState(false)
  const [error, setError] = useState(null)

  function set(name, dropped) {
    setDrop(prev => {
      const next = new Set(prev)
      if (dropped) next.add(name)
      else next.delete(name)
      return next
    })
  }

  async function send() {
    setSent(true)
    try {
      await answerQuestion(jobId, question.columns.map(c => c.name).filter(n => !drop.has(n)))
    } catch (e) {
      setError(e.message)
      setSent(false)
    }
  }

  return (
    <section className="card question" role="alertdialog" aria-labelledby="question-title">
      <h2 id="question-title"><MessageCircleQuestion size={18} /> Will you know these values when you predict?</h2>
      <p className="hint">
        A value recorded after the outcome gives the answer away: the model looks great in tests and fails in real use.
        Without an answer, the run continues with the choices below in {formatDuration(question.deadline - Date.now() / 1000)}.
      </p>
      <ul>
        {question.columns.map(c => (
          <li key={c.name}>
            <div><code>{c.name}</code><p className="muted">{withoutPrefix(c.reason)}</p></div>
            <div className="segmented" role="group" aria-label={c.name}>
              <button type="button" aria-pressed={!drop.has(c.name)} onClick={() => set(c.name, false)}>Yes, keep it</button>
              <button type="button" aria-pressed={drop.has(c.name)} onClick={() => set(c.name, true)}>No, drop it</button>
            </div>
          </li>
        ))}
      </ul>
      {error && <div role="alert" className="alert alert-bad">{error}</div>}
      <button type="button" className="button button-primary" disabled={sent} onClick={send}>Continue the run</button>
    </section>
  )
}
