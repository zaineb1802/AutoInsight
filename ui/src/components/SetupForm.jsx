import { useState } from 'react'
import { Play } from 'lucide-react'
import DataSourcePanel from './DataSourcePanel.jsx'

const SPLITS = [
  { id: 'auto',   label: 'Automatic',       hint: 'Random rows, unless the goal is about the future or the data has several rows per person or item.' },
  { id: 'random', label: 'Random rows',     hint: 'Right when every row is independent.' },
  { id: 'time',   label: 'Latest rows',     hint: 'Right for forecasting: the model is tested on dates after the ones it learned from.' },
  { id: 'group',  label: 'Unseen entities', hint: 'Right when new data brings new customers, patients or shops.' },
]

const LLMS = [
  { id: 'auto',   label: 'Auto',   hint: 'Uses Groq or Gemini if a key is set in .env, otherwise built-in rules.' },
  { id: 'groq',   label: 'Groq',   hint: 'Needs GROQ_API_KEY in .env.' },
  { id: 'gemini', label: 'Gemini', hint: 'Needs GEMINI_API_KEY in .env.' },
  { id: 'none',   label: 'No LLM', hint: 'Built-in rules only. Nothing is sent to a language model.' },
]

export default function SetupForm({ onSubmit, submitting, error }) {
  const [source, setSource] = useState(null)
  const [goal, setGoal] = useState('')
  const [llm, setLlm] = useState('auto')
  const [target, setTarget] = useState('')
  const [keep, setKeep] = useState([])
  const [keepText, setKeepText] = useState('')
  const [split, setSplit] = useState('auto')
  const [splitColumn, setSplitColumn] = useState('')
  const [missCost, setMissCost] = useState('')
  const [ask, setAsk] = useState(true)
  const [checked, setChecked] = useState(false)

  // Column choices belong to one dataset.
  const columnKey = source?.columns?.join('\n')
  const [lastColumnKey, setLastColumnKey] = useState(columnKey)
  if (columnKey !== lastColumnKey) {
    setLastColumnKey(columnKey)
    setTarget('')
    setKeep([])
    setKeepText('')
    setSplitColumn('')
  }
  const columns = source?.columns
  const needsColumn = split === 'time' || split === 'group'
  const problem = !source ? 'Choose a dataset first.' : goal.trim().length < 5 ? 'Describe what you want to predict.'
    : needsColumn && !splitColumn.trim() ? 'Choose the column that decides the test rows.' : null
  const message = (checked && problem) || error

  function submit(e) {
    e.preventDefault()
    setChecked(true)
    if (problem) return
    const { columns: _, ...data } = source
    const keepColumns = columns ? keep.filter(c => c !== target) : keepText.split(',').map(c => c.trim()).filter(Boolean)
    onSubmit({ ...data, goal: goal.trim(), llm, target: target.trim() || null, keep_columns: keepColumns, ask,
      split, split_column: needsColumn ? splitColumn.trim() : null, miss_cost: missCost ? Number(missCost) : null })
  }

  return (
    <form className="setup" onSubmit={submit}>
      <div>
        <h1>Train a model from your data</h1>
        <p className="lead">Choose a dataset and say what to predict. Agents prepare the data, compare models and check each other's work.</p>
      </div>

      <section className="card">
        <h2>Dataset</h2>
        <DataSourcePanel onChange={setSource} />
      </section>

      <section className="card">
        <h2><label htmlFor="goal">What do you want to predict?</label></h2>
        <textarea id="goal" className="input" rows={2} value={goal} onChange={e => setGoal(e.target.value)}
          placeholder="Predict which customers will churn" />

        <h3>Language model</h3>
        <div className="segmented" role="group" aria-label="Language model">
          {LLMS.map(o => (
            <button key={o.id} type="button" aria-pressed={llm === o.id} onClick={() => setLlm(o.id)}>{o.label}</button>
          ))}
        </div>
        <p className="hint">{LLMS.find(o => o.id === llm).hint}</p>

        <details className="advanced">
          <summary>More options</summary>
          <h3><label htmlFor="target">Target column</label></h3>
          <ColumnInput id="target" columns={columns} value={target} onChange={setTarget} empty="Work it out from the goal" />
          <h3 id="keep-label">Columns to always keep</h3>
          <p className="hint">Reviewers drop columns that seem to give the answer away. Select any you know will be available when you predict.</p>
          {columns ? (
            <div className="chips" role="group" aria-labelledby="keep-label">
              {columns.filter(c => c !== target).map(c => (
                <button key={c} type="button" className="chip" aria-pressed={keep.includes(c)}
                  onClick={() => setKeep(prev => (prev.includes(c) ? prev.filter(x => x !== c) : [...prev, c]))}>{c}</button>
              ))}
            </div>
          ) : (
            <input className="input" aria-labelledby="keep-label" value={keepText} onChange={e => setKeepText(e.target.value)}
              placeholder="Column names, separated by commas" />
          )}

          <h3>Test rows</h3>
          <div className="segmented" role="group" aria-label="Test rows">
            {SPLITS.map(o => (
              <button key={o.id} type="button" aria-pressed={split === o.id} onClick={() => setSplit(o.id)}>{o.label}</button>
            ))}
          </div>
          <p className="hint">{SPLITS.find(o => o.id === split).hint}</p>
          {needsColumn && (
            <>
              <h3><label htmlFor="split-column">{split === 'time' ? 'Date column' : 'Column that names the person or item'}</label></h3>
              <ColumnInput id="split-column" columns={columns} value={splitColumn} onChange={setSplitColumn} empty="Choose a column" />
            </>
          )}

          <h3><label htmlFor="miss-cost">Cost of a miss</label></h3>
          <p className="hint">For yes/no targets: how many false alarms are as bad as one missed "yes"? Leave empty to balance them by score.</p>
          <input id="miss-cost" className="input input-short" type="number" min="0.1" step="any" value={missCost}
            onChange={e => setMissCost(e.target.value)} placeholder="e.g. 5" />
        </details>
        <label className="check">
          <input type="checkbox" checked={ask} onChange={e => setAsk(e.target.checked)} />
          <span>Ask me before dropping a column that may give the answer away</span>
        </label>
      </section>

      {message && <div role="alert" className="alert alert-bad">{message}</div>}
      <button className="button button-primary button-large" disabled={submitting}>
        {submitting ? <span className="spinner" /> : <Play size={16} fill="currentColor" />} Start training
      </button>
    </form>
  )
}

// A list when the columns are known, free text for a URL or sheet that is not loaded yet.
function ColumnInput({ id, columns, value, onChange, empty }) {
  if (!columns) {
    return <input id={id} className="input" value={value} onChange={e => onChange(e.target.value)} placeholder={`Column name (empty: ${empty.toLowerCase()})`} />
  }
  return (
    <select id={id} className="input" value={value} onChange={e => onChange(e.target.value)}>
      <option value="">{empty}</option>
      {columns.map(c => <option key={c}>{c}</option>)}
    </select>
  )
}
