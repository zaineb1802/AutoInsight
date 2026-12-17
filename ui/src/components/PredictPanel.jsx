import { useEffect, useState } from 'react'
import { Download, Upload } from 'lucide-react'
import { explainRow, getInputs, getPredictionsUrl, predictFile } from '../api.js'
import { formatScore } from '../format.js'

const SHOWN_COLUMNS = 6
const percent = p => `${(p * 100).toFixed(p > 0.1 && p < 0.9 ? 0 : 1)}%`
const show = value => (typeof value === 'number' ? formatScore(value).replace(/\.0+$/, '') : String(value ?? '–'))

export default function PredictPanel({ job, threshold }) {
  const [inputs, setInputs] = useState(null)
  const [row, setRow] = useState({})
  const [answer, setAnswer] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    getInputs(job.job_id)
      .then(list => {
        setInputs(list)
        setRow(Object.fromEntries(list.map(i => [i.name, i.typical ?? ''])))
      })
      .catch(e => setError(e.message))
  }, [job.job_id])

  async function explain(values) {
    setBusy(true)
    setError(null)
    try {
      setAnswer(await explainRow(job.job_id, values, job.threshold == null ? null : threshold))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  // A row picked from the file fills the form, so it can be changed and tried again.
  function pick(record) {
    const values = Object.fromEntries(inputs.map(i => [i.name, record[i.name] ?? '']))
    setRow(values)
    explain(values)
    document.getElementById('one-row').scrollIntoView({ behavior: 'smooth' })
  }

  if (error && !inputs) return <div role="alert" className="alert alert-bad">{error}</div>
  if (!inputs) return <p className="empty">Loading the model…</p>
  return (
    <div className="stack">
      <FilePredictions job={job} threshold={threshold} onPick={pick} />
      <section className="card" id="one-row">
        <h2>Predict one row</h2>
        <p className="hint">Starts with typical values. Change some and see what the prediction does.</p>
        <div className="predict-one">
          <form onSubmit={e => { e.preventDefault(); explain(row) }}>
            <div className="fields">
              {inputs.map(i => (
                <label key={i.name}>
                  <span>{i.name}</span>
                  <Field input={i} value={row[i.name]} onChange={v => setRow(prev => ({ ...prev, [i.name]: v }))} />
                </label>
              ))}
            </div>
            <button className="button button-primary" disabled={busy}>{busy && <span className="spinner" />} Predict</button>
          </form>
          <div aria-live="polite">
            {error && <div role="alert" className="alert alert-bad">{error}</div>}
            {answer && !error && <Answer answer={answer} target={job.target_column} threshold={job.threshold == null ? null : threshold} />}
          </div>
        </div>
      </section>
    </div>
  )
}

function Field({ input, value, onChange }) {
  if (input.options.length > 0) {
    const options = value === '' || input.options.includes(String(value)) ? input.options : [String(value), ...input.options]
    return (
      <select className="input" value={value} onChange={e => onChange(e.target.value)}>
        <option value="">(missing)</option>
        {options.map(o => <option key={o}>{o}</option>)}
      </select>
    )
  }
  return (
    <input className="input" type={input.type === 'number' ? 'number' : 'text'} step="any" value={value}
      placeholder="(missing)" onChange={e => onChange(e.target.value)} />
  )
}

function Answer({ answer, target, threshold }) {
  const classify = answer.probability != null
  const effects = answer.contributions.filter(c => Math.abs(c.effect) > 1e-9).slice(0, 8)
  const widest = Math.max(...effects.map(c => Math.abs(c.effect)), 1e-9)
  const points = v => (classify ? `${Math.abs(v * 100).toFixed(1)} pts` : formatScore(Math.abs(v)))
  return (
    <>
      <div className="stat-label">{target}</div>
      <div className="answer">{show(answer.prediction)}{classify && <small>{percent(answer.probability)} likely</small>}</div>
      {classify && answer.probability < 0.5 && threshold != null && (
        <p className="hint">Predicted below 50% because the decision threshold is {percent(threshold)}.</p>
      )}
      <h3>Why</h3>
      <p className="hint">
        {classify
          ? `A typical row has a ${percent(answer.average)} chance of "${answer.prediction}". These columns moved it.`
          : `A typical row gets ${formatScore(answer.average)}. These columns moved it.`}
      </p>
      <table className="bars effects">
        <thead className="sr-only"><tr><th>Column</th><th>Lowers or raises</th><th>Effect</th></tr></thead>
        <tbody>
          {effects.map(c => {
            const up = c.effect > 0
            const width = `${(Math.abs(c.effect) / widest) * 50}%`
            return (
              <tr key={c.column} title={`${c.column} = ${show(c.value)}: ${up ? 'raises' : 'lowers'} it by ${points(c.effect)}`}>
                <th scope="row">{c.column}<span className="muted"> {show(c.value).slice(0, 40)}</span></th>
                <td className="effect-cell">
                  <span className={`effect ${up ? 'effect-up' : 'effect-down'}`} style={{ width, [up ? 'left' : 'right']: '50%' }} />
                </td>
                <td className="num">{up ? '+' : '−'}{points(c.effect)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </>
  )
}

function FilePredictions({ job, threshold, onPick }) {
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  async function send(file) {
    if (!file) return
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await predictFile(job.job_id, file, job.threshold == null ? null : threshold))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const all = result && Object.keys(result.records[0])
  const columns = all && [...result.added, ...all.filter(c => !result.added.includes(c)).slice(0, SHOWN_COLUMNS)]
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>Predict a file</h2>
          <p className="hint">New rows with the original columns. The target column is not needed.</p>
        </div>
        <div className="actions">
          {result && <a className="button" href={getPredictionsUrl(job.job_id)} download><Download size={14} /> All predictions</a>}
          <label className="button">
            <input type="file" className="sr-only" accept=".csv,.xlsx,.xls,.json,.parquet" disabled={busy}
              onChange={e => { send(e.target.files[0]); e.target.value = '' }} />
            {busy ? <span className="spinner" /> : <Upload size={14} />} {result ? 'Another file' : 'Choose file'}
          </label>
        </div>
      </div>
      {error && <div role="alert" className="alert alert-bad">{error}</div>}
      {result && (
        <>
          <dl className="stats stats-row">
            <div><dt className="stat-label">Rows</dt><dd>{result.rows.toLocaleString('en-US')}</dd></div>
            {Object.entries(result.summary).slice(0, 5).map(([k, v]) => (
              <div key={k}>
                <dt className="stat-label">{job.task_type === 'regression' ? { min: 'Lowest', mean: 'Average', max: 'Highest' }[k] : `Predicted "${k}"`}</dt>
                <dd>{job.task_type === 'regression' ? formatScore(v) : v.toLocaleString('en-US')}</dd>
              </div>
            ))}
          </dl>
          <p className="hint">
            {result.rows > result.records.length && `First ${result.records.length} rows. `}Select <em>Why?</em> to see what drove a prediction.
          </p>
          <div className="table-scroll table-tall">
            <table className="table">
              <thead><tr><th><span className="sr-only">Explain</span></th>{columns.map(c => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>
                {result.records.map((r, i) => (
                  <tr key={i}>
                    <td><button type="button" className="link" onClick={() => onPick(r)}>Why?</button></td>
                    {columns.map(c => <td key={c}>{show(r[c]).slice(0, 30)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  )
}
