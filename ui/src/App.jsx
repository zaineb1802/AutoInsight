import { useEffect, useRef, useState } from 'react'
import { BrainCircuit, Moon, Plus, Sun } from 'lucide-react'
import JobHistory from './components/JobHistory.jsx'
import RunView from './components/RunView.jsx'
import SetupForm from './components/SetupForm.jsx'
import { getJob, getStages, listJobs, runJob, streamJob } from './api.js'
import { isActive } from './format.js'

const systemTheme = () => (window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark')

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem('theme') || systemTheme())
  const [stages, setStages] = useState([])
  const [jobs, setJobs] = useState([])
  const [activeId, setActiveId] = useState(null)
  const [logs, setLogs] = useState([])
  const [timeline, setTimeline] = useState([])
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState(null)
  const stopStream = useRef(null)

  const job = jobs.find(j => j.job_id === activeId)
  const unfinished = jobs.filter(j => isActive(j.status)).map(j => j.job_id).join()

  useEffect(() => { document.documentElement.dataset.theme = theme }, [theme])

  useEffect(() => {
    Promise.all([getStages(), listJobs()])
      .then(([s, j]) => { setStages(s); setJobs(j) })
      .catch(e => setError(e.message))
    return () => stopStream.current?.()
  }, [])

  // Refresh every unfinished job, including ones that run while another is open.
  useEffect(() => {
    if (!unfinished) return
    const timer = setInterval(() => {
      for (const id of unfinished.split(',')) {
        getJob(id).then(updated => setJobs(prev => prev.map(j => (j.job_id === id ? updated : j)))).catch(() => {})
      }
    }, 1000)
    return () => clearInterval(timer)
  }, [unfinished])

  // The stream replays from the start, so new, running and finished jobs all open the same way.
  function open(id) {
    stopStream.current?.()
    stopStream.current = null
    setLogs([])
    setTimeline([])
    setError(null)
    setActiveId(id)
    if (id) {
      stopStream.current = streamJob(id, {
        onLine: line => setLogs(prev => [...prev, line]),
        onEvent: event => setTimeline(prev => [...prev, event]),
        onDone: () => {},
      })
    }
    window.scrollTo(0, 0)
  }

  async function start(config) {
    setSubmitting(true)
    setError(null)
    try {
      const created = await runJob(config)
      if (stages.length === 0) setStages(await getStages()) // the API was down when the page loaded
      setJobs(prev => [created, ...prev])
      open(created.job_id)
    } catch (e) {
      setError(e.message)
    } finally {
      setSubmitting(false)
    }
  }

  function forget(id) {
    setJobs(prev => prev.filter(j => j.job_id !== id))
    if (id === activeId) open(null)
  }

  function toggleTheme() {
    const next = theme === 'dark' ? 'light' : 'dark'
    setTheme(next)
    localStorage.setItem('theme', next)
  }

  return (
    <>
      <header className="topbar">
        <span className="brand"><BrainCircuit size={22} /> AutoInsight</span>
        {job && <button type="button" className="button" onClick={() => open(null)}><Plus size={15} /> New run</button>}
        <button type="button" className="icon-button" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </header>
      <div className="layout">
        <JobHistory jobs={jobs} activeJobId={activeId} onSelect={open} onDelete={forget} onError={setError} />
        <main>
          {/* Hidden rather than removed, so the form keeps its values for the next run */}
          <div hidden={Boolean(job)}><SetupForm onSubmit={start} submitting={submitting} error={error} /></div>
          {job && error && <div role="alert" className="alert alert-bad">{error}</div>}
          {job && <RunView key={job.job_id} job={job} stages={stages} logs={logs} timeline={timeline} />}
        </main>
      </div>
    </>
  )
}
