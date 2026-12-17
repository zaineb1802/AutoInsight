const BASE = '/api'

async function errorText(r) {
  const body = await r.text()
  try {
    const { detail } = JSON.parse(body)
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) return detail.map(d => `${d.loc?.at(-1)}: ${d.msg}`).join('; ')
  } catch { /* not JSON */ }
  return r.status >= 500 ? 'The API is not reachable. Is the backend running on port 8000?' : body
}

async function request(path, options) {
  const r = await fetch(`${BASE}${path}`, options)
  if (!r.ok) throw new Error(await errorText(r))
  return r.json()
}

const postJson = (path, body) =>
  request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

function postFile(path, file, fields = {}) {
  const form = new FormData()
  form.append('file', file)
  for (const [key, value] of Object.entries(fields)) if (value != null) form.append(key, value)
  return request(path, { method: 'POST', body: form })
}

export const uploadFile = file => postFile('/upload', file)
export const runJob = config => postJson('/run', config)
export const getStages = () => request('/stages')
export const listJobs = () => request('/jobs')
export const getJob = id => request(`/jobs/${id}`)
export const deleteJob = id => request(`/jobs/${id}`, { method: 'DELETE' })
export const getReport = id => request(`/jobs/${id}/report`)
export const answerQuestion = (id, keep) => postJson(`/jobs/${id}/answer`, { keep })
export const getInputs = id => request(`/jobs/${id}/inputs`)
export const predictFile = (id, file, threshold) => postFile(`/jobs/${id}/predict`, file, { threshold })
export const explainRow = (id, row, threshold) => postJson(`/jobs/${id}/explain`, { row, threshold })
export const getPredictionsUrl = id => `${BASE}/jobs/${id}/predictions`

export function getModelDownloadUrl(jobId) {
  return `${BASE}/jobs/${jobId}/model`
}

export function getPlotUrl(jobId, name) {
  return `${BASE}/jobs/${jobId}/plots/${encodeURIComponent(name)}`
}

// Replays a job from its start, then follows it live. EventSource reconnects by itself and
// resumes after the last event it received.
export function streamJob(jobId, { onLine, onEvent, onDone }) {
  const es = new EventSource(`${BASE}/jobs/${jobId}/logs`)
  es.onmessage = (e) => {
    if (e.data.startsWith('[STATUS:')) {
      es.close()
      onDone()
    } else {
      onLine(e.data)
    }
  }
  for (const type of ['stage', 'review', 'loop']) {
    es.addEventListener(type, (e) => onEvent(JSON.parse(e.data)))
  }
  return () => es.close()
}
