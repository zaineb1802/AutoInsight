import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Check, Copy, Download } from 'lucide-react'
import { getReport } from '../api.js'

const components = {
  table: ({ children }) => <div className="table-scroll"><table className="table">{children}</table></div>,
}

export default function ReportViewer({ jobId }) {
  const [markdown, setMarkdown] = useState(null)
  const [error, setError] = useState(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    getReport(jobId).then(d => setMarkdown(d.markdown)).catch(e => setError(e.message))
  }, [jobId])

  async function copy() {
    await navigator.clipboard.writeText(markdown)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  function download() {
    const url = URL.createObjectURL(new Blob([markdown], { type: 'text/markdown' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `autoinsight-report-${jobId.slice(0, 8)}.md`
    link.click()
    URL.revokeObjectURL(url)
  }

  if (error) return <div role="alert" className="alert alert-bad">{error}</div>
  if (!markdown) return <p className="empty">Loading the report…</p>
  return (
    <section className="card">
      <div className="card-head card-head-end">
        <button type="button" className="button" onClick={copy}>
          {copied ? <Check size={14} /> : <Copy size={14} />} {copied ? 'Copied' : 'Copy'}
        </button>
        <button type="button" className="button" onClick={download}><Download size={14} /> Markdown</button>
      </div>
      <article className="report">
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{markdown}</ReactMarkdown>
      </article>
    </section>
  )
}
