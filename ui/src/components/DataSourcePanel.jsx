import { useEffect, useState } from 'react'
import { CheckCircle2, FileSpreadsheet, Link, Upload } from 'lucide-react'
import { uploadFile } from '../api.js'

const SOURCES = [
  { id: 'file',   icon: Upload,          label: 'Upload file' },
  { id: 'url',    icon: Link,            label: 'URL' },
  { id: 'gsheet', icon: FileSpreadsheet, label: 'Google Sheets' },
]
const PREVIEW_COLUMNS = 8

export default function DataSourcePanel({ onChange }) {
  const [tab, setTab] = useState('file')
  const [file, setFile] = useState(null)
  const [url, setUrl] = useState('')
  const [sheet, setSheet] = useState('')
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState(null)

  // Report the source of the visible tab, or null while it is incomplete.
  useEffect(() => {
    if (tab === 'file') onChange(file && { source_type: 'file', file_path: file.path, columns: file.preview.columns })
    if (tab === 'url') onChange(url.trim() ? { source_type: 'url', url: url.trim() } : null)
    if (tab === 'gsheet') onChange(sheet.trim() ? { source_type: 'gsheet', gsheet_url: sheet.trim() } : null)
  }, [tab, file, url, sheet, onChange])

  async function handleFile(chosen) {
    if (!chosen || uploading) return
    setUploading(true)
    setError(null)
    setFile(null)
    try {
      setFile(await uploadFile(chosen))
    } catch (e) {
      setError(e.message)
    } finally {
      setUploading(false)
    }
  }

  return (
    <div>
      <div className="segmented" role="group" aria-label="Where the data comes from">
        {SOURCES.map(({ id, icon: Icon, label }) => (
          <button key={id} type="button" aria-pressed={tab === id} onClick={() => setTab(id)}>
            <Icon size={15} /> {label}
          </button>
        ))}
      </div>

      {tab === 'file' && (
        <label
          className={`dropzone ${dragging ? 'is-dragging' : ''} ${file ? 'is-filled' : ''}`}
          onDragOver={e => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={e => { e.preventDefault(); setDragging(false); handleFile(e.dataTransfer.files[0]) }}
        >
          <input type="file" className="sr-only" accept=".csv,.xlsx,.xls,.json,.parquet"
            onChange={e => { handleFile(e.target.files[0]); e.target.value = '' }} />
          {uploading ? (
            <><span className="spinner" /> Uploading…</>
          ) : file ? (
            <>
              <CheckCircle2 size={20} className="text-good" />
              <span><strong>{file.filename}</strong><br />
                <span className="muted">{file.preview.rows.toLocaleString('en-US')} rows, {file.preview.columns.length} columns</span>
              </span>
              <span className="dropzone-action">Replace</span>
            </>
          ) : (
            <>
              <Upload size={20} />
              <span><strong>Drop a file here, or click to choose</strong><br />
                <span className="muted">CSV, Excel, JSON or Parquet</span>
              </span>
            </>
          )}
        </label>
      )}
      {tab === 'url' && (
        <input className="input" type="url" aria-label="Dataset URL" value={url} onChange={e => setUrl(e.target.value)}
          placeholder="https://example.com/dataset.csv" />
      )}
      {tab === 'gsheet' && (
        <>
          <input className="input" type="url" aria-label="Google Sheets URL" value={sheet}
            onChange={e => setSheet(e.target.value)} placeholder="https://docs.google.com/spreadsheets/d/…" />
          <p className="hint">The sheet must be viewable by anyone with the link.</p>
        </>
      )}

      {error && <div role="alert" className="alert alert-bad">{error}</div>}
      {tab === 'file' && file && <Preview preview={file.preview} />}
    </div>
  )
}

function Preview({ preview }) {
  const columns = preview.columns.slice(0, PREVIEW_COLUMNS)
  const hidden = preview.columns.length - columns.length
  return (
    <details className="preview">
      <summary>Preview the first {preview.head.length} rows{hidden > 0 && ` (${hidden} more columns not shown)`}</summary>
      <div className="table-scroll">
        <table className="table">
          <thead><tr>{columns.map(c => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>
            {preview.head.map((row, i) => (
              <tr key={i}>{columns.map(c => <td key={c}>{String(row[c] ?? '').slice(0, 24) || '–'}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}
