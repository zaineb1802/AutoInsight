import { useEffect, useRef } from 'react'

const TONES = [
  [/\[(FAILED|DEGRADED|ERROR)\]/, 'log-bad'],
  [/\[(RETRY|WARNING)\]/, 'log-warn'],
  [/\[(STAGE|START|DATA)\]/, 'log-stage'],
  [/\[DONE\]/, 'log-good'],
]
const tone = line => TONES.find(([pattern]) => pattern.test(line))?.[1]

export default function LogTerminal({ logs }) {
  const box = useRef(null)
  const follow = useRef(true)

  // Follow new lines unless the reader has scrolled up.
  useEffect(() => {
    if (follow.current) box.current.scrollTop = box.current.scrollHeight
  }, [logs.length])

  function onScroll() {
    const { scrollHeight, scrollTop, clientHeight } = box.current
    follow.current = scrollHeight - scrollTop - clientHeight < 40
  }

  return (
    <div ref={box} className="log" tabIndex={0} role="log" aria-label="Run log" onScroll={onScroll}>
      {logs.length === 0 && 'Waiting for the first line…'}
      {logs.map((line, i) => <div key={i} className={tone(line)}>{line}</div>)}
    </div>
  )
}
