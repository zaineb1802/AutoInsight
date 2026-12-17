// Turns the ordered event list of a job into one status per pipeline stage.
export function summarizeTimeline(stages, timeline) {
  const byKey = Object.fromEntries(stages.map(s => [s.key, { ...s, status: 'pending', runs: 0, verdict: null }]))
  const order = stages.map(s => s.key)
  for (const e of timeline) {
    if (e.type === 'stage' && byKey[e.stage]) {
      Object.assign(byKey[e.stage], { status: e.status, runs: e.attempt })
      if (e.status === 'running') byKey[e.stage].verdict = null
    } else if (e.type === 'review' && byKey[e.stage]) {
      byKey[e.stage].verdict = e.verdict
    } else if (e.type === 'loop') {
      // Everything from the target onwards has to run again.
      for (const key of order.slice(order.indexOf(e.target))) {
        byKey[key].status = 'pending'
      }
    }
  }
  return order.map(k => byKey[k])
}
