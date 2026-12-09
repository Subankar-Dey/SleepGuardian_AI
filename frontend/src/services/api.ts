const API = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export type JobStatus = { id: string; status: 'queued'|'running'|'completed'|'failed'; progress: number; message: string; error?: string|null; result_available: boolean }
export type VideoResult = {
  metadata: Record<string, any>; frame_results: Record<string, any>[]; posture_periods: Record<string, any>[];
  movement_events: Record<string, any>[]; respiratory_events: Record<string, any>[]; confirmed_transitions: Record<string, any>[];
  score: Record<string, any>; representative_frames: Record<string, any>[]; summary_facts: Record<string, any>;
  posture_distribution: Record<string, number>
}

async function checked(response: Response) {
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const payload = await response.json()
      const detail = payload?.detail ?? payload?.message
      if (typeof detail === 'string') message = detail
      else if (detail != null) message = JSON.stringify(detail)
    } catch {}
    throw new Error(message)
  }
  return response
}

export async function health() { return checked(await fetch(`${API}/api/health`)).then(r=>r.json()) }
export async function models() { return checked(await fetch(`${API}/api/models`)).then(r=>r.json()) }
export async function imageAnalysis(file: File, enhance: boolean) {
  const form = new FormData(); form.append('image', file); form.append('night_enhancement', String(enhance))
  return checked(await fetch(`${API}/api/analyses/image`, { method: 'POST', body: form })).then(r=>r.json())
}
export async function createVideoJob(file: File, seconds: number) {
  const form = new FormData(); form.append('video', file); form.append('sample_seconds', String(seconds))
  return checked(await fetch(`${API}/api/analyses/video`, { method: 'POST', body: form })).then(r=>r.json()) as Promise<{job_id:string}>
}
export async function createThermalJob(file: File, fps: number) {
  const form = new FormData(); form.append('video', file); form.append('analysis_fps', String(fps))
  return checked(await fetch(`${API}/api/analyses/thermal`, { method: 'POST', body: form })).then(r=>r.json()) as Promise<{job_id:string}>
}
export async function createPairJob(rgb: File, thermal: File, seconds: number, offset: number, tolerance: number) {
  const form = new FormData(); form.append('rgb_video', rgb); form.append('thermal_video', thermal); form.append('sample_seconds', String(seconds)); form.append('offset_seconds', String(offset)); form.append('tolerance_seconds', String(tolerance))
  return checked(await fetch(`${API}/api/analyses/paired`, { method:'POST', body:form })).then(r=>r.json()) as Promise<{job_id:string}>
}
export async function getJob(id: string): Promise<JobStatus> { return checked(await fetch(`${API}/api/jobs/${id}`)).then(r=>r.json()) }
export async function getResult<T>(id: string): Promise<T> { return checked(await fetch(`${API}/api/jobs/${id}/result`)).then(r=>r.json()) }
export async function createSummary(facts: Record<string, unknown>) {
  return checked(await fetch(`${API}/api/summaries`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(facts) })).then(r=>r.json())
}
export function csvUrl(id: string, table: string) { return `${API}/api/jobs/${id}/export.csv?table=${table}` }
export { API }
