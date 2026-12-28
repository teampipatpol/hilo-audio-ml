export interface ModelStatus {
  ready: boolean
  num_samples: number
  hilo_cv_accuracy: number | null
  trained_at: string | null
}

export interface SampleRecord {
  id: string
  dice: [number, number, number]
  sum: number
  outcome: 'low' | 'high' | 'eleven' | 'triple'
  hilo_binary: 'low' | 'high'
  note: string
  file: string
  created_at: string
}

export interface SamplesResponse {
  summary: {
    total: number
    low: number
    high: number
    eleven: number
    triple: number
  }
  samples: SampleRecord[]
  model: ModelStatus
}

export interface PredictResponse {
  hilo_prediction: 'low' | 'high'
  hilo_probabilities: Record<string, number>
  outcome_probabilities: Record<string, number>
  face_probabilities: Record<string, number>
  top_1_die: { face: number; probability: number }
  top_3_dice: { face: number; probability: number }[]
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail || `Request failed (${res.status})`)
  }
  return res.json()
}

export async function fetchSamples(): Promise<SamplesResponse> {
  const res = await fetch('/api/samples')
  return handleResponse<SamplesResponse>(res)
}

export async function uploadSample(
  audioBlob: Blob,
  dice: [number, number, number],
  note: string,
): Promise<SampleRecord> {
  const form = new FormData()
  form.append('audio', audioBlob, 'sample.wav')
  form.append('die1', String(dice[0]))
  form.append('die2', String(dice[1]))
  form.append('die3', String(dice[2]))
  form.append('note', note)
  const res = await fetch('/api/samples', { method: 'POST', body: form })
  return handleResponse<SampleRecord>(res)
}

export async function deleteSample(id: string): Promise<void> {
  const res = await fetch(`/api/samples/${id}`, { method: 'DELETE' })
  await handleResponse(res)
}

export async function trainModel(): Promise<{
  status: string
  num_samples: number
  hilo_cv_accuracy: number
  trained_at: string
}> {
  const res = await fetch('/api/train', { method: 'POST' })
  return handleResponse(res)
}

export async function predictAudio(audioBlob: Blob): Promise<PredictResponse> {
  const form = new FormData()
  form.append('audio', audioBlob, 'predict.wav')
  const res = await fetch('/api/predict', { method: 'POST', body: form })
  return handleResponse<PredictResponse>(res)
}
