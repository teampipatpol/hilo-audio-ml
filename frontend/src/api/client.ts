export interface AuthSession {
  token: string
  username: string
  is_admin?: boolean
}

export type DiceType = 'translucent' | 'opaque'
export type PlateType = 'clay' | 'normal'
export type SetupMode = 'pattern' | 'face4' | 'custom'
export type EngineVersion = 'v5' | 'v4.2'
export type ConfidenceTier = 'high' | 'medium' | 'low'

export interface BestCombo {
  dice: [number, number, number]
  sum: number
  outcome: 'low' | 'high' | 'eleven' | 'triple'
  probability: number
}

export interface OrientationInfo {
  setup_mode: SetupMode
  top_face: number | null
  front_face: number | null
  label: string
  axis_hint: string | null
}

export interface ModalityWeights {
  audio: number
  motion: number
  prev_dice: number
  equipment: number
  orientation?: number
}

export interface Recommendation {
  action: 'low' | 'high' | 'skip'
  label: string
  reason: string
}

export interface MotionTelemetry {
  has_video: number
  shake_count: number
  shake_duration_ms: number
  peak_velocity: number
  mean_velocity: number
  std_velocity: number
  vertical_ratio: number
  horizontal_energy: number
  settle_deceleration: number
  final_impact_energy: number
  active_start_ms?: number
  active_end_ms?: number
}

export interface ShakeProfile {
  has_video: boolean
  shake_count: number
  intensity_label: string
  direction_label: string
  landing_label: string
  acoustic_tone: string
  style_summary: string
}

export interface AudioDiagnostics {
  signal_quality: 'good' | 'quiet' | 'too_short'
  duration_sec: number
  raw_rms_db: number
  av_synced?: boolean
  impact_count: number
  settle_impact_count?: number
  decay_slope?: number
  low_band_ratio: number
  mid_band_ratio: number
  high_band_ratio: number
  settle_energy_ratio: number
}

export interface ModelStatus {
  ready: boolean
  engine?: EngineVersion
  brain_stage?: string | null
  scope?: 'global' | 'personal'
  source_users?: string[]
  source_user_count?: number
  num_samples: number
  multimodal_samples: number
  hilo_cv_accuracy: number | null
  baseline_cv_accuracy?: number | null
  candidate_scores?: Record<string, number> | null
  use_augmentation?: boolean | null
  use_recency?: boolean | null
  augmented_train_samples?: number | null
  mistake_samples_count?: number
  selected_strategy?: string | null
  modality_weights?: ModalityWeights | null
  trained_at: string | null
  feature_version: number | null
  needs_retrain: boolean
}

export interface SampleRecord {
  id: string
  owner?: string
  dice: [number, number, number]
  sum: number
  outcome: 'low' | 'high' | 'eleven' | 'triple'
  hilo_binary: 'low' | 'high'
  note: string
  dice_type?: DiceType
  plate_type?: PlateType
  setup_mode?: SetupMode
  top_face?: number | null
  front_face?: number | null
  motion?: MotionTelemetry | null
  prev_dice?: [number, number, number] | null
  predicted_hilo?: 'low' | 'high' | null
  prediction_correct?: boolean | null
  file: string
  created_at: string
}

export interface SamplesResponse {
  summary: {
    total: number
    multimodal: number
    low: number
    high: number
    eleven: number
    triple: number
    live_stats: {
      total_verified: number
      hits: number
      accuracy: number | null
    }
  }
  samples: SampleRecord[]
  model: ModelStatus
  engine?: EngineVersion
  storage?: 'supabase' | 'local'
  is_admin?: boolean
  scope?: 'global' | 'personal'
  total_users?: number
}

export interface PredictResponse {
  engine?: EngineVersion
  hilo_prediction: 'low' | 'high'
  hilo_probabilities: Record<string, number>
  outcome_probabilities: Record<string, number>
  face_probabilities: Record<string, number>
  top_1_die: { face: number; probability: number; tier?: ConfidenceTier }
  top_3_dice: { face: number; probability: number; tier?: ConfidenceTier }[]
  best_combo?: BestCombo
  mistake_samples_count?: number
  confidence_score: number
  confidence_level: string
  expected_sum?: number
  models_agree?: boolean
  recommendation?: Recommendation
  modality_weights?: ModalityWeights | null
  selected_strategy?: string | null
  equipment?: { dice_type: DiceType; plate_type: PlateType }
  orientation?: OrientationInfo
  shake_profile: ShakeProfile
  audio_diagnostics: AudioDiagnostics
}

const AUTH_TOKEN_KEY = 'hilo_auth_token'
const AUTH_USER_KEY = 'hilo_auth_user'
let unauthorizedListener: (() => void) | null = null

export function getStoredAuth(): AuthSession | null {
  try {
    const token = localStorage.getItem(AUTH_TOKEN_KEY)
    const username = localStorage.getItem(AUTH_USER_KEY)
    if (token && username) return { token, username }
  } catch {
    // ignore storage errors
  }
  return null
}

export function saveAuth(session: AuthSession): void {
  try {
    localStorage.setItem(AUTH_TOKEN_KEY, session.token)
    localStorage.setItem(AUTH_USER_KEY, session.username)
  } catch {
    // ignore storage errors
  }
}

export function clearAuth(): void {
  try {
    localStorage.removeItem(AUTH_TOKEN_KEY)
    localStorage.removeItem(AUTH_USER_KEY)
  } catch {
    // ignore storage errors
  }
}

export function onUnauthorized(cb: (() => void) | null): void {
  unauthorizedListener = cb
}

function authHeaders(): Record<string, string> {
  const session = getStoredAuth()
  return session ? { Authorization: `Bearer ${session.token}` } : {}
}

async function handleResponse<T>(res: Response, skipAuthLogout = false): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    if (res.status === 401 && !skipAuthLogout) {
      clearAuth()
      unauthorizedListener?.()
    }
    throw new Error(body.detail || `Request failed (${res.status})`)
  }
  return res.json()
}

export async function loginUser(username: string, password: string): Promise<AuthSession> {
  const res = await fetch('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  return handleResponse<AuthSession>(res, true)
}

export async function adminListUsers(): Promise<{ users: string[] }> {
  const res = await fetch('/api/admin/users', {
    headers: authHeaders(),
  })
  return handleResponse<{ users: string[] }>(res)
}

export async function adminCreateUser(
  username: string,
  password: string,
): Promise<{ username: string; created: boolean; users: string[] }> {
  const res = await fetch('/api/admin/users', {
    method: 'POST',
    headers: { ...authHeaders(), 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  return handleResponse<{ username: string; created: boolean; users: string[] }>(res)
}

export async function fetchMe(): Promise<{ username: string; is_admin?: boolean }> {
  const res = await fetch('/api/auth/me', { headers: authHeaders() })
  return handleResponse<{ username: string; is_admin?: boolean }>(res)
}

export async function fetchSamples(engine: EngineVersion = 'v5'): Promise<SamplesResponse> {
  const res = await fetch(`/api/samples?engine=${encodeURIComponent(engine)}`, {
    headers: authHeaders(),
  })
  return handleResponse<SamplesResponse>(res)
}

export async function uploadSample(
  audioBlob: Blob,
  dice: [number, number, number],
  note: string,
  options?: {
    motion?: MotionTelemetry | null
    prevDice?: [number, number, number] | null
    predictedHilo?: 'low' | 'high' | null
    diceType?: DiceType
    plateType?: PlateType
    setupMode?: SetupMode
    topFace?: number | null
    frontFace?: number | null
  },
): Promise<SampleRecord> {
  const form = new FormData()
  form.append('audio', audioBlob, 'sample.wav')
  form.append('die1', String(dice[0]))
  form.append('die2', String(dice[1]))
  form.append('die3', String(dice[2]))
  form.append('note', note)
  if (options?.motion) {
    form.append('motion', JSON.stringify(options.motion))
  }
  if (options?.prevDice) {
    form.append('prev_dice', JSON.stringify(options.prevDice))
  }
  if (options?.predictedHilo) {
    form.append('predicted_hilo', options.predictedHilo)
  }
  if (options?.diceType) {
    form.append('dice_type', options.diceType)
  }
  if (options?.plateType) {
    form.append('plate_type', options.plateType)
  }
  if (options?.setupMode) {
    form.append('setup_mode', options.setupMode)
  }
  if (options?.topFace != null) {
    form.append('top_face', String(options.topFace))
  }
  if (options?.frontFace != null) {
    form.append('front_face', String(options.frontFace))
  }
  const res = await fetch('/api/samples', {
    method: 'POST',
    headers: authHeaders(),
    body: form,
  })
  return handleResponse<SampleRecord>(res)
}

export async function deleteSample(id: string, owner?: string): Promise<void> {
  const qs = owner ? `?owner=${encodeURIComponent(owner)}` : ''
  const res = await fetch(`/api/samples/${id}${qs}`, {
    method: 'DELETE',
    headers: authHeaders(),
  })
  await handleResponse(res)
}

export interface TrainResult {
  status: string
  feature_version: number
  engine?: EngineVersion
  brain_stage?: string
  scope?: 'global' | 'personal'
  source_users?: string[]
  source_user_count?: number
  selected_strategy: string
  baseline_cv_accuracy: number
  candidate_scores?: Record<string, number>
  use_augmentation?: boolean
  use_recency?: boolean
  augmented_train_samples?: number
  mistake_samples_count?: number
  modality_weights: ModalityWeights
  num_samples: number
  multimodal_samples: number
  hilo_cv_accuracy: number
  trained_at: string
}

export interface TrainStatusResponse {
  status: 'idle' | 'running' | 'trained' | 'error'
  job_id?: string
  engine?: EngineVersion
  progress?: number
  stage?: string
  result?: TrainResult | null
  error?: string | null
}

export async function fetchTrainStatus(engine: EngineVersion = 'v5'): Promise<TrainStatusResponse> {
  const res = await fetch(`/api/train/status?engine=${encodeURIComponent(engine)}`, {
    headers: authHeaders(),
  })
  return handleResponse<TrainStatusResponse>(res)
}

export async function pollTrainUntilDone(
  engine: EngineVersion = 'v5',
  onProgress?: (progress: number, stage: string) => void,
): Promise<TrainResult> {
  const maxPolls = 320
  let consecutiveErrors = 0
  for (let i = 0; i < maxPolls; i++) {
    await new Promise((resolve) => setTimeout(resolve, 1500))
    let st: TrainStatusResponse
    try {
      st = await fetchTrainStatus(engine)
      consecutiveErrors = 0
    } catch (err) {
      consecutiveErrors += 1
      if (consecutiveErrors > 4) {
        throw err
      }
      continue
    }
    onProgress?.(st.progress ?? 0, st.stage ?? 'กำลังเทรนโมเดล...')
    if (st.status === 'trained' && st.result) {
      return st.result
    }
    if (st.status === 'error') {
      throw new Error(st.error || 'เทรนโมเดลไม่สำเร็จ')
    }
    if (st.status === 'idle') {
      throw new Error('งานเทรนถูกยกเลิกหรือเซิร์ฟเวอร์รีสตาร์ท กรุณากดเทรนใหม่อีกครั้ง')
    }
  }
  throw new Error('การเทรนใช้เวลานานเกินกำหนด กรุณาลองรีเฟรชหน้าเพื่อตรวจสอบสถานะครับ')
}

export async function trainModel(options?: {
  useAugmentation?: boolean
  useRecency?: boolean
  engine?: EngineVersion
  onProgress?: (progress: number, stage: string) => void
}): Promise<TrainResult> {
  const eng = options?.engine ?? 'v5'
  const res = await fetch('/api/train', {
    method: 'POST',
    headers: { ...authHeaders(), 'Content-Type': 'application/json' },
    body: JSON.stringify({
      use_augmentation: options?.useAugmentation ?? true,
      use_recency: options?.useRecency ?? true,
      engine: eng,
      async_mode: true,
    }),
  })
  const payload = await handleResponse<TrainStatusResponse & Partial<TrainResult>>(res)
  if (payload.status === 'running') {
    options?.onProgress?.(payload.progress ?? 2, payload.stage ?? 'กำลังเริ่มเทรนโมเดล...')
    return pollTrainUntilDone(eng, options?.onProgress)
  }
  if (payload.status === 'error') {
    throw new Error(payload.error || 'เทรนโมเดลไม่สำเร็จ')
  }
  if (payload.status === 'trained') {
    if (payload.result) return payload.result
    return payload as TrainResult
  }
  throw new Error('ไม่สามารถเริ่มงานเทรนโมเดลได้')
}

export interface NotifySettings {
  enabled: boolean
  only_actionable: boolean
  line_enabled: boolean
  has_line_token: boolean
  line_token_preview: string
  line_to_id: string
  telegram_enabled: boolean
  has_telegram_token: boolean
  telegram_token_preview: string
  telegram_chat_id: string
}

export interface NotifySettingsPayload {
  enabled?: boolean
  only_actionable?: boolean
  line_enabled?: boolean
  line_channel_access_token?: string
  line_to_id?: string
  clear_line_token?: boolean
  telegram_enabled?: boolean
  telegram_bot_token?: string
  telegram_chat_id?: string
  clear_telegram_token?: boolean
}

export interface NotifyTestResponse {
  ok: boolean
  results: Record<string, { ok: boolean; error?: string }>
  detail: string
}

export async function fetchNotifySettings(): Promise<NotifySettings> {
  const res = await fetch('/api/notify/settings', {
    headers: authHeaders(),
  })
  return handleResponse<NotifySettings>(res)
}

export async function updateNotifySettings(payload: NotifySettingsPayload): Promise<NotifySettings> {
  const res = await fetch('/api/notify/settings', {
    method: 'PUT',
    headers: { ...authHeaders(), 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return handleResponse<NotifySettings>(res)
}

export async function testNotifySettings(): Promise<NotifyTestResponse> {
  const res = await fetch('/api/notify/test', {
    method: 'POST',
    headers: authHeaders(),
  })
  return handleResponse<NotifyTestResponse>(res)
}

export async function predictAudio(
  audioBlob: Blob,
  options?: {
    motion?: MotionTelemetry | null
    prevDice?: [number, number, number] | null
    diceType?: DiceType
    plateType?: PlateType
    setupMode?: SetupMode
    topFace?: number | null
    frontFace?: number | null
    engine?: EngineVersion
  },
): Promise<PredictResponse> {
  const form = new FormData()
  form.append('audio', audioBlob, 'predict.wav')
  if (options?.motion) {
    form.append('motion', JSON.stringify(options.motion))
  }
  if (options?.prevDice) {
    form.append('prev_dice', JSON.stringify(options.prevDice))
  }
  if (options?.diceType) {
    form.append('dice_type', options.diceType)
  }
  if (options?.plateType) {
    form.append('plate_type', options.plateType)
  }
  if (options?.setupMode) {
    form.append('setup_mode', options.setupMode)
  }
  if (options?.topFace != null) {
    form.append('top_face', String(options.topFace))
  }
  if (options?.frontFace != null) {
    form.append('front_face', String(options.frontFace))
  }
  if (options?.engine) {
    form.append('engine', options.engine)
  }
  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: authHeaders(),
    body: form,
  })
  return handleResponse<PredictResponse>(res)
}
