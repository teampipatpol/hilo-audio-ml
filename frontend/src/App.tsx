import { type FormEvent, useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  Bell,
  Brain,
  Camera,
  CheckCircle2,
  Cloud,
  Database,
  Dices,
  LogOut,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  User,
  UserPlus,
  X,
  XCircle,
} from 'lucide-react'
import {
  adminCreateUser,
  adminListUsers,
  type AuthSession,
  clearAuth,
  type ConfidenceTier,
  deleteSample,
  type DiceType,
  type EngineVersion,
  fetchMe,
  fetchNotifySettings,
  fetchSamples,
  fetchTrainStatus,
  getStoredAuth,
  type NotifySettings,
  onUnauthorized,
  type PlateType,
  pollTrainUntilDone,
  predictAudio,
  type PredictResponse,
  type SamplesResponse,
  type SetupMode,
  testNotifySettings,
  trainModel,
  updateNotifySettings,
  uploadSample,
} from './api/client'
import { AuthScreen } from './components/AuthScreen'
import { type CapturedPayload, MultimodalCapture } from './components/MultimodalCapture'

type Tab = 'collect' | 'train' | 'predict'

const OUTCOME_LABEL: Record<string, string> = {
  low: 'ต่ำ (4-10)',
  high: 'สูง (12-17)',
  eleven: '11 ไฮโล',
  triple: 'ตอง',
}

const DICE_TYPE_LABEL: Record<DiceType, string> = {
  translucent: 'ลูกใส',
  opaque: 'ลูกขุ่น',
}

const PLATE_TYPE_LABEL: Record<PlateType, string> = {
  clay: 'จานดินน้ำมัน',
  normal: 'จานปกติ',
}

const STRATEGY_LABEL: Record<string, string> = {
  full_ensemble: 'Full Ensemble (v3 ฐาน)',
  selected_ensemble: 'Selected Ensemble (v4)',
  hgb_ensemble: 'HistGradientBoosting + Ensemble (v5)',
  mlp_neural: 'Neural Network MLP (v5)',
  compact_pca: 'Compact PCA Ensemble (v4)',
}

const EQUIP_DICE_KEY = 'hilo_dice_type'
const EQUIP_PLATE_KEY = 'hilo_plate_type'
const SETUP_MODE_KEY = 'hilo_setup_mode'
const TOP_FACE_KEY = 'hilo_top_face'
const FRONT_FACE_KEY = 'hilo_front_face'
const USE_AUG_KEY = 'hilo_use_aug'
const USE_RECENCY_KEY = 'hilo_use_recency'
const AUTO_TRAIN_KEY = 'hilo_auto_train_5'
const ENGINE_KEY = 'hilo_engine_version'

function formatPct(val: unknown): string {
  const num = Number(val)
  return Number.isFinite(num) ? `${(num * 100).toFixed(1)}%` : '-'
}

function loadStoredEngine(): EngineVersion {
  try {
    const v = localStorage.getItem(ENGINE_KEY)
    if (v === 'v4.2' || v === 'v5') return v
  } catch {
    // ignore
  }
  return 'v5'
}

function resolveTier(prob: number, tier?: ConfidenceTier): ConfidenceTier {
  if (tier) return tier
  if (prob >= 0.75) return 'high'
  if (prob >= 0.55) return 'medium'
  return 'low'
}

function tierStyle(prob: number, tier?: ConfidenceTier) {
  const t = resolveTier(prob, tier)
  if (t === 'high') {
    return {
      card: 'border-emerald-400/80 bg-emerald-950/55 shadow-[0_0_16px_rgba(16,185,129,0.22)]',
      text: 'text-emerald-300',
      num: 'text-emerald-300',
      bar: 'bg-emerald-400',
      badge: 'bg-emerald-400 text-slate-950',
      label: 'ชัวร์มาก',
    }
  }
  if (t === 'medium') {
    return {
      card: 'border-amber-400/60 bg-amber-950/35',
      text: 'text-amber-300',
      num: 'text-amber-300',
      bar: 'bg-amber-400',
      badge: 'bg-amber-400/20 text-amber-200 border border-amber-400/40',
      label: 'มีลุ้น',
    }
  }
  return {
    card: 'border-slate-700 bg-slate-900/90',
    text: 'text-slate-400',
    num: 'text-slate-200',
    bar: 'bg-slate-500',
    badge: 'bg-slate-800 text-slate-400',
    label: 'รอง',
  }
}

function loadStoredBool(key: string, fallback: boolean): boolean {
  try {
    const v = localStorage.getItem(key)
    if (v === 'true') return true
    if (v === 'false') return false
  } catch {
    // ignore
  }
  return fallback
}

function validFrontFaces(top: number): number[] {
  return [1, 2, 3, 4, 5, 6].filter((f) => f !== top && f !== 7 - top)
}

function formatFaceLabel(face: number): string {
  return face === 1 ? 'หัน 1 (เอี่ยว)' : `หัน ${face}`
}

function formatOrientationBadge(
  mode?: SetupMode,
  top?: number | null,
  front?: number | null,
): string | null {
  if (!mode || mode === 'pattern') return 'หน้าลาย'
  const t = mode === 'face4' ? 4 : top
  if (!t) return 'หน้าลาย'
  return front ? `หน้า ${t} หัน ${front}` : `หน้า ${t}`
}

function loadStoredSetupMode(): SetupMode {
  try {
    const v = localStorage.getItem(SETUP_MODE_KEY)
    if (v === 'pattern' || v === 'face4' || v === 'custom') return v
  } catch {
    // ignore
  }
  return 'pattern'
}

function loadStoredTopFace(): number {
  try {
    const v = Number(localStorage.getItem(TOP_FACE_KEY))
    if ([1, 2, 3, 5, 6].includes(v)) return v
  } catch {
    // ignore
  }
  return 6
}

function loadStoredFrontFace(): number | null {
  try {
    const raw = localStorage.getItem(FRONT_FACE_KEY)
    if (!raw) return null
    const v = Number(raw)
    if (v >= 1 && v <= 6) return v
  } catch {
    // ignore
  }
  return null
}

function loadStoredDiceType(): DiceType {
  try {
    const v = localStorage.getItem(EQUIP_DICE_KEY)
    if (v === 'translucent' || v === 'opaque') return v
  } catch {
    // ignore
  }
  return 'opaque'
}

function loadStoredPlateType(): PlateType {
  try {
    const v = localStorage.getItem(EQUIP_PLATE_KEY)
    if (v === 'clay' || v === 'normal') return v
  } catch {
    // ignore
  }
  return 'clay'
}

interface DicePickerProps {
  value: [number, number, number]
  onChange: (next: [number, number, number]) => void
  title?: string
}

function DicePicker({ value, onChange, title = 'ระบุผลลูกเต๋า 3 ลูกที่ออกจริง' }: DicePickerProps) {
  const sum = value[0] + value[1] + value[2]
  const isTriple = value[0] === value[1] && value[1] === value[2]
  const label = isTriple ? 'ตอง' : sum === 11 ? '11 ไฮโล' : sum <= 10 ? 'ต่ำ' : 'สูง'

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
        <span className="rounded-md bg-slate-800 px-2.5 py-1 text-xs font-bold text-emerald-400">
          รวม {sum} ({label})
        </span>
      </div>
      <div className="space-y-2.5">
        {[0, 1, 2].map((idx) => (
          <div key={idx} className="flex items-center gap-2">
            <span className="w-12 shrink-0 text-xs text-slate-400">ลูก {idx + 1}</span>
            <div className="grid flex-1 grid-cols-6 gap-1.5">
              {[1, 2, 3, 4, 5, 6].map((n) => {
                const active = value[idx] === n
                return (
                  <button
                    key={n}
                    type="button"
                    onClick={() => {
                      const next = [...value] as [number, number, number]
                      next[idx] = n
                      onChange(next)
                    }}
                    className={`rounded-lg py-2 text-sm font-bold transition ${
                      active
                        ? 'bg-emerald-600 text-white shadow-sm ring-1 ring-emerald-400'
                        : 'border border-slate-700 bg-slate-950 text-slate-300 hover:bg-slate-800'
                    }`}
                  >
                    {n}
                  </button>
                )
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function App() {
  const [auth, setAuth] = useState<AuthSession | null>(() => getStoredAuth())
  const [checkingAuth, setCheckingAuth] = useState<boolean>(() => Boolean(getStoredAuth()))
  const [engine, setEngine] = useState<EngineVersion>(() => loadStoredEngine())
  const engineRef = useRef<EngineVersion>(engine)
  engineRef.current = engine
  const [tab, setTab] = useState<Tab>('predict')
  const [data, setData] = useState<SamplesResponse | null>(null)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Equipment & starting orientation state (persisted locally for fast round-by-round switching)
  const [diceType, setDiceType] = useState<DiceType>(() => loadStoredDiceType())
  const [plateType, setPlateType] = useState<PlateType>(() => loadStoredPlateType())
  const [setupMode, setSetupMode] = useState<SetupMode>(() => loadStoredSetupMode())
  const [topFace, setTopFace] = useState<number>(() => loadStoredTopFace())
  const [frontFace, setFrontFace] = useState<number | null>(() => loadStoredFrontFace())

  // Previous roll context (shared across collect & predict)
  const [usePrevDice, setUsePrevDice] = useState(true)
  const [prevDice, setPrevDice] = useState<[number, number, number]>([3, 3, 4])
  const prevInitRef = useRef(false)

  // Collect state
  const [collectPayload, setCollectPayload] = useState<CapturedPayload | null>(null)
  const [collectDice, setCollectDice] = useState<[number, number, number]>([1, 2, 3])
  const [note, setNote] = useState('')
  const [saving, setSaving] = useState(false)

  // Train state (Stage-2 Brain v5 options persisted locally)
  const [training, setTraining] = useState(false)
  const [trainProgress, setTrainProgress] = useState(0)
  const [trainStage, setTrainStage] = useState('')
  const [useAugmentation, setUseAugmentation] = useState<boolean>(() => loadStoredBool(USE_AUG_KEY, true))
  const [useRecency, setUseRecency] = useState<boolean>(() => loadStoredBool(USE_RECENCY_KEY, true))
  const [autoTrainOn5, setAutoTrainOn5] = useState<boolean>(() => loadStoredBool(AUTO_TRAIN_KEY, true))

  // Predict state
  const [predictPayload, setPredictPayload] = useState<CapturedPayload | null>(null)
  const [autoAnalyze, setAutoAnalyze] = useState(true)
  const [predicting, setPredicting] = useState(false)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [revealDice, setRevealDice] = useState<[number, number, number]>([2, 4, 5])
  const [savingReveal, setSavingReveal] = useState(false)
  const [lastFeedback, setLastFeedback] = useState<{ correct: boolean; summary: string } | null>(null)

  // Admin Add-User modal state
  const [showAddUser, setShowAddUser] = useState(false)
  const [newUsername, setNewUsername] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [creatingUser, setCreatingUser] = useState(false)
  const [addUserError, setAddUserError] = useState<string | null>(null)
  const [addUserSuccess, setAddUserSuccess] = useState<string | null>(null)
  const [existingUsers, setExistingUsers] = useState<string[]>([])

  // Notification Settings state (LINE Messaging API + Telegram Bot)
  const [notifySettings, setNotifySettings] = useState<NotifySettings | null>(null)
  const [showNotifyModal, setShowNotifyModal] = useState(false)
  const [notifyEnabled, setNotifyEnabled] = useState(false)
  const [notifyOnlyActionable, setNotifyOnlyActionable] = useState(false)
  const [lineEnabled, setLineEnabled] = useState(false)
  const [lineTokenInput, setLineTokenInput] = useState('')
  const [lineToIdInput, setLineToIdInput] = useState('')
  const [tgEnabled, setTgEnabled] = useState(false)
  const [tgTokenInput, setTgTokenInput] = useState('')
  const [tgChatIdInput, setTgChatIdInput] = useState('')
  const [savingNotify, setSavingNotify] = useState(false)
  const [testingNotify, setTestingNotify] = useState(false)
  const [notifyMsg, setNotifyMsg] = useState<{ ok: boolean; text: string } | null>(null)

  const handleLogout = () => {
    clearAuth()
    setAuth(null)
    setData(null)
    setResult(null)
    setCollectPayload(null)
    setPredictPayload(null)
    setStatusMsg(null)
    setErrorMsg(null)
    setLastFeedback(null)
    setNotifySettings(null)
    setShowNotifyModal(false)
    prevInitRef.current = false
  }

  const refresh = async (targetEngine?: EngineVersion) => {
    if (!getStoredAuth()) return
    const eng = targetEngine ?? engineRef.current
    try {
      const res = await fetchSamples(eng)
      setData(res)
      if (!prevInitRef.current && res.samples.length > 0) {
        setPrevDice(res.samples[0].dice)
        prevInitRef.current = true
      }
      // If model isn't trained yet, start user on Collect tab on first load
      if (!prevInitRef.current && !res.model.ready) {
        setTab('collect')
        prevInitRef.current = true
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'เชื่อมต่อ Backend ไม่ได้')
    }
  }

  useEffect(() => {
    onUnauthorized(() => handleLogout())
    if (auth) {
      fetchMe()
        .then(() => {
          setCheckingAuth(false)
        })
        .catch(() => {
          setCheckingAuth(false)
        })
    } else {
      setCheckingAuth(false)
    }
    return () => onUnauthorized(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!auth || checkingAuth) return
    void refresh(engine)
    fetchNotifySettings()
      .then((ns) => setNotifySettings(ns))
      .catch(() => {})
    let cancelled = false
    let resumedPolling = false
    fetchTrainStatus(engine)
      .then((st) => {
        if (cancelled || st.status !== 'running' || training) return
        resumedPolling = true
        setTraining(true)
        setTrainProgress(st.progress ?? 2)
        setTrainStage(st.stage || 'กำลังเทรนโมเดล...')
        return pollTrainUntilDone(engine, (pct, stage) => {
          if (!cancelled) {
            setTrainProgress(pct)
            setTrainStage(stage)
          }
        }).then(async (res) => {
          if (cancelled) return
          const strat = STRATEGY_LABEL[res.selected_strategy] ?? res.selected_strategy ?? '-'
          setStatusMsg(
            `เทรน ${engine} สำเร็จ! ผู้ชนะ: ${strat} | CV: ${formatPct(res.hilo_cv_accuracy)} (เทียบฐาน v3: ${formatPct(res.baseline_cv_accuracy)})`,
          )
          await refresh(engine)
        })
      })
      .catch((err) => {
        if (!cancelled && resumedPolling && err instanceof Error && err.message) {
          setErrorMsg(err.message)
        }
      })
      .finally(() => {
        if (!cancelled && resumedPolling) {
          setTraining(false)
          setTrainProgress(0)
          setTrainStage('')
        }
      })
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [auth, checkingAuth, engine])

  const handleSwitchEngine = (next: EngineVersion) => {
    if (next === engine) return
    setEngine(next)
    setResult(null)
    setStatusMsg(null)
    setErrorMsg(null)
    setLastFeedback(null)
    try {
      localStorage.setItem(ENGINE_KEY, next)
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    try {
      localStorage.setItem(EQUIP_DICE_KEY, diceType)
      localStorage.setItem(EQUIP_PLATE_KEY, plateType)
      localStorage.setItem(SETUP_MODE_KEY, setupMode)
      localStorage.setItem(TOP_FACE_KEY, String(topFace))
      if (frontFace != null) {
        localStorage.setItem(FRONT_FACE_KEY, String(frontFace))
      } else {
        localStorage.removeItem(FRONT_FACE_KEY)
      }
      localStorage.setItem(USE_AUG_KEY, String(useAugmentation))
      localStorage.setItem(USE_RECENCY_KEY, String(useRecency))
      localStorage.setItem(AUTO_TRAIN_KEY, String(autoTrainOn5))
    } catch {
      // ignore
    }
  }, [diceType, plateType, setupMode, topFace, frontFace, useAugmentation, useRecency, autoTrainOn5])

  const effectiveTopFace = setupMode === 'face4' ? 4 : setupMode === 'custom' ? topFace : null
  const frontChoices = effectiveTopFace ? validFrontFaces(effectiveTopFace) : []
  const safeFrontFace =
    effectiveTopFace && frontFace != null && frontChoices.includes(frontFace) ? frontFace : null

  const runPredict = async (payload: CapturedPayload) => {
    setPredicting(true)
    setErrorMsg(null)
    setLastFeedback(null)
    try {
      const res = await predictAudio(payload.audioBlob, {
        motion: payload.motion,
        prevDice: usePrevDice ? prevDice : null,
        diceType,
        plateType,
        setupMode,
        topFace: effectiveTopFace,
        frontFace: safeFrontFace,
        engine,
      })
      setResult(res)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'ทำนายผลไม่สำเร็จ')
    } finally {
      setPredicting(false)
    }
  }

  const handlePredictCaptured = (payload: CapturedPayload | null) => {
    setPredictPayload(payload)
    setLastFeedback(null)
    if (payload && autoAnalyze) {
      void runPredict(payload)
    }
  }

  const handleSaveSample = async () => {
    if (!collectPayload) return
    setSaving(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const rec = await uploadSample(collectPayload.audioBlob, collectDice, note, {
        motion: collectPayload.motion,
        prevDice: usePrevDice ? prevDice : null,
        diceType,
        plateType,
        setupMode,
        topFace: effectiveTopFace,
        frontFace: safeFrontFace,
      })
      const orientText = formatOrientationBadge(setupMode, effectiveTopFace, safeFrontFace)
      setStatusMsg(
        `บันทึกสำเร็จ: [${rec.dice.join(', ')}] รวม ${rec.sum} (${OUTCOME_LABEL[rec.outcome]}) • ${DICE_TYPE_LABEL[diceType]} + ${PLATE_TYPE_LABEL[plateType]} • ${orientText}`,
      )
      setPrevDice(rec.dice)
      setCollectPayload(null)
      await refresh()
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'บันทึกไม่สำเร็จ')
    } finally {
      setSaving(false)
    }
  }

  const handleRevealAndLearn = async () => {
    if (!predictPayload || !result) return
    setSavingReveal(true)
    setErrorMsg(null)
    try {
      const rec = await uploadSample(predictPayload.audioBlob, revealDice, 'โหมดทำนายจริง', {
        motion: predictPayload.motion,
        prevDice: usePrevDice ? prevDice : null,
        predictedHilo: result.hilo_prediction,
        diceType,
        plateType,
        setupMode,
        topFace: effectiveTopFace,
        frontFace: safeFrontFace,
      })
      const correct = Boolean(rec.prediction_correct)
      const nextTotal = (data?.summary.total ?? 0) + 1
      const nextUntrained = Math.max(0, nextTotal - (data?.model.num_samples ?? 0))
      setPrevDice(rec.dice)
      await refresh()

      let trainNote = ''
      if (engine === 'v5' && autoTrainOn5 && nextUntrained >= 5 && nextTotal >= 6) {
        setTraining(true)
        setTrainProgress(2)
        setTrainStage('กำลังเริ่มอัปเกรดโมเดล v5...')
        try {
          const tr = await trainModel({
            useAugmentation,
            useRecency,
            engine: 'v5',
            onProgress: (pct, stage) => {
              setTrainProgress(pct)
              setTrainStage(stage)
            },
          })
          const strat = STRATEGY_LABEL[tr.selected_strategy] ?? tr.selected_strategy
          trainNote = ` • อัปเกรดโมเดล v5 อัตโนมัติแล้ว (${strat}, CV ${(tr.hilo_cv_accuracy * 100).toFixed(1)}%)`
          await refresh('v5')
        } catch {
          trainNote = ' • (บันทึกเฉลยแล้ว กดเทรนใหม่ในแท็บ 2 ได้)'
        } finally {
          setTraining(false)
          setTrainProgress(0)
          setTrainStage('')
        }
      }

      setLastFeedback({
        correct,
        summary: `ออกจริง [${rec.dice.join(', ')}] รวม ${rec.sum} (${OUTCOME_LABEL[rec.outcome]}) — ทาย${
          result.hilo_prediction === 'high' ? 'สูง' : 'ต่ำ'
        }${trainNote}`,
      })
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'บันทึกเฉลยไม่สำเร็จ')
    } finally {
      setSavingReveal(false)
    }
  }

  const handleTrain = async () => {
    setTraining(true)
    setTrainProgress(2)
    setTrainStage('กำลังเริ่มเทรนโมเดล...')
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const res = await trainModel({
        useAugmentation: engine === 'v5' ? useAugmentation : false,
        useRecency: engine === 'v5' ? useRecency : false,
        engine,
        onProgress: (pct, stage) => {
          setTrainProgress(pct)
          setTrainStage(stage)
        },
      })
      const strat = STRATEGY_LABEL[res.selected_strategy] ?? res.selected_strategy ?? '-'
      const scopeText =
        res.scope === 'global'
          ? ` [Global รวม ${res.source_user_count ?? 1} บัญชี • ${res.num_samples} ตัวอย่าง]`
          : ''
      const augText =
        res.augmented_train_samples && res.augmented_train_samples > res.num_samples
          ? ` (ฝึก ${res.augmented_train_samples} คลิปรวม Augmentation)`
          : ''
      setStatusMsg(
        `เทรน ${engine} สำเร็จ!${scopeText} ผู้ชนะ: ${strat} | CV: ${formatPct(res.hilo_cv_accuracy)} (เทียบฐาน v3: ${formatPct(res.baseline_cv_accuracy)})${augText}`,
      )
      await refresh(engine)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'เทรนโมเดลไม่สำเร็จ')
    } finally {
      setTraining(false)
      setTrainProgress(0)
      setTrainStage('')
    }
  }

  const handleDelete = async (id: string, owner?: string) => {
    await deleteSample(id, owner)
    await refresh()
  }

  const handleOpenAddUser = () => {
    setShowAddUser(true)
    setAddUserError(null)
    setAddUserSuccess(null)
    setNewUsername('')
    setNewPassword('')
    adminListUsers()
      .then((res) => setExistingUsers(res.users))
      .catch(() => {})
  }

  const handleAdminCreateUser = async (e: FormEvent) => {
    e.preventDefault()
    setAddUserError(null)
    setAddUserSuccess(null)
    setCreatingUser(true)
    try {
      const res = await adminCreateUser(newUsername, newPassword)
      setAddUserSuccess(`เพิ่มบัญชี @${res.username} สำเร็จแล้ว`)
      setExistingUsers(res.users)
      setNewUsername('')
      setNewPassword('')
      void refresh()
    } catch (err) {
      setAddUserError(err instanceof Error ? err.message : 'สร้างบัญชีไม่สำเร็จ')
    } finally {
      setCreatingUser(false)
    }
  }

  const syncNotifyForm = (ns: NotifySettings) => {
    setNotifyEnabled(ns.enabled)
    setNotifyOnlyActionable(ns.only_actionable)
    setLineEnabled(ns.line_enabled)
    setLineToIdInput(ns.line_to_id)
    setLineTokenInput('')
    setTgEnabled(ns.telegram_enabled)
    setTgChatIdInput(ns.telegram_chat_id)
    setTgTokenInput('')
  }

  const handleOpenNotifyModal = () => {
    setShowNotifyModal(true)
    setNotifyMsg(null)
    if (notifySettings) {
      syncNotifyForm(notifySettings)
    }
    fetchNotifySettings()
      .then((ns) => {
        setNotifySettings(ns)
        syncNotifyForm(ns)
      })
      .catch(() => {})
  }

  const saveNotifyFromForm = async (): Promise<NotifySettings> => {
    const saved = await updateNotifySettings({
      enabled: notifyEnabled,
      only_actionable: notifyOnlyActionable,
      line_enabled: lineEnabled,
      line_channel_access_token: lineTokenInput.trim() || undefined,
      line_to_id: lineToIdInput.trim(),
      telegram_enabled: tgEnabled,
      telegram_bot_token: tgTokenInput.trim() || undefined,
      telegram_chat_id: tgChatIdInput.trim(),
    })
    setNotifySettings(saved)
    setLineTokenInput('')
    setTgTokenInput('')
    return saved
  }

  const handleSaveNotify = async (e: FormEvent) => {
    e.preventDefault()
    setSavingNotify(true)
    setNotifyMsg(null)
    try {
      await saveNotifyFromForm()
      setNotifyMsg({ ok: true, text: 'บันทึกการตั้งค่าแจ้งเตือนเรียบร้อยแล้ว (ซิงก์ขึ้น Supabase แล้ว)' })
    } catch (err) {
      setNotifyMsg({ ok: false, text: err instanceof Error ? err.message : 'บันทึกไม่สำเร็จ' })
    } finally {
      setSavingNotify(false)
    }
  }

  const handleTestNotify = async () => {
    setTestingNotify(true)
    setNotifyMsg(null)
    try {
      await saveNotifyFromForm()
      const res = await testNotifySettings()
      setNotifyMsg({ ok: res.ok, text: res.detail })
    } catch (err) {
      setNotifyMsg({ ok: false, text: err instanceof Error ? err.message : 'ทดสอบส่งข้อความไม่สำเร็จ' })
    } finally {
      setTestingNotify(false)
    }
  }

  const notifyActive = Boolean(
    notifySettings?.enabled && (notifySettings.line_enabled || notifySettings.telegram_enabled),
  )
  const activeChannelNames = [
    notifySettings?.line_enabled ? 'LINE' : null,
    notifySettings?.telegram_enabled ? 'TG' : null,
  ]
    .filter(Boolean)
    .join('+')

  const isAdmin = auth?.username === 'admin'
  const untrainedCount = Math.max(0, (data?.summary.total ?? 0) - (data?.model.num_samples ?? 0))

  const equipmentBar = (
    <div className="space-y-2.5 rounded-2xl border border-slate-800 bg-slate-900/60 p-3">
      <div className="grid grid-cols-2 gap-2.5">
        <div className="space-y-1">
          <label className="text-[11px] font-semibold text-slate-400">ชนิดลูกเต๋า</label>
          <select
            value={diceType}
            onChange={(e) => setDiceType(e.target.value as DiceType)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs font-semibold text-white"
          >
            <option value="opaque">ลูกขุ่น</option>
            <option value="translucent">ลูกใส</option>
          </select>
        </div>
        <div className="space-y-1">
          <label className="text-[11px] font-semibold text-slate-400">ชนิดจาน / ถ้วย</label>
          <select
            value={plateType}
            onChange={(e) => setPlateType(e.target.value as PlateType)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs font-semibold text-white"
          >
            <option value="clay">จานดินน้ำมัน</option>
            <option value="normal">จานปกติ</option>
          </select>
        </div>
      </div>

      {/* Starting Dice Orientation Selector (หน้าลาย / ตั้งหน้า 4 / ตั้งหน้าอื่น) */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3 border-t border-slate-800/80 pt-2.5">
        <div className={`space-y-1 ${setupMode === 'pattern' ? 'sm:col-span-3' : setupMode === 'face4' ? 'sm:col-span-2' : ''}`}>
          <label className="text-[11px] font-semibold text-slate-400">การตั้งหน้าก่อนเขย่า</label>
          <select
            value={setupMode}
            onChange={(e) => {
              const nextMode = e.target.value as SetupMode
              setSetupMode(nextMode)
              const nextTop = nextMode === 'face4' ? 4 : nextMode === 'custom' ? topFace : null
              if (nextTop && frontFace != null && !validFrontFaces(nextTop).includes(frontFace)) {
                setFrontFace(null)
              }
            }}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs font-semibold text-white"
          >
            <option value="pattern">หน้าลาย (คละหน้า / ตามรอบก่อน)</option>
            <option value="face4">ตั้งหน้า 4</option>
            <option value="custom">ตั้งหน้าอื่น (1, 2, 3, 5, 6)</option>
          </select>
        </div>

        {setupMode === 'custom' && (
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-400">หน้าหงาย</label>
            <select
              value={topFace}
              onChange={(e) => {
                const nextTop = Number(e.target.value)
                setTopFace(nextTop)
                if (frontFace != null && !validFrontFaces(nextTop).includes(frontFace)) {
                  setFrontFace(null)
                }
              }}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs font-semibold text-white"
            >
              {[1, 2, 3, 5, 6].map((f) => (
                <option key={f} value={f}>
                  หน้า {f}
                </option>
              ))}
            </select>
          </div>
        )}

        {setupMode !== 'pattern' && effectiveTopFace != null && (
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-400">หน้าหันข้างหน้า</label>
            <select
              value={safeFrontFace ?? ''}
              onChange={(e) => setFrontFace(e.target.value ? Number(e.target.value) : null)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs font-semibold text-white"
            >
              <option value="">ไม่ระบุ</option>
              {frontChoices.map((f) => (
                <option key={f} value={f}>
                  {formatFaceLabel(f)}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>
    </div>
  )

  const prevRollBar = (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-3 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <label className="flex cursor-pointer items-center gap-2 text-xs font-semibold text-slate-300 select-none">
          <input
            type="checkbox"
            checked={usePrevDice}
            onChange={(e) => setUsePrevDice(e.target.checked)}
            className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-indigo-500"
          />
          อ้างอิงหน้ารอบก่อน (Context)
        </label>
        {usePrevDice && (
          <span className="text-[11px] text-indigo-300">
            รวม {prevDice[0] + prevDice[1] + prevDice[2]} ({prevDice[0] + prevDice[1] + prevDice[2] <= 10 ? 'ต่ำ' : 'สูง'})
          </span>
        )}
      </div>
      {usePrevDice && (
        <div className="grid grid-cols-3 gap-2">
          {[0, 1, 2].map((idx) => (
            <select
              key={idx}
              value={prevDice[idx]}
              onChange={(e) => {
                const next = [...prevDice] as [number, number, number]
                next[idx] = Number(e.target.value)
                setPrevDice(next)
              }}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-center text-sm font-bold text-white"
            >
              {[1, 2, 3, 4, 5, 6].map((n) => (
                <option key={n} value={n}>
                  ลูก {idx + 1}: {n}
                </option>
              ))}
            </select>
          ))}
        </div>
      )}
    </div>
  )

  if (checkingAuth) {
    return (
      <div className="flex min-h-screen items-center justify-center text-sm text-slate-400">
        กำลังตรวจสอบบัญชี...
      </div>
    )
  }

  if (!auth) {
    return (
      <AuthScreen
        onAuthenticated={(session) => {
          prevInitRef.current = false
          setStatusMsg(null)
          setErrorMsg(null)
          setAuth(session)
        }}
      />
    )
  }

  return (
    <div className="mx-auto max-w-3xl px-4 py-6 pb-16">
      <header className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/20 text-emerald-400">
            <Dices className="h-6 w-6" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-xl font-bold text-white">Hi-Lo Multimodal ML</h1>
              <div
                className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-[11px] font-bold"
                role="group"
                aria-label="เลือกเวอร์ชันโมเดล"
              >
                <button
                  type="button"
                  onClick={() => handleSwitchEngine('v5')}
                  className={`rounded-md px-2 py-0.5 transition ${
                    engine === 'v5'
                      ? 'bg-indigo-600 text-white shadow'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  v5 ล่าสุด
                </button>
                <button
                  type="button"
                  onClick={() => handleSwitchEngine('v4.2')}
                  className={`rounded-md px-2 py-0.5 transition ${
                    engine === 'v4.2'
                      ? 'bg-amber-500 text-slate-950 shadow'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  v4.2
                </button>
              </div>
            </div>
            <p className="text-xs text-slate-400">กล้องจับการเขย่า + เสียงแยกช่วงเวลา + บริบทรอบก่อน</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs">
            โมเดล:{' '}
            {data?.model.needs_retrain ? (
              <span className="font-semibold text-amber-400">ต้องเทรนใหม่</span>
            ) : data?.model.ready ? (
              <span className="font-semibold text-emerald-400">
                พร้อมใช้ ({data.model.num_samples} ตัวอย่าง)
              </span>
            ) : (
              <span className="text-amber-400">ยังไม่เทรน</span>
            )}
          </div>
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200">
            <User className="h-3.5 w-3.5 text-emerald-400" />
            <span>@{auth.username}</span>
            {isAdmin && (
              <span className="ml-0.5 inline-flex items-center gap-0.5 rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] font-bold text-cyan-300 border border-cyan-500/40">
                <ShieldCheck className="h-3 w-3" />
                ADMIN
              </span>
            )}
          </div>
          {data?.storage === 'supabase' && (
            <div
              className="inline-flex items-center gap-1 rounded-lg border border-emerald-700/60 bg-emerald-950/60 px-2 py-1.5 text-[11px] font-semibold text-emerald-300"
              title="ข้อมูลและโมเดลถูกซิงก์เก็บถาวรบน Supabase Storage"
            >
              <Cloud className="h-3.5 w-3.5" />
              Supabase
            </div>
          )}
          <button
            type="button"
            onClick={handleOpenNotifyModal}
            className={`relative inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs transition ${
              notifyActive
                ? 'border-emerald-600/70 bg-emerald-950/50 text-emerald-200 hover:bg-emerald-900/60'
                : 'border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800 hover:text-white'
            }`}
            title="ตั้งค่าแจ้งเตือนหลังทำนายเสร็จ (LINE / Telegram)"
          >
            <Bell className="h-3.5 w-3.5" />
            แจ้งเตือน
            {notifyActive && <span className="ml-0.5 h-2 w-2 rounded-full bg-emerald-400" />}
          </button>
          <button
            type="button"
            onClick={handleLogout}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-slate-800 hover:text-white"
            title="ออกจากระบบ"
          >
            <LogOut className="h-3.5 w-3.5" />
            ออก
          </button>
          {isAdmin && (
            <button
              type="button"
              onClick={handleOpenAddUser}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-600/70 bg-cyan-950/60 px-2.5 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-900/70 hover:text-white"
              title="เพิ่มบัญชีผู้ใช้ใหม่ (Admin เท่านั้น)"
            >
              <UserPlus className="h-3.5 w-3.5" />
              เพิ่ม User
            </button>
          )}
        </div>
      </header>

      {/* Needs retrain warning */}
      {data?.model.needs_retrain && (
        <div className="mb-4 flex items-start gap-2 rounded-xl border border-amber-700/60 bg-amber-950/50 px-4 py-3 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>
            ระบบอัปเกรดเป็นโมเดล v4.1 (เพิ่มแกนตั้งหน้าเต๋า 3 มิติ: หน้าลาย / ตั้งหน้า 4) แล้ว กรุณาไปที่แท็บ{' '}
            <strong>2. เทรนโมเดล</strong> แล้วกดเทรนใหม่ครับ
          </span>
        </div>
      )}

      {/* Tabs */}
      <div className="mb-5 grid grid-cols-3 gap-2 rounded-xl bg-slate-900 p-1">
        {[
          { id: 'collect' as Tab, label: '1. เก็บข้อมูล', icon: Database },
          { id: 'train' as Tab, label: '2. เทรนโมเดล', icon: Brain },
          { id: 'predict' as Tab, label: '3. ทำนายจริง', icon: Sparkles },
        ].map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setTab(id)}
            className={`flex items-center justify-center gap-1.5 rounded-lg py-2.5 text-xs font-semibold transition sm:text-sm ${
              tab === id ? 'bg-slate-800 text-white shadow' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Icon className="h-4 w-4" />
            {label}
          </button>
        ))}
      </div>

      {statusMsg && (
        <div className="mb-4 rounded-xl border border-emerald-800 bg-emerald-950/60 px-4 py-2.5 text-sm text-emerald-300">
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="mb-4 rounded-xl border border-rose-800 bg-rose-950/60 px-4 py-2.5 text-sm text-rose-300">
          {errorMsg}
        </div>
      )}

      {/* TAB 1: COLLECT */}
      {tab === 'collect' && (
        <div className="space-y-4">
          {equipmentBar}
          {prevRollBar}
          <MultimodalCapture
            onCaptured={setCollectPayload}
            label="เริ่มจับกล้อง + เสียง เพื่อเก็บข้อมูล"
            autoStopDefault={false}
          />
          <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/75 p-4">
            <DicePicker value={collectDice} onChange={setCollectDice} />
            <div>
              <label className="text-xs text-slate-400">หมายเหตุเพิ่มเติม (ถ้ามี)</label>
              <input
                type="text"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="เช่น เขย่าสั้น 1 ที / วางแรง"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-500"
              />
            </div>
            <button
              disabled={!collectPayload || saving}
              onClick={handleSaveSample}
              className="w-full rounded-xl bg-emerald-600 py-3 text-sm font-bold text-white transition hover:bg-emerald-500 disabled:opacity-40"
            >
              {saving ? 'กำลังบันทึก...' : 'บันทึกเสียง + การเขย่าลง Dataset'}
            </button>
          </div>
        </div>
      )}

      {/* TAB 2: TRAIN */}
      {tab === 'train' && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            {[
              { label: 'ทั้งหมด', val: data?.summary.total ?? 0 },
              { label: 'กล้อง+เสียง', val: data?.summary.multimodal ?? 0 },
              {
                label: 'ต่ำ / สูง',
                val: `${data?.summary.low ?? 0} / ${data?.summary.high ?? 0}`,
              },
              {
                label: 'CV Accuracy',
                val:
                  data?.model.hilo_cv_accuracy != null
                    ? `${(data.model.hilo_cv_accuracy * 100).toFixed(1)}%`
                    : '-',
              },
              {
                label: 'สถิติทายจริง',
                val:
                  data?.summary.live_stats.accuracy != null
                    ? `${(data.summary.live_stats.accuracy * 100).toFixed(0)}% (${data.summary.live_stats.hits}/${data.summary.live_stats.total_verified})`
                    : '-',
              },
            ].map((c) => (
              <div key={c.label} className="rounded-xl border border-slate-800 bg-slate-900/75 p-3 text-center">
                <div className="text-[11px] text-slate-400">{c.label}</div>
                <div className="mt-1 text-lg font-bold text-white">{c.val}</div>
              </div>
            ))}
          </div>

          {isAdmin && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-700/60 bg-cyan-950/40 px-4 py-3 text-xs text-cyan-200">
              <div className="flex items-center gap-2 font-semibold">
                <ShieldCheck className="h-4 w-4 shrink-0 text-cyan-300" />
                <span>
                  โหมด Admin — รวมข้อมูลจากทุกยูสเซอร์ ({data?.summary.total ?? 0} รายการ จาก{' '}
                  {data?.total_users ?? 1} บัญชี)
                </span>
              </div>
              {data?.model.scope === 'global' && (
                <span className="rounded-full bg-cyan-500/20 px-2.5 py-0.5 text-[10px] font-bold text-cyan-200 border border-cyan-400/40">
                  Global Model ({data.model.source_user_count ?? 1} บัญชี)
                </span>
              )}
            </div>
          )}

          {engine === 'v5' ? (
            <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5 text-xs text-slate-300">
              <label className="flex cursor-pointer items-center gap-2 select-none">
                <input
                  type="checkbox"
                  checked={useAugmentation}
                  onChange={(e) => setUseAugmentation(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-emerald-500"
                />
                <span>Audio Augmentation (จำลองเสียงฝึก x2 ทนเสียงรบกวน)</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2 select-none">
                <input
                  type="checkbox"
                  checked={useRecency}
                  onChange={(e) => setUseRecency(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-indigo-500"
                />
                <span>Recency Weighting (เน้นน้ำหนักรอบล่าสุด)</span>
              </label>
            </div>
          ) : (
            <div className="rounded-xl border border-amber-600/50 bg-amber-950/35 px-3.5 py-2.5 text-xs text-amber-200">
              <strong>โหมดล็อก v4.2:</strong> ใช้เฉพาะ Ensemble / SelectKBest / PCA (ไม่ใช้
              MLP / HGB / Augmentation / Recency) และแยกไฟล์โมเดลจาก v5 ไม่เขียนทับกันครับ
            </div>
          )}

          <button
            disabled={training}
            onClick={handleTrain}
            className={`w-full rounded-xl py-3.5 text-sm font-bold text-white transition disabled:opacity-50 ${
              engine === 'v4.2'
                ? 'bg-amber-600 hover:bg-amber-500'
                : isAdmin
                  ? 'bg-cyan-600 hover:bg-cyan-500'
                  : 'bg-indigo-600 hover:bg-indigo-500'
            }`}
          >
            {training
              ? `${trainStage || `กำลังเทรนโมเดล ${engine}...`} (${trainProgress}%)`
              : isAdmin
                ? `เทรน Global Master Model ${engine} (รวมข้อมูลทุกยูสเซอร์)`
                : `เทรนโมเดล ${engine} (Auto-ML คัดตัวที่แม่นที่สุด)`}
          </button>

          {training && (
            <div className="space-y-1.5 rounded-xl border border-indigo-500/40 bg-indigo-950/30 p-3">
              <div className="flex items-center justify-between text-xs text-indigo-200">
                <span className="font-medium">{trainStage || 'กำลังเทรนโมเดล...'}</span>
                <span className="font-bold tabular-nums">{trainProgress}%</span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-indigo-400 transition-all duration-500"
                  style={{ width: `${Math.max(4, Math.min(100, trainProgress))}%` }}
                />
              </div>
              <p className="text-[11px] text-slate-400">
                ทำงานเบื้องหลังบนเซิร์ฟเวอร์ — ไม่หลุด Timeout แม้ใช้เวลานานครับ
              </p>
            </div>
          )}

          {/* Auto-ML Leaderboard (v5) */}
          {data?.model.candidate_scores && Object.keys(data.model.candidate_scores).length > 0 && (
            <div className="space-y-2.5 rounded-2xl border border-slate-800 bg-slate-900/75 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-slate-200">
                  ตารางแข่ง Auto-ML Leaderboard (คะแนน CV บนเสียงจริงเท่านั้น)
                </h3>
                <div className="flex flex-wrap items-center gap-1.5">
                  {data.model.augmented_train_samples != null &&
                    data.model.augmented_train_samples > data.model.num_samples && (
                      <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 border border-emerald-500/30">
                        ฝึก {data.model.augmented_train_samples} คลิป (รวม Augmentation)
                      </span>
                    )}
                  {engine === 'v5' && (data.model.mistake_samples_count ?? 0) > 0 && (
                    <span className="rounded bg-rose-500/15 px-2 py-0.5 text-[10px] font-semibold text-rose-300 border border-rose-500/30">
                      เน้นบทเรียนทายพลาด {data.model.mistake_samples_count} รอบ (1.85x)
                    </span>
                  )}
                </div>
              </div>
              <div className="space-y-2">
                {Object.entries(data.model.candidate_scores)
                  .sort((a, b) => b[1] - a[1])
                  .map(([key, score]) => {
                    const pct = Math.round(score * 1000) / 10
                    const isWinner = key === data.model.selected_strategy
                    return (
                      <div key={key} className="space-y-1">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <div className="flex items-center gap-1.5">
                            <span className={isWinner ? 'font-bold text-amber-300' : 'text-slate-300'}>
                              {STRATEGY_LABEL[key] ?? key}
                            </span>
                            {isWinner && (
                              <span className="rounded bg-amber-400 px-1.5 py-0.5 text-[9px] font-black text-slate-950">
                                ชนะ
                              </span>
                            )}
                          </div>
                          <span className={isWinner ? 'font-bold text-amber-300' : 'text-slate-400'}>
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={isWinner ? 'h-full bg-amber-400' : 'h-full bg-slate-500'}
                            style={{ width: `${Math.min(100, Math.max(2, pct))}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}
              </div>
            </div>
          )}

          {/* Auto-ML Strategy & Modality Weights */}
          {data?.model.ready && !data.model.needs_retrain && (
            <div className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/75 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-200">
                  กลยุทธ์ที่ชนะ:{' '}
                  <span className="text-indigo-300">
                    {STRATEGY_LABEL[data.model.selected_strategy || ''] ?? data.model.selected_strategy ?? '-'}
                  </span>
                </span>
                {data.model.baseline_cv_accuracy != null && data.model.hilo_cv_accuracy != null && (
                  <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 text-[11px] font-semibold text-emerald-300 border border-emerald-500/30">
                    CV {(data.model.hilo_cv_accuracy * 100).toFixed(1)}% vs ฐาน v3{' '}
                    {(data.model.baseline_cv_accuracy * 100).toFixed(1)}%
                  </span>
                )}
              </div>

              {data.model.modality_weights && (
                <div className="space-y-1.5">
                  <div className="text-[11px] text-slate-400">น้ำหนักการตัดสินใจของ AI</div>
                  <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="bg-emerald-500"
                      style={{ width: `${data.model.modality_weights.audio}%` }}
                      title={`เสียง ${data.model.modality_weights.audio}%`}
                    />
                    <div
                      className="bg-amber-400"
                      style={{ width: `${data.model.modality_weights.motion}%` }}
                      title={`กล้อง ${data.model.modality_weights.motion}%`}
                    />
                    <div
                      className="bg-indigo-400"
                      style={{ width: `${data.model.modality_weights.prev_dice}%` }}
                      title={`รอบก่อน ${data.model.modality_weights.prev_dice}%`}
                    />
                    <div
                      className="bg-sky-400"
                      style={{ width: `${data.model.modality_weights.equipment}%` }}
                      title={`อุปกรณ์ ${data.model.modality_weights.equipment}%`}
                    />
                    <div
                      className="bg-fuchsia-400"
                      style={{ width: `${data.model.modality_weights.orientation ?? 0}%` }}
                      title={`ตั้งหน้าเต๋า ${data.model.modality_weights.orientation ?? 0}%`}
                    />
                  </div>
                  <div className="flex flex-wrap gap-3 text-[11px] text-slate-300">
                    <span>
                      <span className="mr-1 inline-block h-2 w-2 rounded-full bg-emerald-500" />
                      เสียง {data.model.modality_weights.audio}%
                    </span>
                    <span>
                      <span className="mr-1 inline-block h-2 w-2 rounded-full bg-amber-400" />
                      กล้อง {data.model.modality_weights.motion}%
                    </span>
                    <span>
                      <span className="mr-1 inline-block h-2 w-2 rounded-full bg-indigo-400" />
                      รอบก่อน {data.model.modality_weights.prev_dice}%
                    </span>
                    <span>
                      <span className="mr-1 inline-block h-2 w-2 rounded-full bg-sky-400" />
                      อุปกรณ์ {data.model.modality_weights.equipment}%
                    </span>
                    <span>
                      <span className="mr-1 inline-block h-2 w-2 rounded-full bg-fuchsia-400" />
                      ตั้งหน้าเต๋า {data.model.modality_weights.orientation ?? 0}%
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4">
            <h3 className="mb-3 text-sm font-semibold text-slate-300">รายการข้อมูลล่าสุด</h3>
            <div className="max-h-80 space-y-2 overflow-y-auto">
              {data?.samples.length === 0 && (
                <p className="py-4 text-center text-xs text-slate-500">ยังไม่มีข้อมูล</p>
              )}
              {data?.samples.map((s) => (
                <div
                  key={s.id}
                  className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs"
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-bold text-white">[{s.dice.join('-')}]</span>
                    <span className="text-slate-400">รวม {s.sum}</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-400">
                      {OUTCOME_LABEL[s.outcome]}
                    </span>
                    {s.dice_type && (
                      <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] text-sky-300">
                        {DICE_TYPE_LABEL[s.dice_type] ?? s.dice_type}
                      </span>
                    )}
                    {s.plate_type && (
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
                        {PLATE_TYPE_LABEL[s.plate_type] ?? s.plate_type}
                      </span>
                    )}
                    {s.setup_mode && (
                      <span className="rounded bg-fuchsia-500/15 px-1.5 py-0.5 text-[10px] text-fuchsia-300">
                        {formatOrientationBadge(s.setup_mode, s.top_face, s.front_face)}
                      </span>
                    )}
                    {s.motion?.has_video ? (
                      <span className="inline-flex items-center gap-1 rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] text-indigo-300">
                        <Camera className="h-3 w-3" />
                        {s.motion.shake_count}x
                      </span>
                    ) : null}
                    {s.prediction_correct === true && (
                      <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                        ทายถูก
                      </span>
                    )}
                    {s.prediction_correct === false && (
                      <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-[10px] text-rose-300">
                        ทายพลาด
                      </span>
                    )}
                    {isAdmin && s.owner && (
                      <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-300 border border-cyan-500/30">
                        @{s.owner}
                      </span>
                    )}
                    {s.note && <span className="text-slate-500">({s.note})</span>}
                  </div>
                  <button
                    onClick={() => handleDelete(s.id, isAdmin ? s.owner : undefined)}
                    className="shrink-0 text-slate-500 hover:text-rose-400"
                    title="ลบ"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: PREDICT */}
      {tab === 'predict' && (
        <div className="space-y-4">
          {untrainedCount > 0 && (data?.summary.total ?? 0) >= 6 && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-600/50 bg-indigo-950/40 px-3.5 py-2.5 text-xs text-indigo-200">
              <span>
                มีข้อมูลใหม่ที่ยังไม่เทรน <strong>+{untrainedCount} รอบ</strong>
              </span>
              <button
                type="button"
                disabled={training}
                onClick={handleTrain}
                className="rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-bold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                {training ? `กำลังอัปเกรด ${trainProgress}%` : 'อัปเกรดโมเดลเลย'}
              </button>
            </div>
          )}
          {equipmentBar}
          {prevRollBar}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={handleOpenNotifyModal}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${
                notifyActive
                  ? 'border-emerald-600/60 bg-emerald-950/40 text-emerald-300 hover:bg-emerald-900/50'
                  : 'border-slate-700 bg-slate-900/80 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
            >
              <Bell className="h-3.5 w-3.5" />
              {notifyActive
                ? `แจ้งเตือน: เปิด (${activeChannelNames})`
                : 'ตั้งค่าแจ้งเตือน LINE / Telegram'}
            </button>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300 select-none">
              <input
                type="checkbox"
                checked={autoAnalyze}
                onChange={(e) => setAutoAnalyze(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-emerald-500"
              />
              วิเคราะห์ทันทีหลังหยุดอัด
            </label>
          </div>

          <MultimodalCapture
            onCaptured={handlePredictCaptured}
            label="จับกล้อง + เสียงเพื่อวิเคราะห์รอบนี้"
            autoStopDefault={true}
          />

          <button
            disabled={!predictPayload || predicting}
            onClick={() => predictPayload && void runPredict(predictPayload)}
            className="w-full rounded-xl bg-emerald-600 py-3.5 text-sm font-bold text-white transition hover:bg-emerald-500 disabled:opacity-40"
          >
            {predicting
              ? `กำลังวิเคราะห์เสียง + การเขย่า (${engine})...`
              : `วิเคราะห์ความน่าจะเป็น (${engine})`}
          </button>

          {result && (
            <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/85 p-5">
              {/* Smart Recommendation Banner */}
              {result.recommendation && (
                <div
                  className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-4 py-3 ${
                    result.recommendation.action === 'skip'
                      ? 'border-amber-500/50 bg-amber-950/40 text-amber-200'
                      : 'border-emerald-500/50 bg-emerald-950/40 text-emerald-200'
                  }`}
                >
                  <div>
                    <div className="text-sm font-black">{result.recommendation.label}</div>
                    <div className="text-xs opacity-90">{result.recommendation.reason}</div>
                  </div>
                  {result.expected_sum != null && (
                    <div className="text-right text-xs">
                      <div className="opacity-75">แต้มรวมคาดการณ์</div>
                      <div className="text-base font-bold">{result.expected_sum.toFixed(1)}</div>
                    </div>
                  )}
                </div>
              )}

              {/* Confidence, Agreement & Signal Quality */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full px-3 py-1 text-xs font-bold ${
                      result.confidence_level === 'สูง'
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                        : result.confidence_level === 'ปานกลาง'
                          ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                          : 'bg-slate-800 text-slate-300 border border-slate-700'
                    }`}
                  >
                    ความมั่นใจ: {result.confidence_level} ({result.confidence_score}%)
                  </span>
                  {result.models_agree != null && (
                    <span
                      className={`rounded-full px-2.5 py-1 text-[11px] font-semibold border ${
                        result.models_agree
                          ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                          : 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                      }`}
                    >
                      {result.models_agree ? 'สูง-ต่ำ / หน้า 1-6 สอดคล้องกัน' : 'สูง-ต่ำ / หน้า 1-6 ขัดแย้งกัน'}
                    </span>
                  )}
                  {result.engine && (
                    <span
                      className={`rounded-full px-2.5 py-1 text-[11px] font-bold border ${
                        result.engine === 'v4.2'
                          ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                          : 'bg-indigo-500/20 text-indigo-300 border-indigo-500/40'
                      }`}
                    >
                      โหมด {result.engine}
                    </span>
                  )}
                  {result.audio_diagnostics.av_synced && (
                    <span className="rounded-full bg-indigo-500/20 px-2.5 py-1 text-[11px] font-semibold text-indigo-300 border border-indigo-500/30">
                      AV-Sync
                    </span>
                  )}
                </div>
                {result.audio_diagnostics.signal_quality !== 'good' && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/20 px-2.5 py-1 text-[11px] font-semibold text-rose-300 border border-rose-500/40">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    {result.audio_diagnostics.signal_quality === 'too_short'
                      ? 'เสียงสั้นเกินไป'
                      : 'เสียงเบาเกินไป'}
                  </span>
                )}
              </div>

              {/* Shake Physics Card */}
              <div className="space-y-2 rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-3.5">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-indigo-300">
                  <Activity className="h-4 w-4" />
                  ฟิสิกส์การเขย่า & โทนเสียง
                </div>
                <p className="text-xs leading-relaxed text-slate-200">
                  {result.shake_profile.style_summary}
                </p>
                {result.orientation && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="rounded bg-fuchsia-500/15 px-2 py-0.5 font-semibold text-fuchsia-300 border border-fuchsia-500/30">
                      {result.orientation.label}
                    </span>
                    {result.orientation.axis_hint && (
                      <span className="text-fuchsia-200/90">{result.orientation.axis_hint}</span>
                    )}
                  </div>
                )}
                <div className="flex flex-wrap gap-1.5 text-[11px]">
                  <span className="rounded bg-slate-900 px-2 py-0.5 text-slate-300 border border-slate-700">
                    โทน: {result.shake_profile.acoustic_tone}
                  </span>
                  <span className="rounded bg-slate-900 px-2 py-0.5 text-slate-300 border border-slate-700">
                    กระทบ: {result.audio_diagnostics.impact_count} จังหวะ
                  </span>
                  <span className="rounded bg-slate-900 px-2 py-0.5 text-slate-300 border border-slate-700">
                    ต่ำ/กลาง/สูง:{' '}
                    {Math.round(result.audio_diagnostics.low_band_ratio * 100)}%/
                    {Math.round(result.audio_diagnostics.mid_band_ratio * 100)}%/
                    {Math.round(result.audio_diagnostics.high_band_ratio * 100)}%
                  </span>
                </div>
              </div>

              {/* High / Low */}
              <div>
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    ผลทำนาย สูง / ต่ำ
                  </span>
                  <span className="rounded-full bg-emerald-500/20 px-3 py-0.5 text-sm font-bold text-emerald-300">
                    แนะนำ: {result.hilo_prediction === 'high' ? 'สูง' : 'ต่ำ'}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  {(['low', 'high'] as const).map((k) => {
                    const pct = Math.round((result.hilo_probabilities[k] ?? 0) * 100)
                    return (
                      <div key={k} className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                        <div className="flex justify-between text-sm font-semibold">
                          <span>{k === 'low' ? 'ต่ำ (≤10)' : 'สูง (≥11)'}</span>
                          <span className="text-emerald-400">{pct}%</span>
                        </div>
                        <div className="mt-2 h-2.5 overflow-hidden rounded-full bg-slate-800">
                          <div className="h-full bg-emerald-500 transition-all" style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
                {(result.outcome_probabilities.eleven != null ||
                  result.outcome_probabilities.triple != null) && (
                  <div className="mt-2 flex flex-wrap gap-2 text-xs">
                    {result.outcome_probabilities.eleven != null && (
                      <span className="rounded-lg border border-amber-500/30 bg-amber-950/30 px-2.5 py-1 text-amber-300">
                        11 ไฮโล: {Math.round(result.outcome_probabilities.eleven * 100)}%
                      </span>
                    )}
                    {result.outcome_probabilities.triple != null && (
                      <span className="rounded-lg border border-rose-500/30 bg-rose-950/30 px-2.5 py-1 text-rose-300">
                        ตอง: {Math.round(result.outcome_probabilities.triple * 100)}%
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* Top-1 & Top-3 Dice with Confidence Color Tiers (Green >=75%, Yellow 55-74%, Slate <55%) */}
              {(() => {
                const top1Style = tierStyle(result.top_1_die.probability, result.top_1_die.tier)
                return (
                  <div className="space-y-3">
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div className={`rounded-xl border p-3.5 transition ${top1Style.card}`}>
                        <div className="flex items-center justify-between gap-2">
                          <span className={`text-xs font-semibold ${top1Style.text}`}>
                            เต็ง 1 ลูกที่มั่นใจที่สุด
                          </span>
                          <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${top1Style.badge}`}>
                            {top1Style.label}
                          </span>
                        </div>
                        <div className="mt-1 flex items-baseline gap-2">
                          <span className={`text-3xl font-black ${top1Style.num}`}>
                            หน้า {result.top_1_die.face}
                          </span>
                          <span className={`text-sm font-bold ${top1Style.text}`}>
                            ({Math.round(result.top_1_die.probability * 100)}%)
                          </span>
                        </div>
                      </div>
                      <div className="rounded-xl border border-slate-700 bg-slate-950/60 p-3.5">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="font-semibold text-slate-200">3 ลูกที่มีโอกาสออกสูงสุด</span>
                          {result.engine === 'v5' && (
                            <span className="text-[10px] text-emerald-300">ซิงก์ตรงกับ สูง/ต่ำ</span>
                          )}
                        </div>
                        <div className="mt-2 flex gap-2">
                          {result.top_3_dice.map((d) => {
                            const st = tierStyle(d.probability, d.tier)
                            return (
                              <div
                                key={d.face}
                                className={`flex-1 rounded-lg border py-1.5 px-1 text-center transition ${st.card}`}
                              >
                                <div className={`text-lg font-black ${st.num}`}>{d.face}</div>
                                <div className={`text-[11px] font-bold ${st.text}`}>
                                  {Math.round(d.probability * 100)}%
                                </div>
                                <span
                                  className={`mt-1 inline-block rounded px-1.5 py-0.5 text-[9px] font-bold ${st.badge}`}
                                >
                                  {st.label}
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    </div>

                    {/* Best 3-Dice Combo matching High/Low side */}
                    {result.best_combo && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/30 bg-emerald-950/20 px-3.5 py-2.5 text-xs">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-slate-300">ชุด 3 ลูกที่สอดคล้องกับสูง/ต่ำสุด:</span>
                          <span className="rounded-md bg-slate-950 px-2 py-0.5 font-black text-emerald-300 border border-emerald-500/40">
                            [{result.best_combo.dice.join(' - ')}]
                          </span>
                          <span className="text-slate-300">
                            รวม {result.best_combo.sum} ({OUTCOME_LABEL[result.best_combo.outcome]})
                          </span>
                        </div>
                        <div className="flex items-center gap-2 text-[10px] text-slate-400">
                          <span className="inline-flex items-center gap-1">
                            <span className="h-2 w-2 rounded-full bg-emerald-400" />
                            ≥75% ชัวร์มาก
                          </span>
                          <span className="inline-flex items-center gap-1">
                            <span className="h-2 w-2 rounded-full bg-amber-400" />
                            55–74% มีลุ้น
                          </span>
                          <span className="inline-flex items-center gap-1">
                            <span className="h-2 w-2 rounded-full bg-slate-500" />
                            &lt;55% รอง
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                )
              })()}

              {/* All 6 Faces */}
              <div>
                <div className="mb-2 text-xs font-semibold text-slate-400">
                  ความน่าจะเป็นของหน้าลูกเต๋า 1–6 (โอกาสที่แต่ละหน้าจะปรากฏใน 3 ลูก)
                </div>
                <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
                  {[1, 2, 3, 4, 5, 6].map((face) => {
                    const prob = result.face_probabilities[String(face)] ?? 0
                    const pct = Math.round(prob * 100)
                    const st = tierStyle(prob)
                    return (
                      <div key={face} className={`rounded-lg border p-2 text-center transition ${st.card}`}>
                        <div className={`text-xs font-semibold ${st.text}`}>หน้า {face}</div>
                        <div className={`mt-0.5 text-base font-black ${st.num}`}>{pct}%</div>
                        <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-800/80">
                          <div className={`h-full ${st.bar}`} style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* 1-Tap Reveal & Learn */}
              <div className="space-y-3 rounded-xl border border-slate-700 bg-slate-950/70 p-4">
                <DicePicker
                  value={revealDice}
                  onChange={setRevealDice}
                  title="เฉลยผลจริงหลังเปิดฝา (บันทึกเพื่อสอนโมเดลต่อ)"
                />
                {engine === 'v5' && (
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300 select-none">
                    <input
                      type="checkbox"
                      checked={autoTrainOn5}
                      onChange={(e) => setAutoTrainOn5(e.target.checked)}
                      className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-indigo-500"
                    />
                    เทรนอัตโนมัติทุก 5 เฉลย (Auto-Train v5)
                  </label>
                )}
                <button
                  disabled={!predictPayload || savingReveal || training}
                  onClick={handleRevealAndLearn}
                  className="w-full rounded-xl bg-indigo-600 py-2.5 text-sm font-bold text-white transition hover:bg-indigo-500 disabled:opacity-40"
                >
                  {savingReveal
                    ? 'กำลังบันทึกเฉลย...'
                    : training
                      ? 'กำลังอัปเกรดโมเดลอัตโนมัติ...'
                      : 'บันทึกเฉลย + เก็บเข้า Dataset'}
                </button>
                {lastFeedback && (
                  <div
                    className={`flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold ${
                      lastFeedback.correct
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                        : 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                    }`}
                  >
                    {lastFeedback.correct ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                    ) : (
                      <XCircle className="h-4 w-4 shrink-0" />
                    )}
                    <span>
                      {lastFeedback.correct ? 'ทายถูก! ' : 'ทายพลาด — '}
                      {lastFeedback.summary}
                    </span>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Notification Settings Modal (LINE Messaging API + Telegram Bot) */}
      {showNotifyModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 px-4 py-6 backdrop-blur-sm overflow-y-auto"
          onClick={() => setShowNotifyModal(false)}
        >
          <div
            className="w-full max-w-md space-y-4 rounded-2xl border border-emerald-700/50 bg-slate-900 p-5 shadow-2xl my-auto max-h-[90vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-300">
                  <Bell className="h-4 w-4" />
                </div>
                <div>
                  <h2 className="text-sm font-bold text-white">ตั้งค่าแจ้งเตือนหลังทำนายเสร็จ</h2>
                  <p className="text-[11px] text-slate-400">
                    ยิงข้อความอัตโนมัติทันทีหลังวิเคราะห์คลิปเสียงเสร็จ
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setShowNotifyModal(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
                aria-label="ปิด"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form onSubmit={handleSaveNotify} className="space-y-4">
              <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                <label className="flex cursor-pointer items-center gap-2.5 text-xs font-semibold text-white select-none">
                  <input
                    type="checkbox"
                    checked={notifyEnabled}
                    onChange={(e) => setNotifyEnabled(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-emerald-500"
                  />
                  เปิดแจ้งเตือนอัตโนมัติหลังทำนายเสร็จ
                </label>
                <label className="flex cursor-pointer items-center gap-2.5 text-xs text-slate-300 select-none">
                  <input
                    type="checkbox"
                    checked={notifyOnlyActionable}
                    onChange={(e) => setNotifyOnlyActionable(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-indigo-500"
                  />
                  ส่งเฉพาะรอบที่แนะนำแทง (ไม่ส่งรอบข้าม — ประหยัดโควต้า LINE)
                </label>
              </div>

              {/* LINE Messaging API */}
              <div className="space-y-2.5 rounded-xl border border-emerald-800/50 bg-emerald-950/20 p-3.5">
                <label className="flex cursor-pointer items-center justify-between gap-2 text-xs font-bold text-emerald-300 select-none">
                  <span className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={lineEnabled}
                      onChange={(e) => setLineEnabled(e.target.checked)}
                      className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-emerald-500"
                    />
                    LINE Messaging API
                  </span>
                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-200">
                    ฟรี 300 ข้อความ/เดือน
                  </span>
                </label>
                <div className="space-y-2">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] text-slate-300">
                      <span>Channel Access Token</span>
                      {notifySettings?.has_line_token && (
                        <span className="text-emerald-400">
                          บันทึกแล้ว ({notifySettings.line_token_preview})
                        </span>
                      )}
                    </div>
                    <input
                      type="password"
                      value={lineTokenInput}
                      onChange={(e) => setLineTokenInput(e.target.value)}
                      placeholder={
                        notifySettings?.has_line_token
                          ? 'เว้นว่างไว้ถ้าไม่ต้องการเปลี่ยน Token'
                          : 'วาง Long-lived Channel Access Token'
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[11px] text-slate-300">User ID หรือ Group ID</label>
                    <input
                      type="text"
                      value={lineToIdInput}
                      onChange={(e) => setLineToIdInput(e.target.value)}
                      placeholder="เช่น Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                    />
                  </div>
                  <p className="text-[10px] leading-relaxed text-slate-400">
                    วิธีหาค่า: (1) สร้าง LINE OA + เปิด Messaging API บน LINE Developers (2) คัดลอก
                    Channel Access Token (3) คัดลอก Your user ID จากแท็บ Basic settings
                  </p>
                </div>
              </div>

              {/* Telegram Bot */}
              <div className="space-y-2.5 rounded-xl border border-sky-800/50 bg-sky-950/20 p-3.5">
                <label className="flex cursor-pointer items-center justify-between gap-2 text-xs font-bold text-sky-300 select-none">
                  <span className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={tgEnabled}
                      onChange={(e) => setTgEnabled(e.target.checked)}
                      className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-sky-500"
                    />
                    Telegram Bot (แนะนำ)
                  </span>
                  <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-sky-200">
                    ฟรีไม่จำกัดข้อความ
                  </span>
                </label>
                <div className="space-y-2">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] text-slate-300">
                      <span>Bot Token</span>
                      {notifySettings?.has_telegram_token && (
                        <span className="text-sky-400">
                          บันทึกแล้ว ({notifySettings.telegram_token_preview})
                        </span>
                      )}
                    </div>
                    <input
                      type="password"
                      value={tgTokenInput}
                      onChange={(e) => setTgTokenInput(e.target.value)}
                      placeholder={
                        notifySettings?.has_telegram_token
                          ? 'เว้นว่างไว้ถ้าไม่ต้องการเปลี่ยน Token'
                          : 'เช่น 123456789:ABCdef...'
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[11px] text-slate-300">Chat ID</label>
                    <input
                      type="text"
                      value={tgChatIdInput}
                      onChange={(e) => setTgChatIdInput(e.target.value)}
                      placeholder="เช่น 123456789 หรือ -100..."
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                    />
                  </div>
                  <p className="text-[10px] leading-relaxed text-slate-400">
                    วิธีหาค่า: (1) ทัก @BotFather พิมพ์ /newbot เพื่อรับ Bot Token แล้วกด Start แชทบอท
                    (2) ทัก @userinfobot เพื่อดู Chat ID ของตัวเอง
                  </p>
                </div>
              </div>

              {notifyMsg && (
                <div
                  className={`rounded-xl border px-3 py-2 text-xs ${
                    notifyMsg.ok
                      ? 'border-emerald-700/70 bg-emerald-950/60 text-emerald-300'
                      : 'border-rose-800 bg-rose-950/60 text-rose-300'
                  }`}
                >
                  {notifyMsg.text}
                </div>
              )}

              <div className="grid grid-cols-2 gap-2.5">
                <button
                  type="submit"
                  disabled={savingNotify || testingNotify}
                  className="rounded-xl bg-emerald-600 py-2.5 text-xs font-bold text-white transition hover:bg-emerald-500 disabled:opacity-50"
                >
                  {savingNotify ? 'กำลังบันทึก...' : 'บันทึกการตั้งค่า'}
                </button>
                <button
                  type="button"
                  onClick={handleTestNotify}
                  disabled={savingNotify || testingNotify}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-indigo-500/60 bg-indigo-950/50 py-2.5 text-xs font-bold text-indigo-200 transition hover:bg-indigo-900/60 disabled:opacity-50"
                >
                  <Send className="h-3.5 w-3.5" />
                  {testingNotify ? 'กำลังส่ง...' : 'ทดสอบส่งข้อความ'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Admin Add-User Modal */}
      {showAddUser && isAdmin && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 px-4 backdrop-blur-sm"
          onClick={() => setShowAddUser(false)}
        >
          <div
            className="w-full max-w-sm space-y-4 rounded-2xl border border-cyan-700/60 bg-slate-900 p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/20 text-cyan-300">
                  <UserPlus className="h-4 w-4" />
                </div>
                <div>
                  <h2 className="text-sm font-bold text-white">เพิ่มบัญชีผู้ใช้ใหม่</h2>
                  <p className="text-[11px] text-slate-400">เฉพาะ Admin เท่านั้น</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setShowAddUser(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
                aria-label="ปิด"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form onSubmit={handleAdminCreateUser} className="space-y-3">
              <div className="space-y-1">
                <label className="text-xs font-medium text-slate-300">ชื่อผู้ใช้</label>
                <input
                  type="text"
                  value={newUsername}
                  onChange={(e) => setNewUsername(e.target.value)}
                  autoCapitalize="none"
                  autoCorrect="off"
                  required
                  placeholder="เช่น team123 (อังกฤษ/ตัวเลข 3-24 ตัว)"
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label className="text-xs font-medium text-slate-300">รหัสผ่าน / PIN</label>
                <input
                  type="password"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  required
                  placeholder="อย่างน้อย 4 ตัวอักษร"
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>

              {addUserError && (
                <div className="rounded-xl border border-rose-800 bg-rose-950/60 px-3 py-2 text-xs text-rose-300">
                  {addUserError}
                </div>
              )}
              {addUserSuccess && (
                <div className="rounded-xl border border-emerald-700/70 bg-emerald-950/60 px-3 py-2 text-xs text-emerald-300">
                  {addUserSuccess}
                </div>
              )}

              <button
                type="submit"
                disabled={creatingUser}
                className="w-full rounded-xl bg-cyan-600 py-2.5 text-sm font-bold text-white transition hover:bg-cyan-500 disabled:opacity-50"
              >
                {creatingUser ? 'กำลังสร้างบัญชี...' : 'สร้างบัญชีผู้ใช้'}
              </button>
            </form>

            {existingUsers.length > 0 && (
              <div className="space-y-1.5 border-t border-slate-800 pt-3">
                <div className="text-[11px] font-semibold text-slate-400">
                  บัญชีทั้งหมดในระบบ ({existingUsers.length})
                </div>
                <div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
                  {existingUsers.map((u) => (
                    <span
                      key={u}
                      className={`rounded-md px-2 py-0.5 text-[11px] font-medium border ${
                        u === 'admin'
                          ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
                          : 'border-slate-700 bg-slate-950 text-slate-300'
                      }`}
                    >
                      @{u}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
