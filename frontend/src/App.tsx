import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  Brain,
  Camera,
  CheckCircle2,
  Cloud,
  Database,
  Dices,
  LogOut,
  Sparkles,
  Trash2,
  User,
  XCircle,
} from 'lucide-react'
import {
  type AuthSession,
  clearAuth,
  deleteSample,
  fetchMe,
  fetchSamples,
  getStoredAuth,
  onUnauthorized,
  predictAudio,
  type PredictResponse,
  type SamplesResponse,
  trainModel,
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
  const [tab, setTab] = useState<Tab>('predict')
  const [data, setData] = useState<SamplesResponse | null>(null)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Previous roll context (shared across collect & predict)
  const [usePrevDice, setUsePrevDice] = useState(true)
  const [prevDice, setPrevDice] = useState<[number, number, number]>([3, 3, 4])
  const prevInitRef = useRef(false)

  // Collect state
  const [collectPayload, setCollectPayload] = useState<CapturedPayload | null>(null)
  const [collectDice, setCollectDice] = useState<[number, number, number]>([1, 2, 3])
  const [note, setNote] = useState('ถ้วยอัดดินน้ำมัน')
  const [saving, setSaving] = useState(false)

  // Train state
  const [training, setTraining] = useState(false)

  // Predict state
  const [predictPayload, setPredictPayload] = useState<CapturedPayload | null>(null)
  const [autoAnalyze, setAutoAnalyze] = useState(true)
  const [predicting, setPredicting] = useState(false)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [revealDice, setRevealDice] = useState<[number, number, number]>([2, 4, 5])
  const [savingReveal, setSavingReveal] = useState(false)
  const [lastFeedback, setLastFeedback] = useState<{ correct: boolean; summary: string } | null>(null)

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
    prevInitRef.current = false
  }

  const refresh = async () => {
    if (!getStoredAuth()) return
    try {
      const res = await fetchSamples()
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
    if (auth && !checkingAuth) {
      void refresh()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [auth, checkingAuth])

  const runPredict = async (payload: CapturedPayload) => {
    setPredicting(true)
    setErrorMsg(null)
    setLastFeedback(null)
    try {
      const res = await predictAudio(payload.audioBlob, {
        motion: payload.motion,
        prevDice: usePrevDice ? prevDice : null,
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
      })
      setStatusMsg(
        `บันทึกสำเร็จ: [${rec.dice.join(', ')}] รวม ${rec.sum} (${OUTCOME_LABEL[rec.outcome]})${
          rec.motion?.has_video ? ' • มีข้อมูลกล้อง' : ''
        }`,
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
      })
      const correct = Boolean(rec.prediction_correct)
      setLastFeedback({
        correct,
        summary: `ออกจริง [${rec.dice.join(', ')}] รวม ${rec.sum} (${OUTCOME_LABEL[rec.outcome]}) — ทาย${
          result.hilo_prediction === 'high' ? 'สูง' : 'ต่ำ'
        }`,
      })
      setPrevDice(rec.dice)
      await refresh()
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'บันทึกเฉลยไม่สำเร็จ')
    } finally {
      setSavingReveal(false)
    }
  }

  const handleTrain = async () => {
    setTraining(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const res = await trainModel()
      setStatusMsg(
        `เทรนโมเดล v${res.feature_version} สำเร็จ! (${res.num_samples} ตัวอย่าง, กล้อง+เสียง ${res.multimodal_samples}) | ความแม่นยำ CV: ${(
          res.hilo_cv_accuracy * 100
        ).toFixed(1)}%`,
      )
      await refresh()
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'เทรนโมเดลไม่สำเร็จ')
    } finally {
      setTraining(false)
    }
  }

  const handleDelete = async (id: string) => {
    await deleteSample(id)
    await refresh()
  }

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
            <div className="flex items-center gap-2">
              <h1 className="text-xl font-bold text-white">Hi-Lo Multimodal ML</h1>
              <span className="rounded-md bg-indigo-500/20 px-1.5 py-0.5 text-[10px] font-bold text-indigo-300 border border-indigo-500/30">
                v3
              </span>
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
            onClick={handleLogout}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-slate-800 hover:text-white"
            title="ออกจากระบบ"
          >
            <LogOut className="h-3.5 w-3.5" />
            ออก
          </button>
        </div>
      </header>

      {/* Needs retrain warning */}
      {data?.model.needs_retrain && (
        <div className="mb-4 flex items-start gap-2 rounded-xl border border-amber-700/60 bg-amber-950/50 px-4 py-3 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>
            ระบบอัปเกรดเป็นโมเดล v2 (รองรับกล้อง + เสียงแยกช่วง + บริบทรอบก่อน) แล้ว กรุณาไปที่แท็บ{' '}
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
          {prevRollBar}
          <MultimodalCapture
            onCaptured={setCollectPayload}
            label="เริ่มจับกล้อง + เสียง เพื่อเก็บข้อมูล"
            autoStopDefault={false}
          />
          <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/75 p-4">
            <DicePicker value={collectDice} onChange={setCollectDice} />
            <div>
              <label className="text-xs text-slate-400">หมายเหตุ (เช่น ชนิดถ้วย / ลักษณะการเขย่า)</label>
              <input
                type="text"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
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

          <button
            disabled={training}
            onClick={handleTrain}
            className="w-full rounded-xl bg-indigo-600 py-3.5 text-sm font-bold text-white transition hover:bg-indigo-500 disabled:opacity-50"
          >
            {training
              ? 'กำลังเทรน Ensemble Model v2...'
              : 'เทรนโมเดลใหม่ (RF + ExtraTrees + LogisticRegression)'}
          </button>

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
                    {s.note && <span className="text-slate-500">({s.note})</span>}
                  </div>
                  <button
                    onClick={() => handleDelete(s.id)}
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
          {prevRollBar}

          <div className="flex items-center justify-end">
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
            {predicting ? 'กำลังวิเคราะห์เสียง + การเขย่า...' : 'วิเคราะห์ความน่าจะเป็น'}
          </button>

          {result && (
            <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/85 p-5">
              {/* Confidence & Signal Quality */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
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

              {/* Top-1 & Top-3 Dice */}
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-3.5">
                  <div className="text-xs text-amber-300">เต็ง 1 ลูกที่มั่นใจที่สุด</div>
                  <div className="mt-1 flex items-baseline gap-2">
                    <span className="text-3xl font-black text-amber-400">หน้า {result.top_1_die.face}</span>
                    <span className="text-sm text-amber-200">
                      ({Math.round(result.top_1_die.probability * 100)}%)
                    </span>
                  </div>
                </div>
                <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-3.5">
                  <div className="text-xs text-indigo-300">3 ลูกที่มีโอกาสออกสูงสุด</div>
                  <div className="mt-2 flex gap-2">
                    {result.top_3_dice.map((d) => (
                      <div
                        key={d.face}
                        className="flex-1 rounded-lg border border-slate-700 bg-slate-900 py-1.5 text-center"
                      >
                        <div className="text-lg font-bold text-white">{d.face}</div>
                        <div className="text-[11px] text-indigo-300">
                          {Math.round(d.probability * 100)}%
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* All 6 Faces */}
              <div>
                <div className="mb-2 text-xs font-semibold text-slate-400">
                  ความน่าจะเป็นของหน้าลูกเต๋า 1–6 (โอกาสที่แต่ละหน้าจะปรากฏใน 3 ลูก)
                </div>
                <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
                  {[1, 2, 3, 4, 5, 6].map((face) => {
                    const pct = Math.round((result.face_probabilities[String(face)] ?? 0) * 100)
                    return (
                      <div key={face} className="rounded-lg border border-slate-800 bg-slate-950 p-2 text-center">
                        <div className="text-xs text-slate-400">หน้า {face}</div>
                        <div className="mt-0.5 text-base font-bold text-white">{pct}%</div>
                        <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-800">
                          <div className="h-full bg-indigo-400" style={{ width: `${pct}%` }} />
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
                <button
                  disabled={!predictPayload || savingReveal}
                  onClick={handleRevealAndLearn}
                  className="w-full rounded-xl bg-indigo-600 py-2.5 text-sm font-bold text-white transition hover:bg-indigo-500 disabled:opacity-40"
                >
                  {savingReveal ? 'กำลังบันทึกเฉลย...' : 'บันทึกเฉลย + เก็บเข้า Dataset'}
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
    </div>
  )
}
