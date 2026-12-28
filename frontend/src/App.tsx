import { useEffect, useState } from 'react'
import { Brain, Database, Sparkles, Trash2, Dices } from 'lucide-react'
import {
  deleteSample,
  fetchSamples,
  predictAudio,
  PredictResponse,
  SamplesResponse,
  trainModel,
  uploadSample,
} from './api/client'
import { AudioRecorder } from './components/AudioRecorder'

type Tab = 'collect' | 'train' | 'predict'

const OUTCOME_LABEL: Record<string, string> = {
  low: 'ต่ำ (4-10)',
  high: 'สูง (12-17)',
  eleven: '11 ไฮโล',
  triple: 'ตอง',
}

export default function App() {
  const [tab, setTab] = useState<Tab>('collect')
  const [data, setData] = useState<SamplesResponse | null>(null)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Collect state
  const [collectBlob, setCollectBlob] = useState<Blob | null>(null)
  const [dice, setDice] = useState<[number, number, number]>([1, 2, 3])
  const [note, setNote] = useState('ถ้วยอัดดินน้ำมัน')
  const [saving, setSaving] = useState(false)

  // Train state
  const [training, setTraining] = useState(false)

  // Predict state
  const [predictBlob, setPredictBlob] = useState<Blob | null>(null)
  const [predicting, setPredicting] = useState(false)
  const [result, setResult] = useState<PredictResponse | null>(null)

  const refresh = async () => {
    try {
      const res = await fetchSamples()
      setData(res)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'เชื่อมต่อ Backend ไม่ได้')
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  const handleSaveSample = async () => {
    if (!collectBlob) return
    setSaving(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const rec = await uploadSample(collectBlob, dice, note)
      setStatusMsg(`บันทึกสำเร็จ: [${rec.dice.join(', ')}] รวม ${rec.sum} (${OUTCOME_LABEL[rec.outcome]})`)
      setCollectBlob(null)
      await refresh()
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'บันทึกไม่สำเร็จ')
    } finally {
      setSaving(false)
    }
  }

  const handleTrain = async () => {
    setTraining(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const res = await trainModel()
      setStatusMsg(
        `เทรนโมเดลสำเร็จ! ใช้ข้อมูล ${res.num_samples} ตัวอย่าง | ความแม่นยำ (CV): ${(res.hilo_cv_accuracy * 100).toFixed(1)}%`,
      )
      await refresh()
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'เทรนโมเดลไม่สำเร็จ')
    } finally {
      setTraining(false)
    }
  }

  const handlePredict = async () => {
    if (!predictBlob) return
    setPredicting(true)
    setErrorMsg(null)
    try {
      const res = await predictAudio(predictBlob)
      setResult(res)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'ทำนายผลไม่สำเร็จ')
    } finally {
      setPredicting(false)
    }
  }

  const handleDelete = async (id: string) => {
    await deleteSample(id)
    await refresh()
  }

  const diceSum = dice[0] + dice[1] + dice[2]

  return (
    <div className="mx-auto max-w-3xl px-4 py-8">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/20 text-emerald-400">
            <Dices className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-white">Hi-Lo Audio ML</h1>
            <p className="text-xs text-slate-400">วิเคราะห์เสียงเขย่าไฮโล (รองรับถ้วยอัดดินน้ำมัน)</p>
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs">
          สถานะโมเดล:{' '}
          {data?.model.ready ? (
            <span className="font-semibold text-emerald-400">
              พร้อมใช้งาน ({data.model.num_samples} ตัวอย่าง)
            </span>
          ) : (
            <span className="text-amber-400">ยังไม่เทรน</span>
          )}
        </div>
      </header>

      {/* Tabs */}
      <div className="mb-6 grid grid-cols-3 gap-2 rounded-xl bg-slate-900 p-1">
        {[
          { id: 'collect' as Tab, label: '1. เก็บเสียง', icon: Database },
          { id: 'train' as Tab, label: '2. เทรนโมเดล', icon: Brain },
          { id: 'predict' as Tab, label: '3. ทำนายผล', icon: Sparkles },
        ].map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setTab(id)}
            className={`flex items-center justify-center gap-2 rounded-lg py-2.5 text-sm font-medium transition ${
              tab === id ? 'bg-slate-800 text-white shadow' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Icon className="h-4 w-4" />
            {label}
          </button>
        ))}
      </div>

      {statusMsg && (
        <div className="mb-4 rounded-lg border border-emerald-800 bg-emerald-950/60 px-4 py-2.5 text-sm text-emerald-300">
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="mb-4 rounded-lg border border-rose-800 bg-rose-950/60 px-4 py-2.5 text-sm text-rose-300">
          {errorMsg}
        </div>
      )}

      {/* TAB 1: COLLECT */}
      {tab === 'collect' && (
        <div className="space-y-5">
          <AudioRecorder onRecorded={setCollectBlob} label="อัดเสียงเขย่าเพื่อเก็บข้อมูล" />

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-200">ระบุผลลูกเต๋า 3 ลูกที่ออกจริง</h2>
              <span className="rounded-md bg-slate-800 px-2.5 py-1 text-xs font-semibold text-emerald-400">
                รวม {diceSum} ({diceSum <= 10 ? 'ต่ำ' : 'สูง'})
              </span>
            </div>

            <div className="grid grid-cols-3 gap-3">
              {[0, 1, 2].map((idx) => (
                <div key={idx} className="space-y-1">
                  <label className="text-xs text-slate-400">ลูกที่ {idx + 1}</label>
                  <select
                    value={dice[idx]}
                    onChange={(e) => {
                      const next = [...dice] as [number, number, number]
                      next[idx] = Number(e.target.value)
                      setDice(next)
                    }}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-center text-lg font-bold text-white"
                  >
                    {[1, 2, 3, 4, 5, 6].map((n) => (
                      <option key={n} value={n}>
                        {n}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>

            <div>
              <label className="text-xs text-slate-400">หมายเหตุ (เช่น ชนิดถ้วย / โต๊ะ)</label>
              <input
                type="text"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>

            <button
              disabled={!collectBlob || saving}
              onClick={handleSaveSample}
              className="w-full rounded-lg bg-emerald-600 py-2.5 text-sm font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-40"
            >
              {saving ? 'กำลังบันทึก...' : 'บันทึกไฟล์เสียงลง Dataset'}
            </button>
          </div>
        </div>
      )}

      {/* TAB 2: TRAIN */}
      {tab === 'train' && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: 'ทั้งหมด', val: data?.summary.total ?? 0 },
              { label: 'ต่ำ (≤10)', val: data?.summary.low ?? 0 },
              { label: 'สูง (≥11)', val: data?.summary.high ?? 0 },
              {
                label: 'ความแม่นยำ (CV)',
                val:
                  data?.model.hilo_cv_accuracy != null
                    ? `${(data.model.hilo_cv_accuracy * 100).toFixed(1)}%`
                    : '-',
              },
            ].map((c) => (
              <div key={c.label} className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-center">
                <div className="text-xs text-slate-400">{c.label}</div>
                <div className="mt-1 text-xl font-bold text-white">{c.val}</div>
              </div>
            ))}
          </div>

          <button
            disabled={training}
            onClick={handleTrain}
            className="w-full rounded-xl bg-indigo-600 py-3 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
          >
            {training ? 'กำลังเทรนโมเดล...' : 'เทรนโมเดลใหม่จากข้อมูลทั้งหมด (Train Model)'}
          </button>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h3 className="mb-3 text-sm font-semibold text-slate-300">รายการไฟล์เสียงล่าสุด</h3>
            <div className="max-h-72 space-y-2 overflow-y-auto">
              {data?.samples.length === 0 && (
                <p className="text-center text-xs text-slate-500 py-4">ยังไม่มีข้อมูลเสียง</p>
              )}
              {data?.samples.map((s) => (
                <div
                  key={s.id}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs"
                >
                  <div>
                    <span className="font-bold text-white">[{s.dice.join(' - ')}]</span>{' '}
                    <span className="text-slate-400">รวม {s.sum}</span>{' '}
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-400">
                      {OUTCOME_LABEL[s.outcome]}
                    </span>
                    {s.note && <span className="ml-2 text-slate-500">({s.note})</span>}
                  </div>
                  <button
                    onClick={() => handleDelete(s.id)}
                    className="text-slate-500 hover:text-rose-400"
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
        <div className="space-y-5">
          <AudioRecorder onRecorded={setPredictBlob} label="อัดเสียงเขย่าเพื่อทำนายผล" />

          <button
            disabled={!predictBlob || predicting}
            onClick={handlePredict}
            className="w-full rounded-xl bg-emerald-600 py-3 text-sm font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-40"
          >
            {predicting ? 'กำลังวิเคราะห์เสียง...' : 'วิเคราะห์ความน่าจะเป็น'}
          </button>

          {result && (
            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/80 p-5">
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
                      <div key={k} className="rounded-lg border border-slate-800 bg-slate-950 p-3">
                        <div className="flex justify-between text-sm font-semibold">
                          <span>{k === 'low' ? 'ต่ำ (≤10)' : 'สูง (≥11)'}</span>
                          <span className="text-emerald-400">{pct}%</span>
                        </div>
                        <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-800">
                          <div className="h-full bg-emerald-500" style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* Top-1 & Top-3 Dice */}
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-3">
                  <div className="text-xs text-amber-300">เต็ง 1 ลูกที่มั่นใจที่สุด</div>
                  <div className="mt-1 flex items-baseline gap-2">
                    <span className="text-3xl font-black text-amber-400">หน้า {result.top_1_die.face}</span>
                    <span className="text-sm text-amber-200">
                      ({Math.round(result.top_1_die.probability * 100)}%)
                    </span>
                  </div>
                </div>

                <div className="rounded-lg border border-indigo-500/30 bg-indigo-950/20 p-3">
                  <div className="text-xs text-indigo-300">3 ลูกที่มีโอกาสออกสูงสุด</div>
                  <div className="mt-2 flex gap-2">
                    {result.top_3_dice.map((d) => (
                      <div
                        key={d.face}
                        className="flex-1 rounded-md bg-slate-900 py-1.5 text-center border border-slate-700"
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
                <div className="grid grid-cols-6 gap-2">
                  {[1, 2, 3, 4, 5, 6].map((face) => {
                    const pct = Math.round((result.face_probabilities[String(face)] ?? 0) * 100)
                    return (
                      <div key={face} className="rounded-lg border border-slate-800 bg-slate-950 p-2 text-center">
                        <div className="text-xs text-slate-400">หน้า {face}</div>
                        <div className="mt-1 text-base font-bold text-white">{pct}%</div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
