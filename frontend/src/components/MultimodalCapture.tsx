import { useEffect, useRef, useState } from 'react'
import { Camera, Mic, RotateCcw, Square, VideoOff } from 'lucide-react'
import type { MotionTelemetry } from '../api/client'

export interface CapturedPayload {
  audioBlob: Blob
  motion: MotionTelemetry
  snapshotDataUrl?: string | null
}

interface MultimodalCaptureProps {
  onCaptured: (payload: CapturedPayload | null) => void
  label?: string
  autoStopDefault?: boolean
}

const PROC_W = 64
const PROC_H = 48
const HUD_W = 320
const HUD_H = 240
const SAMPLE_INTERVAL_MS = 50 // 20 FPS

// Center cup-targeting ROI bounds on the 64x48 processing grid (~60% x 63%)
const ROI_X0 = 13
const ROI_X1 = 51
const ROI_Y0 = 9
const ROI_Y1 = 39

const EMPTY_MOTION: MotionTelemetry = {
  has_video: 0,
  shake_count: 0,
  shake_duration_ms: 0,
  peak_velocity: 0,
  mean_velocity: 0,
  std_velocity: 0,
  vertical_ratio: 0.5,
  horizontal_energy: 0,
  settle_deceleration: 0,
  final_impact_energy: 0,
  active_start_ms: 0,
  active_end_ms: 0,
}

interface MotionSample {
  t: number
  energy: number
  dx: number
  dy: number
}

const TARGET_WAV_SR = 16000

/** Encode an AudioBuffer to 16kHz 16-bit PCM mono WAV Blob so uploads are ~3x smaller and require no server resampling. */
function audioBufferToWav(buffer: AudioBuffer): Blob {
  const numChannels = 1
  const srcRate = buffer.sampleRate
  const srcLen = buffer.length
  const mono = new Float32Array(srcLen)

  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const channelData = buffer.getChannelData(ch)
    for (let i = 0; i < srcLen; i++) {
      mono[i] += channelData[i] / buffer.numberOfChannels
    }
  }

  let output: Float32Array
  let sampleRate: number
  if (srcRate > TARGET_WAV_SR) {
    sampleRate = TARGET_WAV_SR
    const ratio = srcRate / TARGET_WAV_SR
    const outLen = Math.max(1, Math.floor(srcLen / ratio))
    output = new Float32Array(outLen)
    for (let i = 0; i < outLen; i++) {
      const srcPos = i * ratio
      const idx = Math.floor(srcPos)
      const frac = srcPos - idx
      const a = mono[idx]
      const b = idx + 1 < srcLen ? mono[idx + 1] : a
      output[i] = a + (b - a) * frac
    }
  } else {
    sampleRate = srcRate
    output = mono
  }

  const length = output.length
  const bytesPerSample = 2
  const dataSize = length * numChannels * bytesPerSample
  const arrayBuffer = new ArrayBuffer(44 + dataSize)
  const view = new DataView(arrayBuffer)

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i))
  }

  writeString(0, 'RIFF')
  view.setUint32(4, 36 + dataSize, true)
  writeString(8, 'WAVE')
  writeString(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, numChannels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true)
  view.setUint16(32, numChannels * bytesPerSample, true)
  view.setUint16(34, 16, true)
  writeString(36, 'data')
  view.setUint32(40, dataSize, true)

  let offset = 44
  for (let i = 0; i < length; i++) {
    const s = Math.max(-1, Math.min(1, output[i]))
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true)
    offset += 2
  }

  return new Blob([arrayBuffer], { type: 'audio/wav' })
}

function computeMotionTelemetry(
  samples: MotionSample[],
  shakeCount: number,
  hasVideo: boolean,
  totalDurationMs: number,
): MotionTelemetry {
  if (!hasVideo || samples.length === 0) {
    return { ...EMPTY_MOTION, shake_duration_ms: Math.round(totalDurationMs) }
  }

  const active = samples.filter((s) => s.energy >= 8)
  const firstActive = active.length > 0 ? active[0].t : samples[0].t
  const lastActive = active.length > 0 ? active[active.length - 1].t : samples[samples.length - 1].t
  const shakeDurationMs = Math.max(0, Math.round(lastActive - firstActive))

  const energies = samples.map((s) => s.energy)
  const peakVel = Math.max(...energies)
  const meanVel = energies.reduce((a, b) => a + b, 0) / energies.length
  const variance = energies.reduce((acc, v) => acc + (v - meanVel) ** 2, 0) / energies.length
  const stdVel = Math.sqrt(variance)

  const sumDx = samples.reduce((acc, s) => acc + Math.abs(s.dx), 0)
  const sumDy = samples.reduce((acc, s) => acc + Math.abs(s.dy), 0)
  const verticalRatio = sumDy / (sumDx + sumDy + 1e-5)
  const horizontalEnergy = (sumDx / samples.length) * 10

  // Last 30% of active window (or whole clip if few active frames)
  const tailSource = active.length >= 4 ? active : samples
  const tailStart = Math.floor(tailSource.length * 0.7)
  const tail = tailSource.slice(tailStart)
  const tailEnergies = tail.map((s) => s.energy)
  const meanLast30 = tailEnergies.reduce((a, b) => a + b, 0) / Math.max(tailEnergies.length, 1)
  const finalImpact = Math.max(...tailEnergies, 0)
  const settleDecel = Math.max(0, peakVel - meanLast30)

  const round2 = (v: number) => Math.round(v * 100) / 100
  return {
    has_video: 1,
    shake_count: shakeCount,
    shake_duration_ms: shakeDurationMs,
    peak_velocity: round2(peakVel),
    mean_velocity: round2(meanVel),
    std_velocity: round2(stdVel),
    vertical_ratio: Math.round(verticalRatio * 1000) / 1000,
    horizontal_energy: round2(horizontalEnergy),
    settle_deceleration: round2(settleDecel),
    final_impact_energy: round2(finalImpact),
    active_start_ms: Math.max(0, Math.round(firstActive)),
    active_end_ms: Math.max(0, Math.round(lastActive)),
  }
}

export function MultimodalCapture({
  onCaptured,
  label = 'เริ่มจับการเขย่า + เสียง',
  autoStopDefault = false,
}: MultimodalCaptureProps) {
  const [useCamera, setUseCamera] = useState(true)
  const [useRoi, setUseRoi] = useState(true)
  const [autoStop, setAutoStop] = useState(autoStopDefault)
  const [recording, setRecording] = useState(false)
  const [cameraActive, setCameraActive] = useState(false)
  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const [summaryMotion, setSummaryMotion] = useState<MotionTelemetry | null>(null)

  const [audioLevel, setAudioLevel] = useState(0)
  const [motionLevel, setMotionLevel] = useState(0)
  const [liveShakes, setLiveShakes] = useState(0)
  const [liveDirection, setLiveDirection] = useState<string>('-')
  const [freqBars, setFreqBars] = useState<number[]>(new Array(16).fill(0))
  const [notice, setNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const procCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const combinedStreamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const rafRef = useRef<number | null>(null)
  const intervalRef = useRef<number | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const stoppingRef = useRef(false)

  // Live vision tracking refs
  const prevGrayRef = useRef<Uint8ClampedArray | null>(null)
  const prevCentroidRef = useRef<{ x: number; y: number } | null>(null)
  const motionSamplesRef = useRef<MotionSample[]>([])
  const shakeCountRef = useRef(0)
  const inPeakRef = useRef(false)
  const lastPeakTimeRef = useRef(0)
  const lastDySignRef = useRef(0)
  const hasVideoFrameRef = useRef(false)
  const recStartTimeRef = useRef(0)
  const latestMotionEnergyRef = useRef(0)
  const latestAudioLevelRef = useRef(0)
  const hadActivityRef = useRef(false)
  const quietSinceRef = useRef<number | null>(null)
  const autoStopRef = useRef(autoStop)
  autoStopRef.current = autoStop
  const useRoiRef = useRef(useRoi)
  useRoiRef.current = useRoi
  const lastSnapshotRef = useRef<string | null>(null)

  useEffect(() => {
    if (!procCanvasRef.current) {
      const c = document.createElement('canvas')
      c.width = PROC_W
      c.height = PROC_H
      procCanvasRef.current = c
    }
    return () => {
      cleanupMedia()
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const cleanupMedia = () => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    if (intervalRef.current) {
      window.clearInterval(intervalRef.current)
      intervalRef.current = null
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {})
      audioCtxRef.current = null
    }
    if (combinedStreamRef.current) {
      combinedStreamRef.current.getTracks().forEach((t) => t.stop())
      combinedStreamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setCameraActive(false)
  }

  const stopRecording = () => {
    if (stoppingRef.current) return
    stoppingRef.current = true
    // Capture local closed-lid snapshot BEFORE stopping camera stream (never uploaded to server)
    try {
      const video = videoRef.current
      if (video && video.readyState >= 2 && hasVideoFrameRef.current) {
        const snap = document.createElement('canvas')
        snap.width = HUD_W
        snap.height = HUD_H
        const sCtx = snap.getContext('2d')
        if (sCtx) {
          sCtx.drawImage(video, 0, 0, HUD_W, HUD_H)
          lastSnapshotRef.current = snap.toDataURL('image/jpeg', 0.8)
        }
      }
    } catch {
      lastSnapshotRef.current = null
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop()
    } else {
      cleanupMedia()
      stoppingRef.current = false
    }
    setRecording(false)
  }

  const startRecording = async () => {
    setError(null)
    setNotice(null)
    stoppingRef.current = false
    lastSnapshotRef.current = null
    prevGrayRef.current = null
    prevCentroidRef.current = null
    motionSamplesRef.current = []
    shakeCountRef.current = 0
    inPeakRef.current = false
    lastPeakTimeRef.current = 0
    lastDySignRef.current = 0
    hasVideoFrameRef.current = false
    hadActivityRef.current = false
    quietSinceRef.current = null
    latestMotionEnergyRef.current = 0
    latestAudioLevelRef.current = 0
    setLiveShakes(0)
    setMotionLevel(0)
    setAudioLevel(0)
    setLiveDirection('-')
    setSummaryMotion(null)

    try {
      const audioConstraints: MediaTrackConstraints = {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      }

      let stream: MediaStream
      let gotVideo = false

      if (useCamera && navigator.mediaDevices?.getUserMedia) {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            audio: audioConstraints,
            video: {
              facingMode: { ideal: 'environment' },
              width: { ideal: HUD_W },
              height: { ideal: HUD_H },
              frameRate: { ideal: 20 },
            },
          })
          gotVideo = stream.getVideoTracks().length > 0
        } catch {
          // Graceful fallback to audio-only when camera is unavailable or denied
          setNotice('เปิดกล้องไม่สำเร็จ — สลับเป็นโหมดเสียงอย่างเดียวอัตโนมัติ')
          stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints })
          gotVideo = false
        }
      } else {
        stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints })
        gotVideo = false
      }

      combinedStreamRef.current = stream
      setCameraActive(gotVideo)
      recStartTimeRef.current = performance.now()

      // Attach video stream inline (playsInline + muted required for iOS Safari)
      if (gotVideo && videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play().catch(() => {})
      }

      // Audio-only stream for MediaRecorder (avoids video track mux overhead)
      const audioOnlyStream = new MediaStream(stream.getAudioTracks())
      const recorder = new MediaRecorder(audioOnlyStream)
      chunksRef.current = []
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data)
      }
      recorder.onstop = async () => {
        const totalDurationMs = performance.now() - recStartTimeRef.current
        const motion = computeMotionTelemetry(
          motionSamplesRef.current,
          shakeCountRef.current,
          hasVideoFrameRef.current,
          totalDurationMs,
        )
        cleanupMedia()
        setAudioLevel(0)
        setMotionLevel(0)
        setFreqBars(new Array(16).fill(0))

        try {
          const rawBlob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' })
          const decodeCtx = new AudioContext()
          const arrayBuf = await rawBlob.arrayBuffer()
          const audioBuf = await decodeCtx.decodeAudioData(arrayBuf)
          await decodeCtx.close()

          const wavBlob = audioBufferToWav(audioBuf)
          if (audioUrl) URL.revokeObjectURL(audioUrl)
          setAudioUrl(URL.createObjectURL(wavBlob))
          setSummaryMotion(motion)
          onCaptured({
            audioBlob: wavBlob,
            motion,
            snapshotDataUrl: lastSnapshotRef.current,
          })
        } catch (err) {
          setError(err instanceof Error ? err.message : 'แปลงไฟล์เสียงเป็น WAV ไม่สำเร็จ')
        } finally {
          stoppingRef.current = false
        }
      }

      // Audio AnalyserNode for RMS + spectrum bars
      const ctx = new AudioContext()
      audioCtxRef.current = ctx
      const source = ctx.createMediaStreamSource(audioOnlyStream)
      const analyser = ctx.createAnalyser()
      analyser.fftSize = 256
      source.connect(analyser)
      const timeData = new Uint8Array(analyser.frequencyBinCount)
      const freqData = new Uint8Array(analyser.frequencyBinCount)

      const audioTick = () => {
        analyser.getByteTimeDomainData(timeData)
        let sum = 0
        for (let i = 0; i < timeData.length; i++) {
          const v = (timeData[i] - 128) / 128
          sum += v * v
        }
        const rms = Math.sqrt(sum / timeData.length)
        const lvl = Math.min(100, Math.round(rms * 420))
        latestAudioLevelRef.current = lvl
        setAudioLevel(lvl)

        analyser.getByteFrequencyData(freqData)
        const bars: number[] = []
        const binsPerBar = 3
        for (let b = 0; b < 16; b++) {
          let acc = 0
          for (let j = 0; j < binsPerBar; j++) {
            acc += freqData[b * binsPerBar + j] || 0
          }
          bars.push(Math.round((acc / binsPerBar / 255) * 100))
        }
        setFreqBars(bars)

        // Check auto-stop even in audio-only mode
        if (!gotVideo && autoStopRef.current && !stoppingRef.current) {
          checkAutoStop(performance.now())
        }

        rafRef.current = requestAnimationFrame(audioTick)
      }

      const checkAutoStop = (now: number) => {
        const elapsed = now - recStartTimeRef.current
        const m = latestMotionEnergyRef.current
        const a = latestAudioLevelRef.current
        if (m > 10 || a > 12) {
          hadActivityRef.current = true
          quietSinceRef.current = null
        } else if (elapsed > 450 && hadActivityRef.current && m < 6 && a < 8) {
          if (quietSinceRef.current === null) {
            quietSinceRef.current = now
          } else if (now - quietSinceRef.current >= 800) {
            stopRecording()
          }
        } else {
          quietSinceRef.current = null
        }
      }

      // 20 FPS Canvas 2D frame-differencing loop for camera shake physics
      if (gotVideo) {
        intervalRef.current = window.setInterval(() => {
          const video = videoRef.current
          const procCanvas = procCanvasRef.current
          const hudCanvas = hudCanvasRef.current
          if (!video || !procCanvas || video.readyState < 2) return

          const pCtx = procCanvas.getContext('2d', { willReadFrequently: true })
          if (!pCtx) return

          pCtx.drawImage(video, 0, 0, PROC_W, PROC_H)
          const frame = pCtx.getImageData(0, 0, PROC_W, PROC_H)
          const data = frame.data
          const gray = new Uint8ClampedArray(PROC_W * PROC_H)

          for (let i = 0; i < gray.length; i++) {
            const idx = i * 4
            gray[i] = Math.round(data[idx] * 0.299 + data[idx + 1] * 0.587 + data[idx + 2] * 0.114)
          }

          hasVideoFrameRef.current = true
          const prev = prevGrayRef.current
          let energy = 0
          let cx = PROC_W / 2
          let cy = PROC_H / 2
          let dx = 0
          let dy = 0
          const activePixels: number[] = []

          if (prev) {
            const x0 = useRoiRef.current ? ROI_X0 : 0
            const x1 = useRoiRef.current ? ROI_X1 : PROC_W
            const y0 = useRoiRef.current ? ROI_Y0 : 0
            const y1 = useRoiRef.current ? ROI_Y1 : PROC_H
            const area = Math.max(1, (x1 - x0) * (y1 - y0))

            let sumW = 0
            let sumX = 0
            let sumY = 0
            let diffTotal = 0
            for (let y = y0; y < y1; y++) {
              for (let x = x0; x < x1; x++) {
                const i = y * PROC_W + x
                const d = Math.abs(gray[i] - prev[i])
                if (d > 18) {
                  diffTotal += d
                  sumW += d
                  sumX += x * d
                  sumY += y * d
                  activePixels.push(i)
                }
              }
            }

            // Normalize energy to roughly 0..100 inside active region (ROI or full frame)
            energy = Math.min(100, (diffTotal / (area * 45)) * 100)
            if (sumW > 0) {
              cx = sumX / sumW
              cy = sumY / sumW
              if (prevCentroidRef.current) {
                dx = cx - prevCentroidRef.current.x
                dy = cy - prevCentroidRef.current.y
              }
              prevCentroidRef.current = { x: cx, y: cy }
            } else {
              prevCentroidRef.current = null
            }

            const now = performance.now()
            motionSamplesRef.current.push({
              t: now - recStartTimeRef.current,
              energy,
              dx,
              dy,
            })

            // Shake peak detection via hysteresis + direction reversal
            const dySign = Math.abs(dy) > 0.6 ? Math.sign(dy) : 0
            const reversed =
              dySign !== 0 && lastDySignRef.current !== 0 && dySign !== lastDySignRef.current
            if (dySign !== 0) lastDySignRef.current = dySign

            if (energy >= 14 && (!inPeakRef.current || reversed) && now - lastPeakTimeRef.current >= 120) {
              shakeCountRef.current += 1
              inPeakRef.current = true
              lastPeakTimeRef.current = now
              setLiveShakes(shakeCountRef.current)
            } else if (energy < 10) {
              inPeakRef.current = false
            }

            latestMotionEnergyRef.current = energy
            setMotionLevel(Math.round(energy))

            if (Math.abs(dy) + Math.abs(dx) > 0.8) {
              const vRatio = Math.abs(dy) / (Math.abs(dx) + Math.abs(dy) + 1e-5)
              setLiveDirection(vRatio >= 0.6 ? 'ขึ้น-ลง' : vRatio <= 0.4 ? 'ส่ายข้าง' : 'ผสม')
            }

            if (autoStopRef.current && !stoppingRef.current) {
              checkAutoStop(now)
            }
          }

          prevGrayRef.current = gray

          // Render live HUD overlay
          if (hudCanvas) {
            const hCtx = hudCanvas.getContext('2d')
            if (hCtx) {
              hCtx.drawImage(video, 0, 0, HUD_W, HUD_H)
              // Motion pixel glow
              const sx = HUD_W / PROC_W
              const sy = HUD_H / PROC_H
              hCtx.fillStyle = 'rgba(16, 185, 129, 0.42)'
              for (let k = 0; k < activePixels.length; k += 2) {
                const p = activePixels[k]
                const px = (p % PROC_W) * sx
                const py = Math.floor(p / PROC_W) * sy
                hCtx.fillRect(px, py, sx, sy)
              }
              // ROI cup-targeting box overlay
              if (useRoiRef.current) {
                const rx = ROI_X0 * sx
                const ry = ROI_Y0 * sy
                const rw = (ROI_X1 - ROI_X0) * sx
                const rh = (ROI_Y1 - ROI_Y0) * sy
                hCtx.save()
                hCtx.strokeStyle = 'rgba(16, 185, 129, 0.85)'
                hCtx.lineWidth = 2
                hCtx.setLineDash([6, 4])
                hCtx.strokeRect(rx, ry, rw, rh)
                hCtx.setLineDash([])
                hCtx.fillStyle = 'rgba(16, 185, 129, 0.9)'
                hCtx.font = 'bold 11px sans-serif'
                hCtx.fillText('วางถ้วยในกรอบนี้', rx + 6, Math.max(14, ry - 6))
                hCtx.restore()
              }
              // Tracked centroid crosshair
              if (activePixels.length > 6) {
                const hx = cx * sx
                const hy = cy * sy
                hCtx.strokeStyle = '#fbbf24'
                hCtx.lineWidth = 2
                hCtx.beginPath()
                hCtx.arc(hx, hy, 12, 0, Math.PI * 2)
                hCtx.moveTo(hx - 18, hy)
                hCtx.lineTo(hx + 18, hy)
                hCtx.moveTo(hx, hy - 18)
                hCtx.lineTo(hx, hy + 18)
                hCtx.stroke()
              }
            }
          }
        }, SAMPLE_INTERVAL_MS)
      }

      mediaRecorderRef.current = recorder
      recorder.start()
      setRecording(true)
      audioTick()
    } catch (err) {
      cleanupMedia()
      setError(err instanceof Error ? err.message : 'ไม่สามารถเข้าถึงไมโครโฟนได้')
    }
  }

  const reset = () => {
    if (audioUrl) URL.revokeObjectURL(audioUrl)
    setAudioUrl(null)
    setSummaryMotion(null)
    setNotice(null)
    onCaptured(null)
  }

  return (
    <div className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/75 p-4">
      {/* Mode selector + Auto-stop */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-lg bg-slate-950 p-1 border border-slate-800">
          <button
            type="button"
            disabled={recording}
            onClick={() => setUseCamera(true)}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${
              useCamera ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
            } disabled:opacity-60`}
          >
            <Camera className="h-3.5 w-3.5" />
            กล้อง + เสียง
          </button>
          <button
            type="button"
            disabled={recording}
            onClick={() => setUseCamera(false)}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${
              !useCamera ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
            } disabled:opacity-60`}
          >
            <Mic className="h-3.5 w-3.5" />
            เสียงอย่างเดียว
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {useCamera && (
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-slate-300 select-none">
              <input
                type="checkbox"
                checked={useRoi}
                onChange={(e) => setUseRoi(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-emerald-500"
              />
              กรอบเล็งถ้วย (ROI)
            </label>
          )}
          <label className="flex cursor-pointer items-center gap-1.5 text-xs text-slate-300 select-none">
            <input
              type="checkbox"
              checked={autoStop}
              onChange={(e) => setAutoStop(e.target.checked)}
              className="h-4 w-4 rounded border-slate-600 bg-slate-950 accent-emerald-500"
            />
            หยุดอัตโนมัติ
          </label>
        </div>
      </div>

      {/* Hidden source video (inline playback for iOS Safari) */}
      <video ref={videoRef} playsInline muted autoPlay className="hidden" />

      {/* Live Camera HUD */}
      {recording && cameraActive && (
        <div className="relative overflow-hidden rounded-xl border border-emerald-500/40 bg-black">
          <canvas
            ref={hudCanvasRef}
            width={HUD_W}
            height={HUD_H}
            className="h-48 w-full object-cover sm:h-56"
          />
          <div className="absolute top-2 left-2 right-2 flex items-center justify-between gap-2 text-[11px] font-semibold">
            <span className="rounded-full bg-black/70 px-2.5 py-1 text-emerald-300 backdrop-blur">
              เขย่า: {liveShakes} ครั้ง
            </span>
            <span className="rounded-full bg-black/70 px-2.5 py-1 text-amber-300 backdrop-blur">
              แรง: {motionLevel}%
            </span>
            <span className="rounded-full bg-black/70 px-2.5 py-1 text-indigo-300 backdrop-blur">
              {liveDirection}
            </span>
          </div>
        </div>
      )}

      {/* Action button */}
      <div className="flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={recording ? stopRecording : startRecording}
          className={`flex flex-1 items-center justify-center gap-2 rounded-xl px-4 py-3 text-sm font-bold transition ${
            recording
              ? 'bg-rose-600 text-white hover:bg-rose-500 animate-pulse'
              : 'bg-emerald-600 text-white hover:bg-emerald-500'
          }`}
        >
          {recording ? <Square className="h-4 w-4" /> : useCamera ? <Camera className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
          {recording ? 'หยุดจับสัญญาณ' : label}
        </button>

        {audioUrl && !recording && (
          <button
            type="button"
            onClick={reset}
            className="flex items-center gap-1.5 rounded-xl border border-slate-700 px-3 py-3 text-xs font-medium text-slate-300 hover:bg-slate-800"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            อัดใหม่
          </button>
        )}
      </div>

      {/* Live audio bars & motion meter */}
      <div className="space-y-2">
        <div className="flex items-end gap-1 h-8 rounded-lg bg-slate-950/80 px-2 py-1 border border-slate-800/80">
          {freqBars.map((val, idx) => (
            <div
              key={idx}
              className="flex-1 rounded-sm bg-emerald-500/80 transition-all duration-75"
              style={{ height: `${Math.max(8, val)}%` }}
            />
          ))}
        </div>
        <div className="grid grid-cols-2 gap-2 text-[11px] text-slate-400">
          <div>
            <div className="mb-1 flex justify-between">
              <span>ความดังเสียง</span>
              <span className="text-emerald-400">{audioLevel}%</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
              <div className="h-full bg-emerald-400 transition-all duration-75" style={{ width: `${audioLevel}%` }} />
            </div>
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <span>แรงเขย่ากล้อง</span>
              <span className="text-amber-400">{cameraActive ? `${motionLevel}%` : '-'}</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
              <div className="h-full bg-amber-400 transition-all duration-75" style={{ width: `${cameraActive ? motionLevel : 0}%` }} />
            </div>
          </div>
        </div>
      </div>

      {/* Preview after capture */}
      {audioUrl && !recording && (
        <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <audio controls src={audioUrl} className="h-9 w-full" />
          {summaryMotion && (
            <div className="flex flex-wrap gap-1.5 text-[11px]">
              {summaryMotion.has_video ? (
                <>
                  <span className="rounded-md bg-emerald-500/15 px-2 py-1 text-emerald-300 border border-emerald-500/30">
                    เขย่า {summaryMotion.shake_count} ครั้ง
                  </span>
                  <span className="rounded-md bg-amber-500/15 px-2 py-1 text-amber-300 border border-amber-500/30">
                    แรงสูงสุด {Math.round(summaryMotion.peak_velocity)}%
                  </span>
                  <span className="rounded-md bg-indigo-500/15 px-2 py-1 text-indigo-300 border border-indigo-500/30">
                    ขึ้น-ลง {Math.round(summaryMotion.vertical_ratio * 100)}%
                  </span>
                  <span className="rounded-md bg-slate-800 px-2 py-1 text-slate-300">
                    {(summaryMotion.shake_duration_ms / 1000).toFixed(1)}s
                  </span>
                </>
              ) : (
                <span className="flex items-center gap-1 rounded-md bg-slate-800 px-2 py-1 text-slate-300">
                  <VideoOff className="h-3 w-3" />
                  โหมดเสียงอย่างเดียว ({(summaryMotion.shake_duration_ms / 1000).toFixed(1)}s)
                </span>
              )}
            </div>
          )}
        </div>
      )}

      {notice && <p className="text-xs text-amber-300">{notice}</p>}
      {error && <p className="text-xs text-rose-400">{error}</p>}
      <p className="text-[11px] text-slate-400">
        ประมวลผลภาพบนเครื่องมือถือ (64×48 @ 20 FPS) เพื่อไม่กิน RAM เซิร์ฟเวอร์ + ส่งเสียง WAV 16-bit ไม่ตัดเสียงทึบดินน้ำมัน
      </p>
    </div>
  )
}
