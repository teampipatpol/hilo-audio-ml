import { ScanEye } from 'lucide-react'
import type { PredictResponse } from '../api/client'

interface XRayOverlayProps {
  snapshotDataUrl: string | null
  result: PredictResponse
  isGlobalModel?: boolean
}

const PIP_LAYOUTS: Record<number, Array<[number, number]>> = {
  1: [[50, 50]],
  2: [
    [28, 28],
    [72, 72],
  ],
  3: [
    [26, 26],
    [50, 50],
    [74, 74],
  ],
  4: [
    [28, 28],
    [72, 28],
    [28, 72],
    [72, 72],
  ],
  5: [
    [26, 26],
    [74, 26],
    [50, 50],
    [26, 74],
    [74, 74],
  ],
  6: [
    [30, 24],
    [70, 24],
    [30, 50],
    [70, 50],
    [30, 76],
    [70, 76],
  ],
}

function HologramDie({
  face,
  probability,
  isTop1,
}: {
  face: number
  probability: number
  isTop1: boolean
}) {
  const pips = PIP_LAYOUTS[face] || PIP_LAYOUTS[1]
  const pct = Math.round(probability * 100)
  const opacity = Math.max(0.55, Math.min(1, 0.45 + probability * 0.65))
  const strokeColor = isTop1 ? '#fbbf24' : '#22d3ee'
  const pipColor = isTop1 ? '#fde68a' : '#cffafe'
  const glowClass = isTop1
    ? 'shadow-[0_0_22px_rgba(251,191,36,0.55)]'
    : 'shadow-[0_0_18px_rgba(34,211,238,0.45)]'

  return (
    <div className="flex flex-col items-center gap-1.5" style={{ opacity }}>
      <div className="relative">
        {isTop1 && (
          <span className="absolute -top-2.5 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full bg-amber-400 px-1.5 py-0.5 text-[9px] font-black text-slate-950 shadow">
            เต็ง 1
          </span>
        )}
        <svg
          width="58"
          height="58"
          viewBox="0 0 100 100"
          className={`rounded-xl ${glowClass} backdrop-blur-[2px]`}
        >
          <rect
            x="6"
            y="6"
            width="88"
            height="88"
            rx="18"
            fill={isTop1 ? 'rgba(251,191,36,0.14)' : 'rgba(34,211,238,0.14)'}
            stroke={strokeColor}
            strokeWidth="4.5"
          />
          {pips.map(([cx, cy], idx) => (
            <circle key={idx} cx={cx} cy={cy} r="9" fill={pipColor} />
          ))}
        </svg>
      </div>
      <div
        className={`rounded-full border px-2 py-0.5 text-[11px] font-bold ${
          isTop1
            ? 'border-amber-400/60 bg-amber-950/75 text-amber-200'
            : 'border-cyan-400/50 bg-cyan-950/75 text-cyan-200'
        }`}
      >
        หน้า {face} • {pct}%
      </div>
    </div>
  )
}

export function XRayOverlay({
  snapshotDataUrl,
  result,
  isGlobalModel = false,
}: XRayOverlayProps) {
  const rec = result.recommendation
  const top3 = result.top_3_dice.slice(0, 3)

  return (
    <div className="relative overflow-hidden rounded-2xl border border-cyan-500/60 bg-slate-950 shadow-[0_0_28px_rgba(6,182,212,0.22)]">
      {/* Background: X-Ray styled lid snapshot or cyber radar fallback */}
      <div className="relative h-64 w-full sm:h-72">
        {snapshotDataUrl ? (
          <img
            src={snapshotDataUrl}
            alt="X-Ray simulated view"
            className="h-full w-full object-cover brightness-[0.55] contrast-125 saturate-50 hue-rotate-180"
          />
        ) : (
          <div
            className="h-full w-full opacity-60"
            style={{
              backgroundImage:
                'radial-gradient(circle at 50% 50%, rgba(6,182,212,0.24) 0%, rgba(2,6,23,0.95) 70%), linear-gradient(rgba(34,211,238,0.12) 1px, transparent 1px), linear-gradient(90deg, rgba(34,211,238,0.12) 1px, transparent 1px)',
              backgroundSize: '100% 100%, 24px 24px, 24px 24px',
            }}
          />
        )}

        {/* Cyan holographic veil */}
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-cyan-950/60 via-cyan-900/20 to-slate-950/90" />

        {/* Animated X-Ray scan line */}
        <div className="pointer-events-none absolute inset-x-0 top-0 h-full overflow-hidden">
          <div className="animate-xray-scan h-10 w-full bg-gradient-to-b from-transparent via-cyan-400/35 to-transparent border-b border-cyan-300/70" />
        </div>

        {/* Top HUD */}
        <div className="absolute top-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[10px] font-bold">
          <div className="flex items-center gap-1.5">
            <span className="inline-flex items-center gap-1 rounded-full border border-cyan-400/50 bg-slate-950/80 px-2.5 py-1 text-cyan-300 backdrop-blur">
              <ScanEye className="h-3.5 w-3.5" />
              ADMIN X-RAY
            </span>
            {isGlobalModel && (
              <span className="rounded-full border border-indigo-400/50 bg-indigo-950/80 px-2 py-1 text-indigo-200 backdrop-blur">
                GLOBAL MODEL
              </span>
            )}
          </div>
          {rec && (
            <span
              className={`rounded-full border px-2.5 py-1 backdrop-blur ${
                rec.action === 'skip'
                  ? 'border-amber-400/60 bg-amber-950/80 text-amber-200'
                  : 'border-emerald-400/60 bg-emerald-950/80 text-emerald-200'
              }`}
            >
              {rec.label} ({result.confidence_score}%)
            </span>
          )}
        </div>

        {/* Centered Cup ROI targeting frame with 3 glowing translucent dice */}
        <div className="absolute inset-0 flex items-center justify-center px-4">
          <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border-2 border-dashed border-cyan-400/70 bg-slate-950/45 px-4 py-4 backdrop-blur-[2px]">
            <div className="flex items-center justify-center gap-3 sm:gap-5">
              {top3.map((d, idx) => (
                <HologramDie
                  key={d.face}
                  face={d.face}
                  probability={d.probability}
                  isTop1={idx === 0}
                />
              ))}
            </div>
          </div>
        </div>

        {/* Bottom HUD */}
        <div className="absolute bottom-2 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[10px]">
          <div className="flex items-center gap-2 font-semibold text-cyan-200">
            {result.expected_sum != null && (
              <span className="rounded bg-slate-950/80 px-2 py-0.5 border border-cyan-500/40">
                แต้มรวมคาดการณ์: {result.expected_sum.toFixed(1)}
              </span>
            )}
            {result.models_agree != null && (
              <span
                className={`rounded px-2 py-0.5 border ${
                  result.models_agree
                    ? 'border-emerald-500/40 bg-emerald-950/75 text-emerald-300'
                    : 'border-rose-500/40 bg-rose-950/75 text-rose-300'
                }`}
              >
                {result.models_agree ? 'สอดคล้องกัน' : 'ขัดแย้งกัน'}
              </span>
            )}
          </div>
          <span className="text-[10px] text-slate-300/80">
            ภาพจำลองความน่าจะเป็น (ไม่ใช่เอ็กซ์เรย์จริง)
          </span>
        </div>
      </div>
    </div>
  )
}
