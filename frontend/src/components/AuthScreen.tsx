import { type FormEvent, useState } from 'react'
import { Dices, LogIn } from 'lucide-react'
import { type AuthSession, loginUser, saveAuth } from '../api/client'

interface AuthScreenProps {
  onAuthenticated: (session: AuthSession) => void
}

export function AuthScreen({ onAuthenticated }: AuthScreenProps) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    setSubmitting(true)
    try {
      const session = await loginUser(username, password)
      saveAuth(session)
      onAuthenticated(session)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'เข้าสู่ระบบไม่สำเร็จ')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="mx-auto flex min-h-screen max-w-sm flex-col justify-center px-4 py-10">
      <div className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/85 p-6 shadow-xl">
        <div className="flex flex-col items-center gap-2 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-emerald-500/20 text-emerald-400">
            <Dices className="h-7 w-7" />
          </div>
          <h1 className="text-xl font-bold text-white">Hi-Lo Multimodal ML</h1>
          <p className="text-xs text-slate-400">
            แต่ละบัญชีจะแยกไฟล์เสียงและโมเดล AI เป็นส่วนตัวสำหรับเครื่อง/ถ้วยของคุณโดยเฉพาะ
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-300">ชื่อผู้ใช้</label>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoCapitalize="none"
              autoCorrect="off"
              autoComplete="username"
              required
              placeholder="กรอกชื่อผู้ใช้"
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-300">รหัสผ่าน / PIN</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password"
              required
              placeholder="อย่างน้อย 4 ตัวอักษร"
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          {error && (
            <div className="rounded-xl border border-rose-800 bg-rose-950/60 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 py-3 text-sm font-bold text-white transition hover:bg-emerald-500 disabled:opacity-50"
          >
            <LogIn className="h-4 w-4" />
            {submitting ? 'กำลังเข้าสู่ระบบ...' : 'เข้าสู่ระบบ'}
          </button>
        </form>

        <div className="space-y-1 text-center text-[11px] text-slate-500">
          <p>หากยังไม่มีบัญชี กรุณาติดต่อ Admin เพื่อเพิ่มผู้ใช้ให้ครับ</p>
          <p>จำการเข้าสู่ระบบบนเครื่องให้อัตโนมัติ 30 วัน</p>
        </div>
      </div>
    </div>
  )
}
