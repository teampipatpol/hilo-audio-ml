# Hi-Lo Audio ML (Full-stack)

ระบบเก็บเสียงเขย่าไฮโล เทรนโมเดล Machine Learning ในเครื่อง และคำนวณความน่าจะเป็นของ:
- **สูง / ต่ำ** (พร้อม % ความน่าจะเป็น)
- **เต็ง 1 ลูกที่มั่นใจที่สุด** และ **3 ลูกที่มีโอกาสออกสูงสุด**
- **ความน่าจะเป็นของหน้าลูกเต๋า 1–6**

ปรับแต่ง Audio Pipeline ให้รองรับ **ถ้วยอัดดินน้ำมัน** (เสียงทึบ/เบา) โดยใช้ Peak Normalization, Pre-emphasis, MFCC + Delta MFCC (50Hz–4kHz), Spectral Contrast และ Onset Strength

## 1. รัน Backend (Python + FastAPI)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
> หมายเหตุ: ควรมี `ffmpeg` ในเครื่อง (`brew install ffmpeg`) เพื่อแปลงไฟล์เสียง `.webm` จาก Browser เป็น `.wav` 16kHz

## 2. รัน Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
เปิดเบราว์เซอร์ที่ `http://localhost:5173`
