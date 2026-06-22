# 🎸 Guitar Tone Analyzer

วิเคราะห์เสียงกีต้าร์จากไฟล์เสียง แล้วเทียบว่าโทนเสียงของคุณใกล้เคียงกับศิลปินคนไหนมากที่สุด พร้อมแนะนำวิธีปรับ **Gain / EQ / Amp Knob / Effect Chain** เพื่อให้เสียงเหมือนศิลปินคนนั้น

โปรเจกต์นี้ใช้ `librosa` วิเคราะห์ลักษณะเสียง (Spectral Centroid, RMS, Zero-Crossing Rate, Frequency Bands ฯลฯ) แล้วเทียบกับฐานข้อมูลโทนเสียงของศิลปินกีต้าร์ระดับตำนาน 7 คน

---

## ✨ ฟีเจอร์หลัก

- 📂 รองรับไฟล์เสียงหลายฟอร์แมต: `.wav` `.mp3` `.flac` `.ogg` `.aiff` `.m4a`
- 📊 วิเคราะห์ลักษณะเสียงเชิงลึก: Brightness, Saturation, Bass/Mid/Treble Presence, Dynamic Range, Harmonic Richness
- 🏆 จัดอันดับความเหมือน (Similarity %) กับศิลปินทั้งหมดในฐานข้อมูล
- 🎯 เลือกศิลปิน "เป้าหมาย" ที่อยากให้เสียงเหมือน (หรือให้ระบบเลือกอัตโนมัติ)
- 🎛️ เทียบตำแหน่ง **Amp Knob** (Volume / Bass / Middle / Treble / Presence / Gain) ของคุณกับค่าที่ควรปรับ พร้อมลูกศรบอกทิศทาง
- 🎚️ แนะนำค่า **EQ** แบบละเอียดทุกแบนด์ความถี่
- 🔗 แนะนำ **Effect Chain** และอุปกรณ์ที่ศิลปินต้นแบบใช้จริง
- 💡 เคล็ดลับการเล่น (Picking Technique) และสายกีต้าร์ (Strings) ที่ใช้
- 🎮 มีโหมด Demo สร้างเสียงกีต้าร์สังเคราะห์ ทดสอบได้แม้ไม่มีไฟล์เสียงจริง

### 🎤 ศิลปินในฐานข้อมูล

| ศิลปิน | วง | สไตล์เด่น |
|---|---|---|
| Eddie Van Halen | Van Halen | Brown Sound, High Gain, Tapping |
| Slash | Guns N' Roses | Mid-forward, Bluesy Bends |
| John Mayer | John Mayer Trio | Clean to Edge-of-Breakup, Dynamic |
| David Gilmour | Pink Floyd | Sustain, Big Muff, Slow Vibrato |
| Jimi Hendrix | The Jimi Hendrix Experience | Fuzz, Wah, Octavia |
| Carlos Santana | Santana | Violin-like Mids, Mesa Boogie |
| Kurt Cobain | Nirvana | Mid-scooped, Raw Distortion |

---

## 🧰 ติดตั้ง (Installation)

ต้องใช้ **Python 3.8+**

```bash
pip install numpy librosa soundfile scipy
```

> 💡 ถ้าใช้ macOS/Linux และเจอปัญหาเกี่ยวกับ `librosa` ให้ติดตั้ง `ffmpeg` เพิ่ม เพื่อรองรับไฟล์ `.mp3` / `.m4a`:
> ```bash
> # macOS
> brew install ffmpeg
> # Ubuntu/Debian
> sudo apt install ffmpeg
> ```

---

## 🚀 วิธีใช้งาน (Usage)

### 1. วิเคราะห์ไฟล์เสียงของคุณ (โหมด Interactive)

```bash
python3 guitar_tone_analyzer.py my_guitar_recording.wav
```

โปรแกรมจะให้คุณเลือกศิลปินเป้าหมายจากเมนูแบบ Interactive:

```
  ┌─────────────────────────────────────────────────────┐
  │  เลือกศิลปินที่อยากให้เสียงเหมือน (Target Artist)   │
  └─────────────────────────────────────────────────────┘

  [1] Eddie Van Halen
       Eruption, Ain't Talkin' 'bout Love

  [2] Slash (Guns N' Roses)
       Sweet Child O' Mine, Paradise City

  ...

  [0] ไม่ระบุ — ให้ script เลือกที่ใกล้เคียงที่สุดอัตโนมัติ

  เลือกหมายเลข (0–7) :
```

### 2. ระบุศิลปินเป้าหมายตรง ๆ (ข้ามเมนู)

```bash
python3 guitar_tone_analyzer.py my_guitar_recording.wav --target eddie_van_halen
```

ค่าที่ใช้กับ `--target` ได้:

```
eddie_van_halen
slash
john_mayer
david_gilmour
jimi_hendrix
carlos_santana
kurt_cobain
```

### 3. ทดลองแบบไม่มีไฟล์เสียง (Demo Mode)

สร้างเสียงกีต้าร์สังเคราะห์ขึ้นมาวิเคราะห์ทันที เหมาะสำหรับทดสอบว่าโปรแกรมทำงานถูกต้อง:

```bash
python3 guitar_tone_analyzer.py --demo
```

---

## 📄 ตัวอย่าง Output

```
=================================================================
  🎸 GUITAR TONE ANALYZER — รายงานการวิเคราะห์เสียงกีต้าร์
=================================================================

  ไฟล์  : my_guitar_recording.wav

─────────────────────────────────────────────────────────────────
  📌 วิเคราะห์เสียงของคุณ
─────────────────────────────────────────────────────────────────

  Brightness/ความสว่าง   : ███████████░░░░░░░░░ 55%
  Saturation/ความ Drive  : ████████░░░░░░░░░░░░ 40%
  Bass Presence          : ██████████░░░░░░░░░░ 50%
  Mid Presence           : █████████████░░░░░░░ 65%
  Treble Presence        : ████████░░░░░░░░░░░░ 42%
  Dynamic Range          : ██████████████░░░░░░ 70%
  Harmonic Richness      : ███████████░░░░░░░░░ 58%

  Spectral Centroid      : 2350 Hz
  RMS Energy             : 0.1120

─────────────────────────────────────────────────────────────────
  📌 เปรียบเทียบกับศิลปินทั้งหมด
─────────────────────────────────────────────────────────────────

  #    ศิลปิน                           Similarity   Bar
  ──── ──────────────────────────────── ──────────── ────────────────────
  1    John Mayer                         87.3%      ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░ ◄ เป้าหมาย
  2    David Gilmour                      74.1%      ▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░
  3    Carlos Santana                     61.8%      ▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░
  4    Slash (Guns N' Roses)              58.2%      ▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░
  ...

─────────────────────────────────────────────────────────────────
  📌 คำแนะนำ → John Mayer  [เป้าหมายของคุณ]  (87.3% match)
─────────────────────────────────────────────────────────────────

  Amp   : Two-Rock Custom Reverb, Dumble ODS clone
  Gain  : Clean to edge-of-breakup — Two-Rock Custom Reverb Sig, gain 3–4/10

─────────────────────────────────────────────────────────────────
  📌 ตั้งค่า Amp Knob เพื่อให้เสียงเหมือน John Mayer
─────────────────────────────────────────────────────────────────

  Amp    : Two-Rock Custom Reverb, Dumble ODS clone
  หมายเหตุ: Two-Rock / Dumble-style — gain ต่ำมาก, treble สูงกว่ากลาง...

  Knob              คุณ (ประมาณ)              เป้าหมาย                ต้องปรับ
  ──────────── ────────────────────────── ────────────────────────── ────────────────────
  Volume   [█████░░░░░] 4.5  →  [█████░░░░░]  5/10  ✅ คงเดิม
  Bass     [█████░░░░░] 5.0  →  [██████░░░░]  6/10  ✅ คงเดิม
  Middle   [██████░░░░] 6.5  →  [█████░░░░░]  5/10  ▼ ลด   1.5 -
  Treble   [████░░░░░░] 4.2  →  [███████░░░]  7/10  ▲ เพิ่ม 2.8 ++
  Presence [████░░░░░░] 4.0  →  [██████░░░░]  6/10  ▲ เพิ่ม 2.0 ++
  Gain     [████░░░░░░] 4.0  →  [███░░░░░░░]  3/10  ▼ ลด   1.0 -

  สิ่งที่ต้องปรับมากที่สุด (เรียงลำดับ):
  1. ▲ เพิ่ม Treble     2.8 steps  (2–8 kHz)
  2. ▲ เพิ่ม Presence   2.0 steps  (2–6 kHz (attack/bite))
  3. ▼ ลด   Middle     1.5 steps  (300 Hz – 2 kHz)
  4. ▼ ลด   Gain       1.0 steps  (ระดับ distortion/overdrive)

  [1] 🎚️ EQ — Treble/Presence
  ⚠️   เสียงมืด/อุ่นเกินไป (Brightness: 55% vs Target: 52%)
  ✅  เพิ่ม Treble/Presence
     6–8 kHz: boost +3 dB (sparkle, Strat quack)
     2–3 kHz: boost +2 dB (clarity)

  🎛️  Effect Chain:
     → Ibanez TS9 Tube Screamer — Gain low, Tone mid, Level high (boost)
     → Klon Centaur / Klon KTR — clean boost
     → Keeley Compressor Plus — ratio low, attack med
     → Hermida Zendrive (overdrive)
     → Line 6 DL4 / Strymon Timeline — dotted 8th delay
     → Strymon Big Sky — hall/plate reverb

  🎚️  EQ เป้าหมาย:
     • BASS      : 100–200 Hz: boost +2 dB (warm, full)
     • LOW_MID   : 300–500 Hz: flat
     • MID       : 800 Hz – 1 kHz: -1 dB (not honky)
     • HIGH_MID  : 2–3 kHz: boost +2 dB (clarity)
     • TREBLE    : 6–8 kHz: boost +3 dB (sparkle, Strat quack)
     • AIR       : 12 kHz+: boost +2 dB (air)

  💡 เคล็ดลับ:
     ★ Tone มาจาก Dynamic ของมือ ไม่ใช่ gain
     ★ TS9 ใช้เป็น boost ไม่ใช่ distortion
     ★ ต้องใช้ Strat หรือกีต้าร์ single coil
     ★ Playing dynamics สำคัญมาก — เล่นเบา/แรงแยกกัน

  🎸 Technique : Fingerpicking + pick hybrid, thumb-on-bass-strings SRV style
  🎵 Strings   : Ernie Ball Regular Slinky .010–.046

─────────────────────────────────────────────────────────────────
  📌 หลักการ Tone Shaping ทั่วไป
─────────────────────────────────────────────────────────────────

  ┌─────────────────────────────────────────────────────────┐
  │  GAIN   : ต่ำ = clean & dynamic | สูง = sustain & saturate
  │  BASS   : เพิ่ม = warm/full     | ลด = tight/cut-through
  │  MID    : เพิ่ม = presence/vocal | ลด = scooped/heavy
  │  TREBLE : เพิ่ม = bright/bite   | ลด = dark/warm
  └─────────────────────────────────────────────────────────┘

  Signal Chain แนะนำ:
  Guitar → Tuner → Wah → Compressor → OD/Fuzz
         → Modulation → Amp → Delay → Reverb → Cabinet/IR

=================================================================
  🎸 วิเคราะห์โดย Guitar Tone Analyzer
=================================================================
```

> 📝 ค่าตัวเลขในตัวอย่างด้านบนเป็นข้อมูลสมมติเพื่อสาธิตรูปแบบรายงานเท่านั้น ค่าจริงจะขึ้นกับไฟล์เสียงที่นำเข้า

---

## ⚙️ หลักการทำงาน (How it works)

1. **โหลดไฟล์เสียง** ด้วย `librosa.load`
2. **สกัดคุณลักษณะเสียง** เช่น Spectral Centroid, Spectral Rolloff, Spectral Flatness, Zero-Crossing Rate, RMS Energy, MFCC
3. **วิเคราะห์พลังงานแยกตามช่วงความถี่** (Sub-bass, Bass, Low-mid, Mid, High-mid, Presence, Treble, Air)
4. **แปลงเป็นค่าที่เข้าใจง่าย** เช่น Brightness, Saturation, Bass/Mid/Treble Presence, Dynamic Range, Harmonic Richness
5. **คำนวณระยะห่าง (Weighted Distance)** เทียบกับโปรไฟล์ศิลปินแต่ละคน แล้วแปลงเป็น % ความเหมือน
6. **สร้างคำแนะนำ** ปรับ Gain / EQ / Amp Knob โดยเทียบค่าปัจจุบันกับค่าเป้าหมายของศิลปินที่เลือก

---

## 📁 โครงสร้างไฟล์

```
.
├── guitar_tone_analyzer.py   # สคริปต์หลัก
└── README.md
```

---

## 🛠️ ข้อจำกัด & ข้อควรรู้

- การวิเคราะห์อ้างอิงจาก**ลักษณะทางเสียง** (spectral features) เท่านั้น ไม่ใช่การวิเคราะห์ตัวโน้ตหรือทำนอง
- โปรไฟล์ศิลปินอิงจากข้อมูลที่ทราบกันทั่วไปเกี่ยวกับอุปกรณ์และลักษณะเสียง อาจไม่ตรง 100% กับการบันทึกเสียงจริงทุกเพลง
- ผลลัพธ์ขึ้นกับคุณภาพการอัดเสียงต้นฉบับ (DI, มิกซ์, ไมค์ที่ใช้ ฯลฯ)

---

## 📜 License

ใส่ License ของโปรเจกต์คุณที่นี่ (เช่น MIT License)
