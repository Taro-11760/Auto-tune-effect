#!/usr/bin/env python3
"""
Guitar Tone Analyzer
วิเคราะห์เสียงกีต้าร์และแนะนำการปรับ Effect เพื่อให้เสียงเหมือนศิลปิน
"""

import sys
import os
import numpy as np
import librosa
import librosa.display
import soundfile as sf
import scipy.signal
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

# ========================================================
# DATABASE: Artist Tone Profiles (based on characteristic analysis)
# ========================================================
ARTIST_PROFILES = {
    "eddie_van_halen": {
        "name": "Eddie Van Halen",
        "bands": ["Van Halen"],
        "signature_songs": ["Eruption", "Ain't Talkin' 'bout Love", "Hot for Teacher"],
        "spectral_centroid_mean": 3200,   # Hz — bright but not harsh
        "spectral_rolloff_mean": 7500,    # Hz
        "spectral_flatness_mean": 0.018,  # moderate compression/sustain
        "rms_energy_mean": 0.18,          # hot input
        "zcr_mean": 0.08,
        "brightness": 0.72,               # 0=dark, 1=bright
        "saturation": 0.85,               # high gain / brown sound
        "bass_presence": 0.55,            # mid-scooped slightly
        "mid_presence": 0.70,             # upper mids pushed
        "treble_presence": 0.75,
        "dynamic_range": 0.45,            # compressed, sustain-heavy
        "harmonics_ratio": 0.78,          # rich harmonics (Marshall+EVH mods)
        "eq_description": {
            "bass": "65–200 Hz: boost +3–4 dB (tight, punchy low end)",
            "low_mid": "250–500 Hz: cut -2 dB (reduce muddiness)",
            "mid": "800 Hz – 1.5 kHz: boost +4–5 dB (the 'brown sound' presence)",
            "high_mid": "2–4 kHz: boost +3 dB (bite and clarity)",
            "treble": "5–8 kHz: boost +2 dB (air, harmonic sheen)",
            "air": "10 kHz+: slight cut -1 dB (not too brittle)"
        },
        "gain_stage": "High gain — two-stage preamp (Marshall 1959 + Variac mod ~90V), push past 7/10 on gain",
        "amp_description": "Marshall Super Lead (Plexi) modded, 100W into 4×12 Celestion Greenbacks",
        "effects_chain": [
            "MXR Phase 90 (EVH Script logo) — Rate: 9 o'clock, medium slow",
            "MXR Flanger — Manual: 9, Width: 2, Speed: 8, Regen: 12 o'clock",
            "Echoplex EP-3 (tape delay) — pre-amp boost, ~140ms delay, low mix",
            "Univox EC-80 Spring Reverb — subtle room reverb",
            "NO Distortion Pedal — gain from amp only"
        ],
        "picking_technique": "Heavy picking attack, loose wrist, frequent tapping (right-hand hammer-on), whammy bar dives",
        "strings": "Fender bullets .009–.042 (detuned or standard E)",
        "amp_knobs": {
            "volume":   8,
            "bass":     5,
            "middle":   7,
            "treble":   7,
            "presence": 8,
            "gain":     8,
        },
        "amp_knobs_note": "Marshall Plexi ไม่มี Gain knob — ได้ gain จาก Volume สูง + Variac ลดไฟ ~90V ทำให้ amp saturate เร็ว",
        "tips": [
            "ใช้ Marshall-style amp ปรับ Presence ขึ้น Resonance กลาง",
            "Volume knob กีต้าร์ต้องเปิดเต็ม 10 ตลอด",
            "Phase 90 เปิดตลอดสำหรับเพลงส่วนใหญ่",
            "Sustain สำคัญมาก — ต้องมี compressor ธรรมชาติจาก amp",
            "Picking attack แรงแต่ wrist ผ่อนคลาย"
        ]
    },
    "slash": {
        "name": "Slash (Guns N' Roses)",
        "bands": ["Guns N' Roses", "Velvet Revolver", "Slash's Snakepit"],
        "signature_songs": ["Sweet Child O' Mine", "Paradise City", "November Rain"],
        "spectral_centroid_mean": 2800,
        "spectral_rolloff_mean": 6800,
        "spectral_flatness_mean": 0.022,
        "rms_energy_mean": 0.16,
        "zcr_mean": 0.07,
        "brightness": 0.65,
        "saturation": 0.80,
        "bass_presence": 0.60,
        "mid_presence": 0.80,
        "treble_presence": 0.65,
        "dynamic_range": 0.50,
        "harmonics_ratio": 0.75,
        "eq_description": {
            "bass": "80–200 Hz: boost +2 dB",
            "low_mid": "300–500 Hz: flat or -1 dB",
            "mid": "700 Hz – 1.2 kHz: boost +5–6 dB (Slash's vocal mid)",
            "high_mid": "2–3 kHz: boost +2 dB",
            "treble": "5–7 kHz: +1 dB",
            "air": "10 kHz+: flat"
        },
        "gain_stage": "High gain — Marshall JCM800 2203, gain 8/10",
        "amp_description": "Marshall JCM800 into 4×12 with Celestion G12-65",
        "effects_chain": [
            "Boss SD-1 (overdrive boost into front of amp) — กด level สูง, gain ต่ำ",
            "MXR Classic 108 Fuzz (บางเพลง)",
            "Dunlop GCB-95 Cry Baby — sweep mid-high",
            "Roland RE-150 Space Echo (studio)",
            "Slight reverb จาก amp"
        ],
        "picking_technique": "Medium-heavy attack, bluesy bends, lots of vibrato, pentatonic-based",
        "strings": "Gibson Brite Wires .011–.049",
        "amp_knobs": {
            "volume":   7,
            "bass":     6,
            "middle":   8,
            "treble":   6,
            "presence": 6,
            "gain":     8,
        },
        "amp_knobs_note": "JCM800 — Gain channel, ปิด reverb ทั้งหมด ให้แห้ง เสียงตัดคม",
        "tips": [
            "Mids สำคัญที่สุด — กีต้าร์ต้องตัดผ่านวง",
            "Gain สูงแต่ยังได้ยิน Note แยกชัด",
            "Vibrato กว้างและช้า — ลักษณะ blues",
            "Bridge pickup ตลอด (Les Paul neck for solos บางท่อน)"
        ]
    },
    "john_mayer": {
        "name": "John Mayer",
        "bands": ["John Mayer Trio", "Dead & Company"],
        "signature_songs": ["Slow Dancing in a Burning Room", "Gravity", "Continuum"],
        "spectral_centroid_mean": 2200,
        "spectral_rolloff_mean": 5500,
        "spectral_flatness_mean": 0.035,
        "rms_energy_mean": 0.10,
        "zcr_mean": 0.06,
        "brightness": 0.52,
        "saturation": 0.35,
        "bass_presence": 0.65,
        "mid_presence": 0.60,
        "treble_presence": 0.55,
        "dynamic_range": 0.75,
        "harmonics_ratio": 0.55,
        "eq_description": {
            "bass": "100–200 Hz: boost +2 dB (warm, full)",
            "low_mid": "300–500 Hz: flat",
            "mid": "800 Hz – 1 kHz: -1 dB (not honky)",
            "high_mid": "2–3 kHz: boost +2 dB (clarity)",
            "treble": "6–8 kHz: boost +3 dB (sparkle, Strat quack)",
            "air": "12 kHz+: boost +2 dB (air)"
        },
        "gain_stage": "Clean to edge-of-breakup — Two-Rock Custom Reverb Sig, gain 3–4/10",
        "amp_description": "Two-Rock Custom Reverb, Dumble ODS clone",
        "effects_chain": [
            "Ibanez TS9 Tube Screamer — Gain low, Tone mid, Level high (boost)",
            "Klon Centaur / Klon KTR — clean boost",
            "Keeley Compressor Plus — ratio low, attack med",
            "Hermida Zendrive (overdrive)",
            "Line 6 DL4 / Strymon Timeline — dotted 8th delay",
            "Strymon Big Sky — hall/plate reverb"
        ],
        "picking_technique": "Fingerpicking + pick hybrid, thumb-on-bass-strings SRV style, soft-medium attack",
        "strings": "Ernie Ball Regular Slinky .010–.046",
        "amp_knobs": {
            "volume":   5,
            "bass":     6,
            "middle":   5,
            "treble":   7,
            "presence": 6,
            "gain":     3,
        },
        "amp_knobs_note": "Two-Rock / Dumble-style — gain ต่ำมาก, treble สูงกว่ากลาง, ใช้ TS9 เป็น boost แทน gain สูง",
        "tips": [
            "Tone มาจาก Dynamic ของมือ ไม่ใช่ gain",
            "TS9 ใช้เป็น boost ไม่ใช่ distortion",
            "ต้องใช้ Strat หรือกีต้าร์ single coil",
            "Playing dynamics สำคัญมาก — เล่นเบา/แรงแยกกัน"
        ]
    },
    "david_gilmour": {
        "name": "David Gilmour (Pink Floyd)",
        "bands": ["Pink Floyd"],
        "signature_songs": ["Comfortably Numb", "Shine On You Crazy Diamond", "Time"],
        "spectral_centroid_mean": 2400,
        "spectral_rolloff_mean": 6200,
        "spectral_flatness_mean": 0.028,
        "rms_energy_mean": 0.12,
        "zcr_mean": 0.055,
        "brightness": 0.58,
        "saturation": 0.50,
        "bass_presence": 0.60,
        "mid_presence": 0.65,
        "treble_presence": 0.62,
        "dynamic_range": 0.70,
        "harmonics_ratio": 0.62,
        "eq_description": {
            "bass": "100 Hz: boost +2 dB",
            "low_mid": "400 Hz: cut -2 dB",
            "mid": "1 kHz: flat",
            "high_mid": "2.5 kHz: boost +3 dB",
            "treble": "6 kHz: boost +2 dB",
            "air": "12 kHz: +1 dB"
        },
        "gain_stage": "Light to medium overdrive — Hiwatt DR103, gain 4–5/10",
        "amp_description": "Hiwatt DR103 + WEM Super Starfinder 200 cabs",
        "effects_chain": [
            "Electro-Harmonix Big Muff Pi (fuzz/sustain) — sustain 70%, tone 40%",
            "Boss CS-2 Compressor — Attack fast, Sustain med",
            "Colorsound Power Boost (vintage boost)",
            "Electric Mistress Flanger — low rate, medium depth",
            "Uni-Vibe (vibrato mode) — slow rate",
            "Binson Echorec (multi-tap delay) — 3 repeats, ~380ms",
            "Yamaha RA-200 Rotary Cabinet (leslie effect)"
        ],
        "picking_technique": "Clean, deliberate picking, slow wide vibrato, sustained bends, pentatonic minor",
        "strings": "GHS Boomers .010–.048 or Fender .010s",
        "amp_knobs": {
            "volume":   6,
            "bass":     6,
            "middle":   5,
            "treble":   7,
            "presence": 5,
            "gain":     4,
        },
        "amp_knobs_note": "Hiwatt DR103 — clean headroom สูงมาก, gain ต่ำ ความดังมาจาก master volume, Big Muff ทำ distortion แทน",
        "tips": [
            "Vibrato ช้าและกว้าง — ลักษณะ vocal",
            "Delay สำคัญมาก (Binson Echorec = multi-tap)",
            "Big Muff ต้องปรับ Tone ไม่ให้หนาเกิน",
            "เน้น Note เดี่ยวที่ emotionally powerful มากกว่า speed"
        ]
    },
    "jimi_hendrix": {
        "name": "Jimi Hendrix",
        "bands": ["Jimi Hendrix Experience", "Band of Gypsys"],
        "signature_songs": ["Purple Haze", "Voodoo Child", "Little Wing"],
        "spectral_centroid_mean": 2600,
        "spectral_rolloff_mean": 7000,
        "spectral_flatness_mean": 0.040,
        "rms_energy_mean": 0.15,
        "zcr_mean": 0.09,
        "brightness": 0.62,
        "saturation": 0.65,
        "bass_presence": 0.70,
        "mid_presence": 0.72,
        "treble_presence": 0.68,
        "dynamic_range": 0.60,
        "harmonics_ratio": 0.70,
        "eq_description": {
            "bass": "80–150 Hz: boost +3 dB (full, warm)",
            "low_mid": "300 Hz: flat",
            "mid": "900 Hz – 1.5 kHz: boost +3 dB",
            "high_mid": "2.5–4 kHz: boost +3 dB (vocal quality)",
            "treble": "6–8 kHz: +2 dB",
            "air": "10 kHz+: flat"
        },
        "gain_stage": "Medium-high gain — Marshall Super Lead, gain 7–8/10",
        "amp_description": "Marshall Super Lead 100W (x2 stacked), Fender Vibroverb (studio)",
        "effects_chain": [
            "Vox wah-wah (Clyde McCoy) — ช้า theatrical sweep",
            "Roger Mayer Fuzz Face (Ge transistor) — fuzz 80%, vol 70%",
            "Roger Mayer Octavia (octave fuzz) — upper octave blend 50%",
            "Uni-Vibe (vibrato/chorus) — slow rate, deep",
            "Marshall Tremolo — medium speed"
        ],
        "picking_technique": "Thumb-over-neck bass notes, left-hand muting, percussive strumming, whammy dives",
        "strings": "Fender Rock 'n Roll .010–.038 (upside-down strung, left-hand guitar)",
        "amp_knobs": {
            "volume":   9,
            "bass":     7,
            "middle":   7,
            "treble":   7,
            "presence": 7,
            "gain":     7,
        },
        "amp_knobs_note": "Marshall Super Lead — ทุก knob เปิดสูง ได้ยิน 'wall of sound', ใช้ Volume กีต้าร์ควบคุม clean/dirty",
        "tips": [
            "Wah-wah ใช้แบบ slow-motion dramatic sweep",
            "Fuzz Face ต้องเป็น Germanium ไม่ใช่ Silicon",
            "ใช้ Volume knob กีต้าร์ควบคุม gain",
            "Octavia สำคัญสำหรับ high-register solos"
        ]
    },
    "carlos_santana": {
        "name": "Carlos Santana",
        "bands": ["Santana"],
        "signature_songs": ["Smooth", "Oye Como Va", "Black Magic Woman"],
        "spectral_centroid_mean": 2500,
        "spectral_rolloff_mean": 6500,
        "spectral_flatness_mean": 0.020,
        "rms_energy_mean": 0.14,
        "zcr_mean": 0.065,
        "brightness": 0.60,
        "saturation": 0.75,
        "bass_presence": 0.55,
        "mid_presence": 0.85,
        "treble_presence": 0.65,
        "dynamic_range": 0.50,
        "harmonics_ratio": 0.72,
        "eq_description": {
            "bass": "80–150 Hz: flat",
            "low_mid": "250–400 Hz: cut -2 dB",
            "mid": "800 Hz – 2 kHz: boost +6 dB (violin-like mids!)",
            "high_mid": "3–4 kHz: boost +2 dB",
            "treble": "6 kHz: +1 dB",
            "air": "10 kHz+: flat"
        },
        "gain_stage": "High gain — Mesa Boogie Mark I (first production), gain 8/10",
        "amp_description": "Mesa Boogie Mark I → นี่คือ amp ที่ Mesa Boogie เกิดมาเพื่อ Santana",
        "effects_chain": [
            "Ibanez TS808 Tube Screamer — Gain 50%, Tone 60%, Level 70%",
            "MXR Phase 90 — medium rate",
            "Boss DD-3 / Roland RE-201 Space Echo",
            "Leslie cabinet (rotating speaker) — บางเพลง"
        ],
        "picking_technique": "Smooth legato, lots of vibrato, pentatonic/dorian minor, thumb-over muting",
        "strings": "Dean Markley .009–.042 or .010–.046",
        "amp_knobs": {
            "volume":   7,
            "bass":     4,
            "middle":   9,
            "treble":   6,
            "presence": 6,
            "gain":     8,
        },
        "amp_knobs_note": "Mesa Boogie Mark I — Middle สูงสุดในบรรดาทุกศิลปิน นี่คือ 'violin tone' ของ Santana",
        "tips": [
            "MIDS คือทุกอย่างของ Santana — ถ้าไม่มี mids ไม่ใช่ Santana",
            "Sustain ยาวมาก — ต้องการ gain สูงและ amp ดีด",
            "Vibrato เป็นเอกลักษณ์ — เร็วกว่า Gilmour แต่ smoother",
            "Mesa Boogie คือ amp หลัก — ไม่มีทางเลี่ยง"
        ]
    },
    "kurt_cobain": {
        "name": "Kurt Cobain (Nirvana)",
        "bands": ["Nirvana"],
        "signature_songs": ["Smells Like Teen Spirit", "Come as You Are", "Heart-Shaped Box"],
        "spectral_centroid_mean": 3500,
        "spectral_rolloff_mean": 8000,
        "spectral_flatness_mean": 0.055,
        "rms_energy_mean": 0.20,
        "zcr_mean": 0.12,
        "brightness": 0.80,
        "saturation": 0.90,
        "bass_presence": 0.50,
        "mid_presence": 0.60,
        "treble_presence": 0.85,
        "dynamic_range": 0.35,
        "harmonics_ratio": 0.60,
        "eq_description": {
            "bass": "100 Hz: flat or -1 dB",
            "low_mid": "400 Hz: cut -3 dB (scooped)",
            "mid": "800 Hz – 1 kHz: cut -2 dB (mid-scooped)",
            "high_mid": "2–4 kHz: boost +3 dB",
            "treble": "5–8 kHz: boost +5 dB (harsh, raw)",
            "air": "10 kHz+: boost +3 dB (fizzy)"
        },
        "gain_stage": "Extreme gain / fuzz — DS-1 into Mesa Boogie Studio Preamp, gain max",
        "amp_description": "Fender Twin Reverb (clean platform) + Mesa Boogie Studio Preamp, Randall RG100",
        "effects_chain": [
            "Boss DS-1 Distortion — Distortion max, Tone 60%, Level 70%",
            "Electro-Harmonix Small Clone Chorus — Rate: slow, Depth: on (full)",
            "Electro-Harmonix Poly Chorus",
            "DigiTech PDS 8000 Delay (live)",
        ],
        "picking_technique": "Aggressive downstrokes, power chords, dynamic verse-chorus contrast (quiet/loud)",
        "strings": "Ernie Ball Super Slinky .009–.042",
        "amp_knobs": {
            "volume":   8,
            "bass":     5,
            "middle":   4,
            "treble":   8,
            "presence": 7,
            "gain":     10,
        },
        "amp_knobs_note": "DS-1 ทำ gain หลัก (Distortion = max), amp ตั้ง gain สูง + mid scoop — เสียงแบบ grunge ไม่มี vocal mid",
        "tips": [
            "DS-1 Distortion knob ต้องแทบ full",
            "Small Clone Chorus เปิดตลอดเวลา",
            "ความแตกต่าง verse (clean/quiet) vs chorus (full distortion) คือทุกอย่าง",
            "ไม่ต้องกังวลเรื่อง precision — rawness คือ tone"
        ]
    }
}

# ========================================================
# AUDIO ANALYSIS FUNCTIONS
# ========================================================

def load_audio(filepath):
    """Load audio file and return signal + sample rate"""
    print(f"\n📂 กำลังโหลดไฟล์: {filepath}")
    y, sr = librosa.load(filepath, sr=None, mono=True)
    duration = len(y) / sr
    print(f"   ✅ โหลดสำเร็จ: {duration:.2f} วินาที, Sample Rate: {sr} Hz")
    return y, sr

def analyze_spectral(y, sr):
    """Extract comprehensive spectral features"""
    # Spectral centroid (brightness)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    
    # Spectral rolloff (energy distribution)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    
    # Spectral flatness (noise vs tonal — more flat = more noise/distortion)
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    
    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    
    # Zero crossing rate (roughness/distortion indicator)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    
    # RMS energy
    rms = librosa.feature.rms(y=y)[0]
    
    # MFCCs for timbre
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    return {
        "centroid_mean": float(np.mean(centroid)),
        "centroid_std": float(np.std(centroid)),
        "rolloff_mean": float(np.mean(rolloff)),
        "flatness_mean": float(np.mean(flatness)),
        "bandwidth_mean": float(np.mean(bandwidth)),
        "zcr_mean": float(np.mean(zcr)),
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "mfcc_mean": np.mean(mfcc, axis=1).tolist(),
        "dynamic_range": float(np.max(rms) - np.min(rms)) / (np.max(rms) + 1e-10)
    }

def analyze_frequency_bands(y, sr):
    """Analyze energy in specific frequency bands"""
    # Compute power spectrum
    n_fft = 4096
    stft = np.abs(librosa.stft(y, n_fft=n_fft))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    power = np.mean(stft**2, axis=1)
    
    def band_energy(f_low, f_high):
        mask = (freqs >= f_low) & (freqs < f_high)
        if not np.any(mask):
            return 0.0
        return float(np.mean(power[mask]))
    
    total = np.mean(power) + 1e-10
    
    bands = {
        "sub_bass":   band_energy(20, 80) / total,
        "bass":       band_energy(80, 200) / total,
        "low_mid":    band_energy(200, 500) / total,
        "mid":        band_energy(500, 1500) / total,
        "high_mid":   band_energy(1500, 4000) / total,
        "presence":   band_energy(4000, 6000) / total,
        "treble":     band_energy(6000, 10000) / total,
        "air":        band_energy(10000, sr//2) / total,
    }
    
    return bands

def compute_derived_features(spectral, bands):
    """Convert raw analysis to normalized tone characteristics"""
    # Normalize centroid to 0-1 (typical guitar range 500-8000 Hz)
    brightness = min(1.0, max(0.0, (spectral["centroid_mean"] - 500) / 7500))
    
    # Saturation/distortion from flatness and ZCR
    saturation = min(1.0, spectral["flatness_mean"] * 20 + spectral["zcr_mean"] * 5)
    
    # Dynamic range (0=compressed, 1=very dynamic)
    dynamic_range = spectral["dynamic_range"]
    
    # Harmonics richness (inverse of flatness, scaled)
    harmonics_ratio = max(0.0, 1.0 - spectral["flatness_mean"] * 15)
    
    return {
        "brightness": brightness,
        "saturation": min(1.0, saturation),
        "bass_presence": min(1.0, (bands["bass"] + bands["sub_bass"]) * 8),
        "mid_presence": min(1.0, (bands["mid"] + bands["low_mid"]) * 5),
        "treble_presence": min(1.0, (bands["treble"] + bands["presence"]) * 6),
        "dynamic_range": dynamic_range,
        "harmonics_ratio": min(1.0, harmonics_ratio),
    }

def compute_distance(user_features, artist_profile):
    """Compute weighted distance between user tone and artist profile"""
    keys = ["brightness", "saturation", "bass_presence", "mid_presence",
            "treble_presence", "dynamic_range", "harmonics_ratio"]
    
    # Weights: which features matter more
    weights = {
        "brightness": 1.5,
        "saturation": 2.0,    # gain/distortion most defining
        "bass_presence": 1.0,
        "mid_presence": 1.8,  # mids = character
        "treble_presence": 1.2,
        "dynamic_range": 1.0,
        "harmonics_ratio": 1.3,
    }
    
    # Also compare raw spectral
    centroid_diff = abs(user_features["spectral"]["centroid_mean"] - artist_profile["spectral_centroid_mean"])
    centroid_norm = centroid_diff / 5000.0
    
    total_weight = sum(weights.values()) + 1.5
    distance = centroid_norm * 1.5
    
    for k in keys:
        user_val = user_features["derived"].get(k, 0.5)
        artist_val = artist_profile.get(k, 0.5)
        distance += weights[k] * abs(user_val - artist_val)
    
    return distance / total_weight

def rank_artists(user_features):
    """Rank all artists by similarity to user's tone"""
    rankings = []
    for artist_id, profile in ARTIST_PROFILES.items():
        dist = compute_distance(user_features, profile)
        similarity = max(0, 100 - dist * 120)
        rankings.append((artist_id, profile["name"], similarity, dist))
    
    rankings.sort(key=lambda x: x[2], reverse=True)
    return rankings

def generate_adjustment_advice(user_features, target_artist_id):
    """Generate specific adjustment advice to match a target artist"""
    profile = ARTIST_PROFILES[target_artist_id]
    derived = user_features["derived"]
    spectral = user_features["spectral"]
    bands = user_features["bands"]
    
    advice = []
    
    # ---- GAIN / SATURATION ----
    sat_diff = profile["saturation"] - derived["saturation"]
    if abs(sat_diff) > 0.12:
        if sat_diff > 0:
            advice.append({
                "category": "🔊 Gain / Distortion",
                "issue": f"เสียงของคุณ Clean/Low-gain เกินไป (Current: {derived['saturation']:.0%}, Target: {profile['saturation']:.0%})",
                "fix": f"เพิ่ม Gain/Drive ประมาณ {abs(sat_diff)*100:.0f}% — {profile['gain_stage']}"
            })
        else:
            advice.append({
                "category": "🔊 Gain / Distortion",
                "issue": f"เสียงของคุณมี Gain/Distortion มากเกินไป (Current: {derived['saturation']:.0%}, Target: {profile['saturation']:.0%})",
                "fix": f"ลด Gain/Drive ลง {abs(sat_diff)*100:.0f}% — {profile['gain_stage']}"
            })
    
    # ---- EQ: BRIGHTNESS ----
    bright_diff = profile["brightness"] - derived["brightness"]
    if abs(bright_diff) > 0.10:
        if bright_diff > 0:
            advice.append({
                "category": "🎚️ EQ — Treble/Presence",
                "issue": f"เสียงมืด/อุ่นเกินไป (Brightness: {derived['brightness']:.0%} vs Target: {profile['brightness']:.0%})",
                "fix": f"เพิ่ม Treble/Presence\n   {profile['eq_description'].get('treble','')}\n   {profile['eq_description'].get('high_mid','')}"
            })
        else:
            advice.append({
                "category": "🎚️ EQ — Treble/Presence",
                "issue": f"เสียงสว่าง/แหลมเกินไป (Brightness: {derived['brightness']:.0%} vs Target: {profile['brightness']:.0%})",
                "fix": f"ลด Treble/High-Mid\n   {profile['eq_description'].get('treble','')}\n   {profile['eq_description'].get('high_mid','')}"
            })
    
    # ---- EQ: MIDS ----
    mid_diff = profile["mid_presence"] - derived["mid_presence"]
    if abs(mid_diff) > 0.12:
        if mid_diff > 0:
            advice.append({
                "category": "🎚️ EQ — Middle Frequencies",
                "issue": f"Mids ขาดหายไป (Current: {derived['mid_presence']:.0%} vs Target: {profile['mid_presence']:.0%})",
                "fix": f"เพิ่ม Mids ทั้ง Low-Mid และ Mid range\n   {profile['eq_description'].get('mid','')}\n   {profile['eq_description'].get('low_mid','')}"
            })
        else:
            advice.append({
                "category": "🎚️ EQ — Middle Frequencies",
                "issue": f"Mids มากเกิน/เสียงขุ่น (Current: {derived['mid_presence']:.0%} vs Target: {profile['mid_presence']:.0%})",
                "fix": f"ลด Mids\n   {profile['eq_description'].get('mid','')}\n   {profile['eq_description'].get('low_mid','')}"
            })
    
    # ---- EQ: BASS ----
    bass_diff = profile["bass_presence"] - derived["bass_presence"]
    if abs(bass_diff) > 0.12:
        if bass_diff > 0:
            advice.append({
                "category": "🎚️ EQ — Bass/Low End",
                "issue": f"Bass น้อยเกินไป ขาด body (Current: {derived['bass_presence']:.0%} vs Target: {profile['bass_presence']:.0%})",
                "fix": f"เพิ่ม Bass\n   {profile['eq_description'].get('bass','')}"
            })
        else:
            advice.append({
                "category": "🎚️ EQ — Bass/Low End",
                "issue": f"Bass มากเกิน/เสียงหนาทึบ (Current: {derived['bass_presence']:.0%} vs Target: {profile['bass_presence']:.0%})",
                "fix": f"ลด Bass\n   {profile['eq_description'].get('bass','')}"
            })
    
    # ---- DYNAMIC RANGE / COMPRESSION ----
    dyn_diff = profile["dynamic_range"] - derived["dynamic_range"]
    if abs(dyn_diff) > 0.15:
        if dyn_diff < 0:
            advice.append({
                "category": "📊 Compression / Dynamics",
                "issue": f"เสียงมี Dynamic มากเกิน / ไม่มี Sustain เพียงพอ (Current Dynamic: {derived['dynamic_range']:.0%})",
                "fix": "เพิ่ม Compression หรือ ปรับ Gain ขึ้นให้ amp saturate เป็น natural compressor\n   Sustain: เพิ่มจาก amp saturation ไม่ใช่ compressor pedal"
            })
        else:
            advice.append({
                "category": "📊 Compression / Dynamics",
                "issue": f"เสียงถูก Compress มากเกิน / ขาด Dynamic Range (Current: {derived['dynamic_range']:.0%})",
                "fix": "ลด Compressor หรือ ลด Gain ลงบ้าง ให้มี dynamic ระหว่าง soft-loud picking"
            })
    
    return advice

# ========================================================
# REPORT GENERATOR
# ========================================================

def print_separator(char="=", length=65):
    print(char * length)

def print_header(text):
    print_separator()
    print(f"  {text}")
    print_separator()

def print_section(text):
    print(f"\n{'─'*65}")
    print(f"  📌 {text}")
    print(f"{'─'*65}")

def generate_report(filepath, user_features, rankings):
    """Generate full analysis report"""
    
    print("\n")
    print_header("🎸 GUITAR TONE ANALYZER — รายงานการวิเคราะห์เสียงกีต้าร์")
    
    print(f"\n  ไฟล์  : {os.path.basename(filepath)}")
    
    # ---- USER TONE SUMMARY ----
    print_section("วิเคราะห์เสียงของคุณ")
    
    derived = user_features["derived"]
    spectral = user_features["spectral"]
    bands = user_features["bands"]
    
    def bar(val, width=20):
        filled = int(val * width)
        return "█" * filled + "░" * (width - filled) + f" {val*100:.0f}%"
    
    print(f"\n  Brightness/ความสว่าง   : {bar(derived['brightness'])}")
    print(f"  Saturation/ความ Drive  : {bar(derived['saturation'])}")
    print(f"  Bass Presence          : {bar(derived['bass_presence'])}")
    print(f"  Mid Presence           : {bar(derived['mid_presence'])}")
    print(f"  Treble Presence        : {bar(derived['treble_presence'])}")
    print(f"  Dynamic Range          : {bar(derived['dynamic_range'])}")
    print(f"  Harmonic Richness      : {bar(derived['harmonics_ratio'])}")
    
    print(f"\n  Spectral Centroid (ความสว่างเฉลี่ย): {spectral['centroid_mean']:.0f} Hz")
    print(f"  RMS Energy (ระดับเสียงเฉลี่ย)      : {spectral['rms_mean']:.4f}")
    
    # ---- ARTIST RANKING ----
    print_section("เปรียบเทียบกับศิลปิน — เรียงตาม Similarity")
    
    print(f"\n  {'ลำดับ':<5} {'ศิลปิน':<30} {'Similarity':<15} {'Match Bar'}")
    print(f"  {'─'*5} {'─'*30} {'─'*15} {'─'*20}")
    
    for i, (artist_id, name, sim, dist) in enumerate(rankings):
        bar_sim = "▓" * int(sim/5) + "░" * (20 - int(sim/5))
        marker = " ◄ ใกล้เคียงที่สุด!" if i == 0 else ""
        print(f"  {i+1:<5} {name:<30} {sim:>6.1f}%        {bar_sim}{marker}")
    
    # ---- BEST MATCH ----
    best_id, best_name, best_sim, _ = rankings[0]
    best_profile = ARTIST_PROFILES[best_id]
    
    print_section(f"ศิลปินที่ใกล้เคียงที่สุด: {best_name} ({best_sim:.1f}% match)")
    print(f"\n  วง    : {', '.join(best_profile['bands'])}")
    print(f"  เพลงเด่น: {', '.join(best_profile['signature_songs'][:3])}")
    print(f"\n  Amp   : {best_profile['amp_description']}")
    print(f"  Gain  : {best_profile['gain_stage']}")
    
    # ---- TOP 2 ARTIST ADJUSTMENT ADVICE ----
    for rank_i in range(min(2, len(rankings))):
        target_id, target_name, target_sim, _ = rankings[rank_i]
        
        print_section(f"คำแนะนำการปรับเพื่อให้เสียงเหมือน: {target_name}")
        
        advice_list = generate_adjustment_advice(user_features, target_id)
        profile = ARTIST_PROFILES[target_id]
        
        if not advice_list:
            print(f"\n  ✅ เสียงของคุณใกล้เคียงกับ {target_name} มากแล้ว! ปรับเพียงเล็กน้อย")
        else:
            for idx, item in enumerate(advice_list, 1):
                print(f"\n  [{idx}] {item['category']}")
                print(f"  ⚠️  ปัญหา : {item['issue']}")
                print(f"  ✅ แก้ไข  : {item['fix']}")
        
        # Effects chain
        print(f"\n  🎛️  Effect Chain ของ {target_name}:")
        for fx in profile["effects_chain"]:
            print(f"     → {fx}")
        
        # EQ guide
        print(f"\n  🎚️  EQ Settings เป้าหมาย:")
        for band, desc in profile["eq_description"].items():
            print(f"     • {band.upper():10s}: {desc}")
        
        # Tips
        print(f"\n  💡 เคล็ดลับสำคัญของ {target_name}:")
        for tip in profile["tips"]:
            print(f"     ★ {tip}")
        
        print(f"\n  🎸 Technique: {profile['picking_technique']}")
        print(f"  🎵 Strings  : {profile['strings']}")
    
    # ---- GENERAL TIPS ----
    print_section("คำแนะนำทั่วไปสำหรับการ Shape Tone")
    
    print("""
  📖 หลักการ Tone Shaping พื้นฐาน:
  ┌─────────────────────────────────────────────────────────┐
  │  GAIN   : ต่ำ = clean & dynamic | สูง = sustain & saturate
  │  BASS   : เพิ่ม = warm/full | ลด = tight/cut-through
  │  MID    : เพิ่ม = presence/vocal | ลด = scooped/heavy
  │  TREBLE : เพิ่ม = bright/bite | ลด = dark/warm
  │  PRESENCE: เพิ่ม = definition | RESONANCE: เพิ่ม = low-end
  └─────────────────────────────────────────────────────────┘
  
  🔗 Signal Chain แนะนำ:
  Guitar → Tuner → Wah → Compressor → Overdrive/Fuzz
         → Modulation (Chorus/Phase/Flanger)
         → Amp (Preamp → Power amp)
         → Delay → Reverb → Cabinet/IR
  """)
    
    print_separator()
    print("  🎸 วิเคราะห์โดย Guitar Tone Analyzer")
    print_separator()
    print()

# ========================================================
# MAIN
# ========================================================

def draw_knob(value, size=7):
    """Draw ASCII dial showing knob position 0-10 (7 o'clock to 5 o'clock arc)"""
    # Map 0-10 to angle: 0=7 o'clock(-150°), 10=5 o'clock(+150°)
    # Show as simple arc characters
    fills = int(round(value))
    empties = 10 - fills
    bar = "●" * fills + "○" * empties
    marker = f"[{bar}]  {value}/10"
    return marker


def estimate_user_knobs(user_features):
    """
    Estimate user's current amp knob positions from audio analysis.
    Returns dict of knob_name -> estimated_value (0-10)
    """
    d = user_features["derived"]
    b = user_features["bands"]
    s = user_features["spectral"]

    # Volume: estimate from RMS (normalized to typical guitar recording levels)
    rms_norm = min(1.0, s["rms_mean"] / 0.25)
    volume = round(rms_norm * 10, 1)

    # Bass: from sub_bass + bass band energy relative to total
    bass_val = min(10.0, d["bass_presence"] * 10)

    # Middle: from mid_presence (500-1500 Hz region)
    mid_val = min(10.0, d["mid_presence"] * 10)

    # Treble: from treble_presence + brightness combo
    treble_val = min(10.0, (d["treble_presence"] * 0.6 + d["brightness"] * 0.4) * 10)

    # Presence: high-mid emphasis (2-6kHz)
    presence_band = b.get("presence", 0) + b.get("high_mid", 0) * 0.5
    presence_val = min(10.0, presence_band * 60)

    # Gain: from saturation
    gain_val = min(10.0, d["saturation"] * 10)

    return {
        "volume":   round(volume, 1),
        "bass":     round(bass_val, 1),
        "middle":   round(mid_val, 1),
        "treble":   round(treble_val, 1),
        "presence": round(presence_val, 1),
        "gain":     round(gain_val, 1),
    }


def print_amp_knobs_comparison(user_features, target_artist_id):
    """
    Print amp knob comparison: current (estimated) vs target artist settings
    with adjustment arrows and dB-style advice
    """
    profile = ARTIST_PROFILES[target_artist_id]
    target_knobs = profile.get("amp_knobs", {})
    knob_note = profile.get("amp_knobs_note", "")
    user_knobs = estimate_user_knobs(user_features)

    knob_labels = {
        "volume":   "Volume  ",
        "bass":     "Bass    ",
        "middle":   "Middle  ",
        "treble":   "Treble  ",
        "presence": "Presence",
        "gain":     "Gain    ",
    }

    knob_freq = {
        "volume":   "ระดับเสียงรวม",
        "bass":     "20–300 Hz",
        "middle":   "300 Hz – 2 kHz",
        "treble":   "2–8 kHz",
        "presence": "2–6 kHz (attack/bite)",
        "gain":     "ระดับ distortion/overdrive",
    }

    print(f"\n  Amp    : {profile['amp_description']}")
    if knob_note:
        print(f"  หมายเหตุ: {knob_note}")

    print(f"\n  {'Knob':<12} {'คุณ (ประมาณ)':^26} {'เป้าหมาย':^26} {'ต้องปรับ'}")
    print(f"  {'─'*12} {'─'*26} {'─'*26} {'─'*20}")

    adjustments = []
    for key, label in knob_labels.items():
        user_val  = user_knobs.get(key, 5.0)
        tgt_val   = target_knobs.get(key, 5)
        diff      = tgt_val - user_val

        # draw mini bar for current
        u_filled  = int(round(user_val))
        u_bar     = "█" * u_filled + "░" * (10 - u_filled)
        # draw mini bar for target
        t_filled  = int(round(tgt_val))
        t_bar     = "█" * t_filled + "░" * (10 - t_filled)

        # direction arrow
        if abs(diff) < 0.8:
            arrow = "  ✅ คงเดิม"
        elif diff > 0:
            steps = "+" * min(int(abs(diff)), 5)
            arrow = f"  ▲ เพิ่ม {abs(diff):.1f} {steps}"
            adjustments.append((label.strip(), "เพิ่ม", abs(diff), key))
        else:
            steps = "-" * min(int(abs(diff)), 5)
            arrow = f"  ▼ ลด   {abs(diff):.1f} {steps}"
            adjustments.append((label.strip(), "ลด", abs(diff), key))

        print(f"  {label} [{u_bar}] {user_val:>3.1f}  →  [{t_bar}] {tgt_val:>2}/10{arrow}")

    # Summary of biggest changes needed
    if adjustments:
        adjustments.sort(key=lambda x: x[2], reverse=True)
        print(f"\n  สิ่งที่ต้องปรับมากที่สุด (เรียงลำดับ):")
        for i, (name, direction, amount, key) in enumerate(adjustments[:4], 1):
            freq = knob_freq.get(key, "")
            symbol = "▲" if direction == "เพิ่ม" else "▼"
            print(f"  {i}. {symbol} {direction} {name:<10} {amount:.1f} steps  ({freq})")


def generate_report_targeted(filepath, user_features, rankings, target_id=None):
    """
    Report เดิม แต่ถ้ามี target_id ให้เน้นคำแนะนำศิลปินนั้นก่อน
    (ยังแสดง ranking ทุกคนให้ดูด้วย)
    """
    print("\n")
    print_header("🎸 GUITAR TONE ANALYZER — รายงานการวิเคราะห์เสียงกีต้าร์")
    print(f"\n  ไฟล์  : {os.path.basename(filepath)}")

    # ---- USER TONE BARS ----
    print_section("วิเคราะห์เสียงของคุณ")
    derived = user_features["derived"]
    spectral = user_features["spectral"]

    def bar(val, width=20):
        filled = int(val * width)
        return "█" * filled + "░" * (width - filled) + f" {val*100:.0f}%"

    print(f"\n  Brightness/ความสว่าง   : {bar(derived['brightness'])}")
    print(f"  Saturation/ความ Drive  : {bar(derived['saturation'])}")
    print(f"  Bass Presence          : {bar(derived['bass_presence'])}")
    print(f"  Mid Presence           : {bar(derived['mid_presence'])}")
    print(f"  Treble Presence        : {bar(derived['treble_presence'])}")
    print(f"  Dynamic Range          : {bar(derived['dynamic_range'])}")
    print(f"  Harmonic Richness      : {bar(derived['harmonics_ratio'])}")
    print(f"\n  Spectral Centroid      : {spectral['centroid_mean']:.0f} Hz")
    print(f"  RMS Energy             : {spectral['rms_mean']:.4f}")

    # ---- RANKING ----
    print_section("เปรียบเทียบกับศิลปินทั้งหมด")
    print(f"\n  {'#':<4} {'ศิลปิน':<32} {'Similarity':<12} {'Bar'}")
    print(f"  {'─'*4} {'─'*32} {'─'*12} {'─'*20}")
    for i, (aid, name, sim, _) in enumerate(rankings):
        bar_s = "▓" * int(sim / 5) + "░" * (20 - int(sim / 5))
        tag = ""
        if aid == target_id:
            tag = " ◄ เป้าหมาย"
        elif i == 0 and target_id is None:
            tag = " ◄ ใกล้เคียงที่สุด!"
        print(f"  {i+1:<4} {name:<32} {sim:>6.1f}%      {bar_s}{tag}")

    # ---- คำแนะนำ: target ก่อน แล้วค่อย top-match ถ้าต่างกัน ----
    targets_to_show = []
    if target_id:
        targets_to_show.append(target_id)
        # ถ้า auto-best ไม่ใช่ตัวเดียวกัน ให้แสดงเพิ่มเป็นข้อมูล
        best_id = rankings[0][0]
        if best_id != target_id:
            targets_to_show.append(best_id)
    else:
        targets_to_show = [rankings[0][0], rankings[1][0]]

    for rank_i, t_id in enumerate(targets_to_show):
        t_sim = next(sim for aid, _, sim, _ in rankings if aid == t_id)
        t_name = ARTIST_PROFILES[t_id]["name"]
        label = "เป้าหมายของคุณ" if (t_id == target_id and rank_i == 0) else "ใกล้เคียงที่สุดโดยอัตโนมัติ"
        print_section(f"คำแนะนำ → {t_name}  [{label}]  ({t_sim:.1f}% match)")

        profile = ARTIST_PROFILES[t_id]
        print(f"\n  Amp   : {profile['amp_description']}")
        print(f"  Gain  : {profile['gain_stage']}")

        # ---- AMP KNOB COMPARISON ----
        print_section(f"ตั้งค่า Amp Knob เพื่อให้เสียงเหมือน {t_name}")
        print_amp_knobs_comparison(user_features, t_id)

        advice_list = generate_adjustment_advice(user_features, t_id)
        if not advice_list:
            print(f"\n  ✅ เสียงใกล้เคียง {t_name} มากแล้ว! ปรับเพียงเล็กน้อย")
        else:
            for idx, item in enumerate(advice_list, 1):
                print(f"\n  [{idx}] {item['category']}")
                print(f"  ⚠️   {item['issue']}")
                print(f"  ✅  {item['fix']}")

        print(f"\n  🎛️  Effect Chain:")
        for fx in profile["effects_chain"]:
            print(f"     → {fx}")

        print(f"\n  🎚️  EQ เป้าหมาย:")
        for band, desc in profile["eq_description"].items():
            print(f"     • {band.upper():10s}: {desc}")

        print(f"\n  💡 เคล็ดลับ:")
        for tip in profile["tips"]:
            print(f"     ★ {tip}")

        print(f"\n  🎸 Technique : {profile['picking_technique']}")
        print(f"  🎵 Strings   : {profile['strings']}")

    # ---- GENERAL ----
    print_section("หลักการ Tone Shaping ทั่วไป")
    print("""
  ┌─────────────────────────────────────────────────────────┐
  │  GAIN   : ต่ำ = clean & dynamic | สูง = sustain & saturate
  │  BASS   : เพิ่ม = warm/full     | ลด = tight/cut-through
  │  MID    : เพิ่ม = presence/vocal | ลด = scooped/heavy
  │  TREBLE : เพิ่ม = bright/bite   | ลด = dark/warm
  └─────────────────────────────────────────────────────────┘

  Signal Chain แนะนำ:
  Guitar → Tuner → Wah → Compressor → OD/Fuzz
         → Modulation → Amp → Delay → Reverb → Cabinet/IR
  """)

    print_separator()
    print("  🎸 วิเคราะห์โดย Guitar Tone Analyzer")
    print_separator()
    print()


def select_target_artist():
    """Interactive menu เลือกศิลปินเป้าหมาย"""
    artist_list = list(ARTIST_PROFILES.items())

    print("\n  ┌─────────────────────────────────────────────────────┐")
    print("  │  เลือกศิลปินที่อยากให้เสียงเหมือน (Target Artist)   │")
    print("  └─────────────────────────────────────────────────────┘")
    print()
    for i, (aid, prof) in enumerate(artist_list, 1):
        songs = ", ".join(prof["signature_songs"][:2])
        print(f"  [{i}] {prof['name']}")
        print(f"       {songs}")
        print()
    print("  [0] ไม่ระบุ — ให้ script เลือกที่ใกล้เคียงที่สุดอัตโนมัติ")
    print()

    while True:
        try:
            raw = input("  เลือกหมายเลข (0–{}) : ".format(len(artist_list))).strip()
            choice = int(raw)
            if choice == 0:
                return None
            if 1 <= choice <= len(artist_list):
                chosen_id, chosen_prof = artist_list[choice - 1]
                print(f"\n  ✅ เลือก: {chosen_prof['name']}")
                return chosen_id
            print(f"  ⚠️  กรุณาใส่ตัวเลข 0–{len(artist_list)}")
        except (ValueError, KeyboardInterrupt):
            print("\n  ยกเลิก — ใช้โหมดอัตโนมัติ")
            return None


def main():
    print("\n" + "="*65)
    print("  🎸 Guitar Tone Analyzer — เปรียบเทียบ Tone กับศิลปิน")
    print("="*65)

    # ---- parse args ----
    args = sys.argv[1:]
    demo_mode = False
    filepath = None
    target_id_arg = None  # --target eddie_van_halen

    i = 0
    while i < len(args):
        if args[i] == "--demo":
            demo_mode = True
        elif args[i] == "--target" and i + 1 < len(args):
            t = args[i + 1].lower().replace(" ", "_").replace("-", "_")
            if t in ARTIST_PROFILES:
                target_id_arg = t
            else:
                print(f"  ⚠️  ไม่พบศิลปิน '{args[i+1]}' — ใช้โหมด interactive")
            i += 1
        elif not args[i].startswith("--"):
            filepath = args[i]
        i += 1

    # ---- ถ้าไม่มี arg ใดเลย แสดง usage ----
    if not demo_mode and filepath is None:
        print("\n  วิธีใช้:")
        print("     python3 guitar_tone_analyzer.py <ไฟล์เสียง>")
        print("     python3 guitar_tone_analyzer.py <ไฟล์เสียง> --target eddie_van_halen")
        print("     python3 guitar_tone_analyzer.py --demo")
        print("\n  รูปแบบที่รองรับ: .wav .mp3 .flac .ogg .aiff .m4a")
        print()
        print("  ศิลปินที่ใส่ใน --target ได้:")
        for aid in ARTIST_PROFILES:
            print(f"     {aid}")
        sys.exit(1)

    # ---- demo mode: สร้างไฟล์สังเคราะห์ ----
    if demo_mode:
        print("\n  🎮 Demo Mode: สร้างเสียงกีต้าร์สังเคราะห์")
        sr = 44100
        duration = 4.0
        t = np.linspace(0, duration, int(sr * duration))
        fundamental = 110.0
        signal = np.sin(2 * np.pi * fundamental * t)
        signal += 0.5 * np.sin(2 * np.pi * fundamental * 2 * t)
        signal += 0.3 * np.sin(2 * np.pi * fundamental * 3 * t)
        for h in range(4, 12):
            signal += (0.1 / h) * np.sin(2 * np.pi * fundamental * h * t)
        signal = np.tanh(signal * 8) * 0.7
        signal += np.random.normal(0, 0.01, len(signal))
        b, a = scipy.signal.butter(4, 200 / (sr / 2), btype='high')
        signal = scipy.signal.filtfilt(b, a, signal)
        signal *= np.exp(-t * 0.3)
        demo_path = "/tmp/demo_guitar.wav"
        sf.write(demo_path, signal.astype(np.float32), sr)
        filepath = demo_path
        print(f"  ✅ สร้างไฟล์: {demo_path}")
    else:
        if not os.path.exists(filepath):
            print(f"\n  ❌ ไม่พบไฟล์: {filepath}")
            sys.exit(1)

    # ---- เลือกศิลปินเป้าหมาย ----
    if target_id_arg:
        target_id = target_id_arg
        print(f"\n  🎯 Target artist: {ARTIST_PROFILES[target_id]['name']} (จาก --target)")
    else:
        target_id = select_target_artist()

    # ---- วิเคราะห์ ----
    try:
        y, sr = load_audio(filepath)
    except Exception as e:
        print(f"\n  ❌ โหลดไฟล์ไม่ได้: {e}")
        sys.exit(1)

    print("\n  🔍 กำลังวิเคราะห์ Spectral Features...")
    spectral = analyze_spectral(y, sr)
    print("  🔍 กำลังวิเคราะห์ Frequency Bands...")
    bands = analyze_frequency_bands(y, sr)
    print("  🔍 กำลังคำนวณ Tone Characteristics...")
    derived = compute_derived_features(spectral, bands)

    user_features = {"spectral": spectral, "bands": bands, "derived": derived}

    print("  🔍 กำลังเปรียบเทียบกับ Artist Database...")
    rankings = rank_artists(user_features)

    generate_report_targeted(filepath, user_features, rankings, target_id=target_id)

if __name__ == "__main__":
    main()
