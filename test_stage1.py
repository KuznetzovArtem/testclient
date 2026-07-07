#!/usr/bin/env python3
"""
test_stage1.py — Тестирование Stage 1 (Batear) на WAV файлах
МАКСИМАЛЬНОЕ соответствие оригинальному Batear
Работает с float32 напрямую (без int16)
"""

import numpy as np
import wave
import argparse
from pathlib import Path
import time
import logging
from enum import Enum
from typing import Optional, Dict, Tuple, List

# ============================================================
# НАСТРОЙКА ЛОГИРОВАНИЯ
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# ============================================================
# ВСЯ ЛОГИКА STAGE 1 (ТОЧНАЯ КОПИЯ BATEAR)
# ============================================================

class DroneState(Enum):
    SEARCH = "search"
    CONFIRMING = "confirming"
    ALARM = "alarm"
    CLEARING = "clearing"


class BatearConfig:
    """
    Конфигурация детектора дронов Batear с пояснениями
    """

    # ============================================================
    # 1. АУДИО-ПАРАМЕТРЫ (НЕ МЕНЯТЬ!)
    # ============================================================

    SAMPLE_RATE = 16000      # Частота дискретизации (16 кГц) — с такой частотой алгоритм слушает звук
    FFT_SIZE = 1024          # Размер окна БПФ — сколько точек звука берется для анализа за раз
    BIN_HZ = SAMPLE_RATE / FFT_SIZE  # = 15.625 Гц — шаг между частотами (на сколько Гц "разбивается" звук)
    PSD_BINS = FFT_SIZE // 2 + 1     # = 513 — количество частотных "корзин" для анализа
    HOP_MS = 100             # Шаг между анализами (100 мс) — как часто алгоритм "слушает" звук

    # ============================================================
    # 2. ОБНАРУЖЕНИЕ ГАРМОНИК (ЧТО ИЩЕМ В ЗВУКЕ)
    # ============================================================

    HARM_PEAK_MIN_SNR = 4.0  # МИНИМАЛЬНОЕ ОТНОШЕНИЕ СИГНАЛ/ШУМ
                            # Если пик громче шума МЕНЬШЕ чем в 4 раза — игнорируем
                            # ✅ Больше = меньше ложных срабатываний
                            # ✅ Меньше = лучше находим тихие дроны
                            # ⚡ ОРИГИНАЛ BATEAR: 4.0

    HARM_MIN_H2 = 0.07       # МИНИМАЛЬНАЯ ЭНЕРГИЯ 2-Й ГАРМОНИКИ
                            # 2-я гармоника должна быть НЕ МЕНЕЕ 7% от 1-й
                            # ✅ Меньше = находим дроны со слабой 2-й гармоникой
                            # ✅ Больше = отсекаем шумы
                            # ⚡ ОРИГИНАЛ BATEAR: 0.07

    HARM_MIN_H3 = 0.035      # МИНИМАЛЬНАЯ ЭНЕРГИЯ 3-Й ГАРМОНИКИ
                            # 3-я гармоника должна быть НЕ МЕНЕЕ 3.5% от 1-й
                            # (обычно 3-я слабее 2-й, поэтому порог ниже)
                            # ⚡ ОРИГИНАЛ BATEAR: 0.035

    HARM_BIN_TOL = 2         # ДОПУСК ПО ЧАСТОТЕ (±2 бина = ±31 Гц)
                            # Насколько может "плавать" частота гармоники
                            # ✅ Больше = находим дроны с нестабильными оборотами
                            # ✅ Меньше = точнее, но может пропускать
                            # ⚡ ОРИГИНАЛ BATEAR: 2

    # ============================================================
    # 3. ДИАПАЗОН ПОИСКА (ГДЕ ИЩЕМ ОСНОВНУЮ ЧАСТОТУ)
    # ============================================================

    F0_MIN_HZ = 180.0        # НИЖНЯЯ ГРАНИЦА: ищем первую гармонику НЕ НИЖЕ 180 Гц
    F0_MAX_HZ = 2400.0       # ВЕРХНЯЯ ГРАНИЦА: ищем первую гармонику НЕ ВЫШЕ 2400 Гц
                            # ✅ Если ваш дрон гудит на 400 Гц — эти значения подходят
                            # ⚡ ОРИГИНАЛ BATEAR: 180.0 - 2400.0

    # ============================================================
    # 4. СГЛАЖИВАНИЕ (ЧТОБЫ НЕ ДЕРГАЛОСЬ)
    # ============================================================

    # ⚡ ОРИГИНАЛ BATEAR: 0.25
    EMA_ALPHA = 0.4          # КОЭФФИЦИЕНТ СГЛАЖИВАНИЯ (0-1)
                            # 0.4 = сигнал сглаживается на 40%
                            # ✅ Больше (0.7) = быстрее реагируем, но может дергаться
                            # ✅ Меньше (0.2) = медленнее, но стабильнее
                            # ⚠️ ОТЛИЧИЕ ОТ ОРИГИНАЛА: 0.4 (вместо 0.25) — быстрее реакция

    # ============================================================
    # 5. ПОРОГИ ВКЛЮЧЕНИЯ/ВЫКЛЮЧЕНИЯ (САМОЕ ВАЖНОЕ!)
    # ============================================================

    # ⚡ ОРИГИНАЛ BATEAR: CONF_ON = 0.30, CONF_OFF = 0.18
    CONF_ON = 0.14           # ПОРОГ ВКЛЮЧЕНИЯ ТРЕВОГИ
                            # Если "уверенность" > 0.14 — ДРОН ОБНАРУЖЕН!
                            # ✅ Больше = меньше ложных тревог
                            # ✅ Меньше = лучше находим тихие дроны
                            # ⚠️ ОТЛИЧИЕ ОТ ОРИГИНАЛА: 0.14 (вместо 0.30) — для WAV-тестов

    CONF_OFF = 0.07          # ПОРОГ ВЫКЛЮЧЕНИЯ ТРЕВОГИ
                            # Если "уверенность" < 0.07 — дрон пропал
                            # (должен быть МЕНЬШЕ чем CONF_ON, чтобы не дергалось)
                            # ⚠️ ОТЛИЧИЕ ОТ ОРИГИНАЛА: 0.07 (вместо 0.18)

    # ============================================================
    # 6. ГИСТЕРЕЗИС (ЗАЩИТА ОТ ДРЕБЕЗГА)
    # ============================================================

    # ⚡ ОРИГИНАЛ BATEAR: SUSTAIN_FRAMES_ON = 2, SUSTAIN_FRAMES_OFF = 8
    SUSTAIN_FRAMES_ON = 1    # СКОЛЬКО КАДРОВ ПОДРЯД нужно видеть дрон для включения
                            # 1 кадр = 100 мс → мгновенная реакция
                            # ⚡ ОРИГИНАЛ BATEAR: 2

    SUSTAIN_FRAMES_OFF = 4   # СКОЛЬКО КАДРОВ ПОДРЯД нужно НЕ видеть дрон для выключения
                            # 4 кадра = 400 мс → дрон должен пропасть на 0.4 сек
                            # ⚠️ ОТЛИЧИЕ ОТ ОРИГИНАЛА: 4 (вместо 8) — быстрее сбрасываем

    # ============================================================
    # 7. ЧУВСТВИТЕЛЬНОСТЬ К ГРОМКОСТИ
    # ============================================================

    # ⚡ ОРИГИНАЛ BATEAR: 0.0004
    RMS_MIN = 0.0004         # МИНИМАЛЬНАЯ ГРОМКОСТЬ для анализа
                            # Если звук тише этого — игнорируем
                            # ✅ Меньше = находим очень тихие дроны
                            # ✅ Больше = игнорируем тихие шумы
                            # ⚡ ОРИГИНАЛ BATEAR: 0.0004

class BatearStage1Detector:
    """ТОЧНАЯ копия детектора из Batear"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.cfg = BatearConfig()
        
        if config:
            for key, value in config.items():
                if hasattr(self.cfg, key):
                    setattr(self.cfg, key, value)
        
        self.window = self._build_hanning()
        
        # Состояние (как в C)
        self.state = DroneState.SEARCH
        self.conf_ema = 0.0
        self.sustain_on = 0
        self.sustain_off = 0
        self.alarm_active = False
        self.detection_count = 0
        
        self.prev_candidate_score = 0.0
        self.prev_features = None
        
        self.frames_total = 0
        self.candidate_frames = 0
    
    def reset(self):
        """Сброс состояния"""
        self.state = DroneState.SEARCH
        self.conf_ema = 0.0
        self.sustain_on = 0
        self.sustain_off = 0
        self.alarm_active = False
        self.prev_candidate_score = 0.0
        self.frames_total = 0
        self.candidate_frames = 0
        logger.info("Detector reset")
    
    def _build_hanning(self) -> np.ndarray:
        n = self.cfg.FFT_SIZE
        if n == 1:
            return np.array([1.0])
        scale = 2.0 * np.pi / (n - 1)
        window = 0.5 * (1.0 - np.cos(scale * np.arange(n)))
        return window.astype(np.float32)
    
    def _clamp_bin(self, b: int, n_bins: int) -> int:
        if b < 0:
            return 0
        if b >= n_bins:
            return n_bins - 1
        return b
    
    def _local_peak_max(self, psd: np.ndarray, center: int, half_width: int) -> float:
        n_bins = len(psd)
        lo = self._clamp_bin(center - half_width, n_bins)
        hi = self._clamp_bin(center + half_width, n_bins)
        return float(np.max(psd[lo:hi+1]))
    
    def _noise_floor_estimate(self, psd: np.ndarray) -> float:
        if len(psd) < 2:
            return 1e-18
        nf = np.mean(psd[1:])
        return max(float(nf), 1e-18)
    
    def compute_psd_float(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        FFT + PSD для float32 (без масштабирования)
        """
        if len(frame) != self.cfg.FFT_SIZE:
            raise ValueError(f"Длина должна быть {self.cfg.FFT_SIZE}, получено {len(frame)}")
        
        # Применяем окно Ханна
        windowed = frame.astype(np.float32) * self.window
        rms = float(np.sqrt(np.mean(windowed ** 2)))
        fft = np.fft.rfft(windowed, n=self.cfg.FFT_SIZE)
        psd = np.abs(fft) ** 2
        
        return psd, rms
    
    def analyze_harmonics(self, psd: np.ndarray) -> Dict:
        """ТОЧНАЯ копия analyze_harmonics из audio_processor.c"""
        n_bins_half = len(psd)
        noise_floor = self._noise_floor_estimate(psd)
        
        k0 = int(np.ceil(self.cfg.F0_MIN_HZ / self.cfg.BIN_HZ))
        k1 = int(np.floor(self.cfg.F0_MAX_HZ / self.cfg.BIN_HZ))
        k0 = self._clamp_bin(k0, n_bins_half)
        k1 = self._clamp_bin(k1, n_bins_half)
        
        result = {
            'fundamental_bin': 0,
            'fundamental_hz': 0.0,
            'fundamental_pwr': 0.0,
            'harmonic2_pwr': 0.0,
            'harmonic3_pwr': 0.0,
            'h2_ratio': 0.0,
            'h3_ratio': 0.0,
            'noise_floor': noise_floor,
            'snr': 0.0,
            'confidence': 0.0,
            'harm_ok': False,
            'is_drone': False
        }
        
        if k1 <= k0:
            return result
        
        peak_idx = k0 + np.argmax(psd[k0:k1+1])
        peak_pwr = float(psd[peak_idx])
        snr = peak_pwr / noise_floor if noise_floor > 0 else 0
        result['snr'] = snr
        
        if snr < self.cfg.HARM_PEAK_MIN_SNR:
            result['confidence'] = 0.0
            return result
        
        h2_bin = peak_idx * 2
        h3_bin = peak_idx * 3
        
        if h2_bin >= n_bins_half or h3_bin >= n_bins_half:
            result['confidence'] = 0.0
            return result
        
        h2_pwr = self._local_peak_max(psd, h2_bin, self.cfg.HARM_BIN_TOL)
        h3_pwr = self._local_peak_max(psd, h3_bin, self.cfg.HARM_BIN_TOL)
        
        denom = peak_pwr + 1e-18
        h2_ratio = h2_pwr / denom
        h3_ratio = h3_pwr / denom
        
        result['fundamental_bin'] = peak_idx
        result['fundamental_hz'] = float(peak_idx) * self.cfg.BIN_HZ
        result['fundamental_pwr'] = peak_pwr
        result['harmonic2_pwr'] = h2_pwr
        result['harmonic3_pwr'] = h3_pwr
        result['h2_ratio'] = h2_ratio
        result['h3_ratio'] = h3_ratio
        
        h2_ok = h2_ratio >= self.cfg.HARM_MIN_H2
        h3_ok = h3_ratio >= self.cfg.HARM_MIN_H3
        result['harm_ok'] = h2_ok and h3_ok
        
        if not h2_ok or not h3_ok:
            confidence = min(1.0, (snr / 40.0)) * max(
                h2_ratio / self.cfg.HARM_MIN_H2,
                h3_ratio / self.cfg.HARM_MIN_H3
            )
            result['confidence'] = min(confidence, 0.99)
            return result
        
        confidence = min(1.0, (snr / 25.0) * np.sqrt(h2_ratio * h3_ratio))
        result['confidence'] = float(confidence)
        result['is_drone'] = confidence >= 0.3
        
        return result
    
    def update_state(self, rms: float, harm_ok: bool, confidence: float) -> Dict:
        """
        ТОЧНАЯ копия update_state из audio_task.c
        """
        result = {
            'state': self.state.value,
            'alarm_active': self.alarm_active,
            'event_type': None,
            'conf_ema': self.conf_ema,
            'sustain_on': self.sustain_on,
            'sustain_off': self.sustain_off
        }
        
        self.frames_total += 1
        
        # Проверка RMS (как в audio_task.c)
        if rms < self.cfg.RMS_MIN:
            self.conf_ema *= (1.0 - self.cfg.EMA_ALPHA)
            if self.alarm_active:
                self.sustain_off += 1
                if self.sustain_off >= self.cfg.SUSTAIN_FRAMES_OFF:
                    self.alarm_active = False
                    self.state = DroneState.SEARCH
                    result['event_type'] = 'clear'
            else:
                self.sustain_on = 0
            result['state'] = self.state.value
            result['alarm_active'] = self.alarm_active
            return result
        
        if harm_ok:
            self.conf_ema = self.cfg.EMA_ALPHA * confidence + (1.0 - self.cfg.EMA_ALPHA) * self.conf_ema
        else:
            # ТОЧНО как в C: fminf(hr.confidence, 0.15f)
            low_conf = min(confidence, 0.15)
            self.conf_ema = self.cfg.EMA_ALPHA * low_conf + (1.0 - self.cfg.EMA_ALPHA) * self.conf_ema
        
        # Логика состояний (как в audio_task.c)
        if not self.alarm_active:
            if harm_ok and self.conf_ema >= self.cfg.CONF_ON:
                self.sustain_on += 1
                self.sustain_off = 0
                if self.sustain_on >= self.cfg.SUSTAIN_FRAMES_ON:
                    self.alarm_active = True
                    self.detection_count += 1
                    self.state = DroneState.ALARM
                    result['event_type'] = 'alarm'
            else:
                self.sustain_on = 0
                if self.conf_ema > 0.1:
                    self.state = DroneState.CONFIRMING
                else:
                    self.state = DroneState.SEARCH
        else:
            if not harm_ok or self.conf_ema < self.cfg.CONF_OFF:
                self.sustain_off += 1
                self.sustain_on = 0
                if self.sustain_off >= self.cfg.SUSTAIN_FRAMES_OFF:
                    self.alarm_active = False
                    self.state = DroneState.SEARCH
                    result['event_type'] = 'clear'
            else:
                self.sustain_off = 0
                self.state = DroneState.ALARM
        
        result['state'] = self.state.value
        result['alarm_active'] = self.alarm_active
        
        return result
    
    def process_block_float(self, frame: np.ndarray) -> Tuple[float, Dict]:
        """Обрабатывает один блок (1024 сэмпла) из float32"""
        psd, rms = self.compute_psd_float(frame)
        result = self.analyze_harmonics(psd)
        state_info = self.update_state(rms, result['harm_ok'], result['confidence'])
        
        # ============================================================
        # ОТЛАДКА: вывод ключевых параметров
        # ============================================================
        print(f"   📊 f0={result['fundamental_hz']:.1f}Hz, "
              f"snr={result['snr']:.1f}, "
              f"h2={result['h2_ratio']:.4f}, "
              f"h3={result['h3_ratio']:.4f}, "
              f"conf={result['confidence']:.4f}, "
              f"harm_ok={result['harm_ok']}")
        
        features = {
            'rms': rms,
            'rms_db': 20 * np.log10(rms + 1e-10),
            'fundamental_hz': result['fundamental_hz'],
            'fundamental_pwr': result['fundamental_pwr'],
            'snr': result['snr'],
            'h2_ratio': result['h2_ratio'],
            'h3_ratio': result['h3_ratio'],
            'noise_floor': result['noise_floor'],
            'confidence': result['confidence'],
            'conf_ema': self.conf_ema,
            'harm_ok': result['harm_ok'],
            'state': state_info['state'],
            'alarm_active': state_info['alarm_active'],
            'event_type': state_info['event_type'],
            'is_drone': result['is_drone']
        }
        
        candidate_score = self.conf_ema
        
        if candidate_score > 0.1:
            self.candidate_frames += 1
        self.prev_features = features
        self.prev_candidate_score = candidate_score
        
        return candidate_score, features
    
    def process_wav(self, audio: np.ndarray) -> List[Dict]:
        """
        Обрабатывает WAV как непрерывный поток.
        Работает с float32 напрямую.
        """
        fft_size = self.cfg.FFT_SIZE  # 1024
        hop_samples = int(self.cfg.SAMPLE_RATE * self.cfg.HOP_MS / 1000)  # 1600
        
        results = []
        self.reset()
        
        print(f"\n📊 Обработка как непрерывный поток (оригинальный Batear)")
        print(f"   fft_size={fft_size}, hop={self.cfg.HOP_MS}ms, hop_samples={hop_samples}")
        print(f"   Всего блоков: {len(audio) // hop_samples}")
        
        block_count = 0
        for start in range(0, len(audio) - fft_size + 1, hop_samples):
            frame = audio[start:start + fft_size]
            
            if len(frame) < fft_size:
                pad = fft_size - len(frame)
                frame = np.pad(frame, (0, pad), mode='constant')
            
            # ============================================================
            # Работаем с float32 напрямую
            # ============================================================
            candidate_score, features = self.process_block_float(frame)
            block_count += 1
            
            result = {
                'block': block_count,
                'time_ms': int(start * 1000 / self.cfg.SAMPLE_RATE),
                'candidate_score': candidate_score,
                'conf_ema': self.conf_ema,
                'state': self.state.value,
                'alarm_active': self.alarm_active,
                'event_type': features.get('event_type'),
                'rms': features.get('rms', 0),
                'rms_db': features.get('rms_db', 0),
                'fundamental_hz': features.get('fundamental_hz', 0),
                'snr': features.get('snr', 0),
                'h2_ratio': features.get('h2_ratio', 0),
                'h3_ratio': features.get('h3_ratio', 0),
                'harm_ok': features.get('harm_ok', False),
                'confidence': features.get('confidence', 0),
            }
            
            results.append(result)
            
            if block_count % 10 == 0:
                print(f"   Блок {block_count}: conf_ema={candidate_score:.4f}, state={self.state.value}, alarm={self.alarm_active}")
        
        return results


# ============================================================
# ЗАГРУЗКА АУДИО (БЕЗ LIBROSA!)
# ============================================================

def load_wav_pcm(file_path: str) -> np.ndarray:
    """
    Загружает WAV файл как сырой PCM.
    БЕЗ ресемплинга, БЕЗ librosa.
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    
    with wave.open(str(file_path), 'rb') as w:
        params = w.getparams()
        
        # Проверяем формат
        if params.nchannels != 1:
            raise ValueError(f"Ожидается моно, получено {params.nchannels} каналов")
        if params.sampwidth != 2:
            raise ValueError(f"Ожидается 16 бит, получено {params.sampwidth * 8} бит")
        if params.framerate != 16000:
            raise ValueError(f"Ожидается 16000 Гц, получено {params.framerate} Гц")
        
        # Читаем данные как int16 → float32 [-1, 1]
        data = w.readframes(w.getnframes())
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    
    return audio.astype(np.float32)


def print_result(result: Dict, index: int):
    """Выводит результат одного блока"""
    print(f"\n{'─'*50}")
    print(f"📊 БЛОК {result.get('block', index+1)} (t={result.get('time_ms', 0)} мс)")
    print(f"{'─'*50}")
    print(f"   Candidate Score: {result.get('candidate_score', 0):.4f}")
    print(f"   Conf EMA: {result.get('conf_ema', 0):.4f}")
    print(f"   RMS: {result.get('rms', 0):.5f} ({result.get('rms_db', 0):.1f} dB)")
    print(f"   Fundamental: {result.get('fundamental_hz', 0):.1f} Hz")
    print(f"   SNR: {result.get('snr', 0):.1f}")
    print(f"   H2 Ratio: {result.get('h2_ratio', 0):.4f}")
    print(f"   H3 Ratio: {result.get('h3_ratio', 0):.4f}")
    print(f"   Harm OK: {result.get('harm_ok', False)}")
    print(f"   Confidence: {result.get('confidence', 0):.4f}")
    print(f"   State: {result.get('state', 'unknown')}")
    print(f"   Alarm: {result.get('alarm_active', False)}")
    print(f"   Event Type: {result.get('event_type', 'None')}")


def test_file(detector, file_path: str):
    """Тестирует один файл"""
    print(f"\n{'='*60}")
    print(f"📁 {Path(file_path).name}")
    print(f"{'='*60}")
    
    try:
        audio = load_wav_pcm(file_path)
        duration = len(audio) / detector.cfg.SAMPLE_RATE
        print(f"📊 Длительность: {duration:.2f} сек")
        print(f"📊 Сэмплов: {len(audio)}")
        
        start_time = time.time()
        results = detector.process_wav(audio)
        elapsed_ms = (time.time() - start_time) * 1000
        
        if not results:
            print("❌ Нет результатов")
            return
        
        print(f"\n📊 Обработано блоков: {len(results)}")
        print(f"⏱️  Общее время: {elapsed_ms:.2f} мс")
        print(f"⏱️  Среднее на блок: {elapsed_ms/len(results):.2f} мс")
        
        # Выводим результаты (первые 20 и последние 20)
        show_count = min(20, len(results))
        for i in range(show_count):
            print_result(results[i], i)
        
        if len(results) > 40:
            print(f"\n... пропущено {len(results) - 40} блоков ...")
            for i in range(len(results) - show_count, len(results)):
                print_result(results[i], i)
        elif len(results) > show_count:
            for i in range(show_count, len(results)):
                print_result(results[i], i)
        
        # Статистика
        print(f"\n{'─'*50}")
        print("📊 СТАТИСТИКА ПО ФАЙЛУ")
        print(f"{'─'*50}")
        
        max_score = max(r.get('candidate_score', 0) for r in results)
        max_conf = max(r.get('confidence', 0) for r in results)
        alarm_count = sum(1 for r in results if r.get('alarm_active', False))
        
        print(f"   Макс. Candidate Score: {max_score:.4f}")
        print(f"   Макс. Confidence: {max_conf:.4f}")
        print(f"   Блоков с ALARM: {alarm_count}/{len(results)}")
        
        if any(r.get('alarm_active', False) for r in results):
            print("\n   🚁 ДРОН ОБНАРУЖЕН!")
        else:
            print("\n   ❌ ДРОН НЕ ОБНАРУЖЕН")
        
        return results
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description="Тестирование Stage 1 (Batear)")
    parser.add_argument('path', help='Путь к WAV файлу или папке')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("🚁 ТЕСТИРОВАНИЕ STAGE 1 (BATEAR)")
    print("="*60)
    
    detector = BatearStage1Detector()
    print(f"\n✅ Детектор инициализирован")
    print(f"   FFT: {detector.cfg.FFT_SIZE}")
    print(f"   f0_range: [{detector.cfg.F0_MIN_HZ}, {detector.cfg.F0_MAX_HZ}]")
    print(f"   CONF_ON: {detector.cfg.CONF_ON}")
    print(f"   CONF_OFF: {detector.cfg.CONF_OFF}")
    print(f"   HOP_MS: {detector.cfg.HOP_MS}")
    
    path = Path(args.path)
    
    if path.is_file():
        test_file(detector, str(path))
    elif path.is_dir():
        wav_files = list(path.glob("*.wav"))
        if not wav_files:
            print(f"⚠️ WAV файлы не найдены в {path}")
            return
        
        print(f"\n📁 Найдено {len(wav_files)} WAV файлов")
        for wav_file in wav_files:
            test_file(detector, str(wav_file))
            print("\n" + "="*60)
    else:
        print(f"❌ Путь не существует: {args.path}")


if __name__ == "__main__":
    main()