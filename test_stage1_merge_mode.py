#!/usr/bin/env python3
"""
test_stage1.py — Тестирование Stage 1 (Batear) на WAV файлах
Режим --merge: склеивает все файлы в папке в один непрерывный поток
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

    SAMPLE_RATE = 16000
    FFT_SIZE = 1024
    BIN_HZ = SAMPLE_RATE / FFT_SIZE
    PSD_BINS = FFT_SIZE // 2 + 1
    HOP_MS = 100

    # ============================================================
    # 2. ОБНАРУЖЕНИЕ ГАРМОНИК
    # ============================================================

    HARM_PEAK_MIN_SNR = 4.0
    HARM_MIN_H2 = 0.07
    HARM_MIN_H3 = 0.035
    HARM_BIN_TOL = 5

    # ============================================================
    # 3. ДИАПАЗОН ПОИСКА
    # ============================================================

    F0_MIN_HZ = 180.0
    F0_MAX_HZ = 2400.0

    # ============================================================
    # 4. СГЛАЖИВАНИЕ
    # ============================================================

    EMA_ALPHA = 0.4

    # ============================================================
    # 5. ПОРОГИ ВКЛЮЧЕНИЯ/ВЫКЛЮЧЕНИЯ
    # ============================================================

    CONF_ON = 0.14
    CONF_OFF = 0.07

    # ============================================================
    # 6. ГИСТЕРЕЗИС
    # ============================================================

    SUSTAIN_FRAMES_ON = 2
    SUSTAIN_FRAMES_OFF = 8

    # ============================================================
    # 7. ЧУВСТВИТЕЛЬНОСТЬ К ГРОМКОСТИ
    # ============================================================

    RMS_MIN = 0.0004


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
        if len(frame) != self.cfg.FFT_SIZE:
            raise ValueError(f"Длина должна быть {self.cfg.FFT_SIZE}, получено {len(frame)}")
        
        windowed = frame.astype(np.float32) * self.window
        rms = float(np.sqrt(np.mean(windowed ** 2)))
        fft = np.fft.rfft(windowed, n=self.cfg.FFT_SIZE)
        psd = np.abs(fft) ** 2
        
        return psd, rms
    
    def analyze_harmonics(self, psd: np.ndarray) -> Dict:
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
        result = {
            'state': self.state.value,
            'alarm_active': self.alarm_active,
            'event_type': None,
            'conf_ema': self.conf_ema,
            'sustain_on': self.sustain_on,
            'sustain_off': self.sustain_off
        }
        
        self.frames_total += 1
        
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
            low_conf = min(confidence, 0.15)
            self.conf_ema = self.cfg.EMA_ALPHA * low_conf + (1.0 - self.cfg.EMA_ALPHA) * self.conf_ema
        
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
    
    def process_continuous_stream(self, audio: np.ndarray, file_names: List[str] = None) -> List[Dict]:
        """
        Обрабатывает непрерывный аудиопоток (склеенные файлы).
        Состояние НЕ сбрасывается между файлами.
        
        Args:
            audio: склеенный аудиопоток
            file_names: список имен файлов для отображения
        """
        fft_size = self.cfg.FFT_SIZE
        hop_samples = int(self.cfg.SAMPLE_RATE * self.cfg.HOP_MS / 1000)
        
        results = []
        
        # НЕ сбрасываем состояние!
        
        print(f"\n📊 Обработка непрерывного потока (склеенные файлы)")
        print(f"   fft_size={fft_size}, hop={self.cfg.HOP_MS}ms, hop_samples={hop_samples}")
        print(f"   Всего блоков: {len(audio) // hop_samples}")
        
        # Вычисляем границы файлов в сэмплах
        file_boundaries = []
        if file_names:
            cumulative = 0
            for name in file_names:
                # Загружаем файл, чтобы узнать его длину
                # К сожалению, мы не можем передать длину, так как мы уже склеили аудио
                # Поэтому используем грубую оценку через общую длину
                pass
        
        block_count = 0
        for start in range(0, len(audio) - fft_size + 1, hop_samples):
            frame = audio[start:start + fft_size]
            
            if len(frame) < fft_size:
                pad = fft_size - len(frame)
                frame = np.pad(frame, (0, pad), mode='constant')
            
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
                'file': None,  # будет заполнено позже
            }
            
            results.append(result)
            
            if block_count % 10 == 0:
                print(f"   Блок {block_count}: conf_ema={candidate_score:.4f}, state={self.state.value}, alarm={self.alarm_active}")
        
        return results


# ============================================================
# ЗАГРУЗКА АУДИО
# ============================================================

def load_wav_pcm(file_path: str) -> np.ndarray:
    """Загружает WAV файл как сырой PCM"""
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    
    with wave.open(str(file_path), 'rb') as w:
        params = w.getparams()
        
        if params.nchannels != 1:
            raise ValueError(f"Ожидается моно, получено {params.nchannels} каналов")
        if params.sampwidth != 2:
            raise ValueError(f"Ожидается 16 бит, получено {params.sampwidth * 8} бит")
        if params.framerate != 16000:
            raise ValueError(f"Ожидается 16000 Гц, получено {params.framerate} Гц")
        
        data = w.readframes(w.getnframes())
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    
    return audio.astype(np.float32)


def load_folder_as_stream(folder_path: str) -> Tuple[np.ndarray, List[str]]:
    """
    Загружает все WAV файлы из папки и склеивает в один непрерывный поток.
    Возвращает (аудио, список_имен_файлов)
    """
    folder = Path(folder_path)
    wav_files = sorted(folder.glob("*.wav"))
    
    if not wav_files:
        raise ValueError(f"WAV файлы не найдены в {folder_path}")
    
    print(f"\n📁 Найдено {len(wav_files)} файлов:")
    file_names = []
    for f in wav_files:
        file_names.append(f.name)
        print(f"   - {f.name}")
    
    # Склеиваем все файлы
    combined = []
    total_samples = 0
    file_info = []  # (имя_файла, начальный_сэмпл, конечный_сэмпл)
    start_sample = 0
    
    for wav_file in wav_files:
        audio = load_wav_pcm(str(wav_file))
        combined.append(audio)
        end_sample = start_sample + len(audio)
        file_info.append({
            'name': wav_file.name,
            'start': start_sample,
            'end': end_sample,
            'duration': len(audio) / 16000
        })
        total_samples += len(audio)
        print(f"   + {wav_file.name}: {len(audio)/16000:.2f} сек")
        start_sample = end_sample
    
    combined_audio = np.concatenate(combined)
    print(f"\n📊 Общая длительность: {total_samples/16000:.2f} сек")
    print(f"📊 Всего сэмплов: {total_samples}")
    
    return combined_audio, file_info


def get_file_at_time(file_info: List[Dict], time_ms: int) -> str:
    """Возвращает имя файла по временной метке"""
    sample = int(time_ms * 16000 / 1000)
    for info in file_info:
        if info['start'] <= sample < info['end']:
            return info['name']
    return "unknown"


def print_result(result: Dict, index: int, file_info: List[Dict] = None):
    """Выводит результат одного блока с именем файла"""
    file_name = result.get('file', 'unknown')
    if file_info and result.get('time_ms') is not None:
        file_name = get_file_at_time(file_info, result['time_ms'])
    
    print(f"\n{'─'*50}")
    print(f"📊 БЛОК {result.get('block', index+1)} (t={result.get('time_ms', 0)} мс) 📁 {file_name}")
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


def print_summary(results: List[Dict], file_name: str, file_info: List[Dict] = None):
    """Выводит итоговую статистику по файлу/потоку"""
    print(f"\n{'─'*50}")
    print(f"📊 ИТОГОВАЯ СТАТИСТИКА: {file_name}")
    print(f"{'─'*50}")
    
    if not results:
        print("   ❌ Нет данных")
        return
    
    max_score = max(r.get('candidate_score', 0) for r in results)
    max_conf = max(r.get('confidence', 0) for r in results)
    alarm_count = sum(1 for r in results if r.get('alarm_active', False))
    total_blocks = len(results)
    
    # Находим первый и последний ALARM
    alarm_blocks = [i for i, r in enumerate(results) if r.get('alarm_active', False)]
    
    print(f"   Макс. Candidate Score: {max_score:.4f}")
    print(f"   Макс. Confidence: {max_conf:.4f}")
    print(f"   Блоков с ALARM: {alarm_count}/{total_blocks}")
    
    if alarm_blocks:
        first_alarm = alarm_blocks[0] + 1
        last_alarm = alarm_blocks[-1] + 1
        first_time = results[alarm_blocks[0]].get('time_ms', 0)
        last_time = results[alarm_blocks[-1]].get('time_ms', 0)
        
        first_file = get_file_at_time(file_info, first_time) if file_info else "unknown"
        last_file = get_file_at_time(file_info, last_time) if file_info else "unknown"
        
        print(f"   Первый ALARM: блок {first_alarm} (t={first_time}мс) 📁 {first_file}")
        print(f"   Последний ALARM: блок {last_alarm} (t={last_time}мс) 📁 {last_file}")
        print("\n   🚁 ДРОН ОБНАРУЖЕН!")
    else:
        print("\n   ❌ ДРОН НЕ ОБНАРУЖЕН")


def test_file(detector, file_path: str):
    """Тестирует один файл (сброс состояния)"""
    print(f"\n{'='*60}")
    print(f"📁 {Path(file_path).name}")
    print(f"{'='*60}")
    
    try:
        audio = load_wav_pcm(file_path)
        duration = len(audio) / detector.cfg.SAMPLE_RATE
        print(f"📊 Длительность: {duration:.2f} сек")
        print(f"📊 Сэмплов: {len(audio)}")
        
        detector.reset()
        start_time = time.time()
        results = detector.process_continuous_stream(audio)
        elapsed_ms = (time.time() - start_time) * 1000
        
        if not results:
            print("❌ Нет результатов")
            return
        
        print(f"\n📊 Обработано блоков: {len(results)}")
        print(f"⏱️  Общее время: {elapsed_ms:.2f} мс")
        print(f"⏱️  Среднее на блок: {elapsed_ms/len(results):.2f} мс")
        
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
        
        print_summary(results, Path(file_path).name)
        return results
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_folder_as_stream(detector, folder_path: str):
    """
    Тестирует папку как непрерывный поток (все файлы склеиваются).
    Состояние НЕ сбрасывается между файлами.
    """
    print(f"\n{'='*60}")
    print(f"📁 ПАПКА КАК НЕПРЕРЫВНЫЙ ПОТОК: {Path(folder_path).name}")
    print(f"{'='*60}")
    
    try:
        # Загружаем все файлы как один поток
        audio, file_info = load_folder_as_stream(folder_path)
        
        # Обрабатываем непрерывный поток (состояние сохраняется)
        start_time = time.time()
        results = detector.process_continuous_stream(audio)
        elapsed_ms = (time.time() - start_time) * 1000
        
        if not results:
            print("❌ Нет результатов")
            return
        
        print(f"\n📊 Обработано блоков: {len(results)}")
        print(f"⏱️  Общее время: {elapsed_ms:.2f} мс")
        print(f"⏱️  Среднее на блок: {elapsed_ms/len(results):.2f} мс")
        
        # Показываем только ключевые моменты
        print(f"\n📊 КЛЮЧЕВЫЕ МОМЕНТЫ:")
        
        # Первый ALARM
        alarm_blocks = [i for i, r in enumerate(results) if r.get('alarm_active', False)]
        if alarm_blocks:
            first_alarm = alarm_blocks[0]
            first_time = results[first_alarm]['time_ms']
            first_file = get_file_at_time(file_info, first_time)
            print(f"   🚁 Первый ALARM на блоке {first_alarm + 1} (t={first_time} мс) 📁 {first_file}")
            print(f"   📊 conf_ema={results[first_alarm]['conf_ema']:.4f}")
            
            # Последний ALARM
            last_alarm = alarm_blocks[-1]
            last_time = results[last_alarm]['time_ms']
            last_file = get_file_at_time(file_info, last_time)
            print(f"   🚁 Последний ALARM на блоке {last_alarm + 1} (t={last_time} мс) 📁 {last_file}")
            
            # Всего ALARM
            print(f"   📊 Всего блоков с ALARM: {len(alarm_blocks)}/{len(results)}")
        else:
            print("   ❌ ДРОН НЕ ОБНАРУЖЕН")
        
        # Показываем только важные блоки (каждый 50-й)
        print(f"\n📊 ВЫБОРКА КАЖДОГО 50-го БЛОКА:")
        for i in range(0, len(results), 50):
            r = results[i]
            status = "🚁 ALARM" if r['alarm_active'] else "    "
            file_name = get_file_at_time(file_info, r['time_ms'])
            print(f"   Блок {i+1} (t={r['time_ms']}мс) 📁 {file_name}: conf_ema={r['conf_ema']:.4f} {status}")
        
        print_summary(results, Path(folder_path).name, file_info)
        return results
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description="Тестирование Stage 1 (Batear)")
    parser.add_argument('path', help='Путь к WAV файлу или папке')
    parser.add_argument('--merge', action='store_true', 
                       help='Склеить все WAV из папки в непрерывный поток (как в реальных условиях)')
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
    
    if not path.exists():
        print(f"❌ Путь не существует: {args.path}")
        return
    
    if args.merge and path.is_dir():
        # Режим склейки всех файлов в непрерывный поток
        test_folder_as_stream(detector, str(path))
    elif path.is_file():
        test_file(detector, str(path))
    elif path.is_dir():
        # Обычный режим: каждый файл отдельно
        wav_files = list(path.glob("*.wav"))
        if not wav_files:
            print(f"⚠️ WAV файлы не найдены в {path}")
            return
        
        print(f"\n📁 Найдено {len(wav_files)} WAV файлов")
        print("   (обработка каждого файла отдельно, состояние сбрасывается)")
        print("   Для непрерывного потока используйте --merge")
        
        for wav_file in wav_files:
            test_file(detector, str(wav_file))
            print("\n" + "="*60)
    else:
        print(f"❌ Неизвестный путь: {args.path}")


if __name__ == "__main__":
    main()