#!/usr/bin/env python3
"""
test_model.py — Тест ONNX модели на одном аудиофайле
Проверяет, распознает ли модель дрон в файле
"""

import numpy as np
import onnxruntime as ort
import wave
import argparse
from pathlib import Path
import librosa
import time
import sys
import os


class DroneModelTester:
    """Тестировщик ONNX модели на аудиофайле"""
    
    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        self.session = None
        self.input_name = None
        self.output_name = None
        
        # ============================================================
        # ИСПРАВЛЕНО: 1 секунда (16000 сэмплов)
        # ============================================================
        self.sample_rate = 16000
        self.duration = 1.0  # ← 1 секунда
        self.n_samples = int(self.sample_rate * self.duration)  # 16000
        self.n_mels = 128
        self.n_fft = 512
        self.hop_length = 256
        
        # Загружаем модель
        self._load_model()
    
    def _load_model(self):
        """Загружает ONNX модель"""
        if not self.model_path.exists():
            print(f"❌ Модель не найдена: {self.model_path}")
            sys.exit(1)
        
        try:
            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=['CPUExecutionProvider']
            )
            
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            
            input_shape = self.session.get_inputs()[0].shape
            print(f"✅ Модель загружена: {self.model_path}")
            print(f"   Вход: {self.input_name} {input_shape}")
            print(f"   Выход: {self.output_name}")
            
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            sys.exit(1)
    
    def load_audio(self, file_path: str) -> np.ndarray:
        """Загружает аудиофайл и приводит к нужному формату"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Файл не найден: {file_path}")
        
        print(f"\n📁 Загрузка файла: {file_path.name}")
        
        try:
            audio, sr = librosa.load(str(file_path), sr=self.sample_rate, mono=True)
        except Exception as e:
            print(f"⚠️ librosa не сработала, пробуем wave: {e}")
            with wave.open(str(file_path), 'rb') as w:
                params = w.getparams()
                if params.nchannels != 1 or params.sampwidth != 2 or params.framerate != 16000:
                    audio, sr = librosa.load(str(file_path), sr=self.sample_rate, mono=True)
                else:
                    data = w.readframes(w.getnframes())
                    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        
        print(f"   Длительность: {len(audio)/sr:.2f} сек")
        print(f"   Сэмплов: {len(audio)}")
        
        # ============================================================
        # ИСПРАВЛЕНО: обрезаем/дополняем до 1 секунды (16000 сэмплов)
        # ============================================================
        if len(audio) > self.n_samples:
            audio = audio[:self.n_samples]
            print(f"   Обрезано до 1 сек")
        elif len(audio) < self.n_samples:
            pad = self.n_samples - len(audio)
            audio = np.pad(audio, (0, pad), mode='constant')
            print(f"   Дополнено до 1 сек")
        
        return audio.astype(np.float32)
    
    def audio_to_mel(self, audio: np.ndarray) -> np.ndarray:
        """Конвертирует аудио в Mel-спектрограмму (через torchaudio)"""
        import torch
        import torchaudio
        
        # Преобразуем в torch tensor
        waveform = torch.from_numpy(audio).float().unsqueeze(0)
        
        # Mel-спектрограмма через torchaudio
        mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )(waveform)
        
        # Логарифмическая шкала
        log_mel = torch.log(mel_spec + 1e-9)
        
        # Нормализация
        mean = log_mel.mean()
        std = log_mel.std() + 1e-9
        log_mel = (log_mel - mean) / std
        
        return log_mel.squeeze().numpy().astype(np.float32)
    
    def _fix_time_frames(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Приводит размерность времени к ожидаемой.
        Для 1 секунды: 63 временных шага.
        """
        # ============================================================
        # ИСПРАВЛЕНО: 63 шага для 1 секунды
        # ============================================================
        expected_time_frames = 63  # 1 секунда → 63 шага
        
        if mel_spec.shape[1] > expected_time_frames:
            mel_spec = mel_spec[:, :expected_time_frames]
            print(f"   Обрезано до {expected_time_frames} шагов")
        elif mel_spec.shape[1] < expected_time_frames:
            pad_width = ((0, 0), (0, expected_time_frames - mel_spec.shape[1]))
            mel_spec = np.pad(mel_spec, pad_width, mode='constant')
            print(f"   Дополнено до {expected_time_frames} шагов")
        
        return mel_spec
    
    def predict(self, audio: np.ndarray) -> dict:
        """Выполняет инференс модели"""
        print("\n🔄 Выполнение инференса...")
        start_time = time.time()
        
        # 1. Конвертируем в Mel-спектрограмму
        mel_spec = self.audio_to_mel(audio)
        print(f"   Mel размер: {mel_spec.shape}")
        
        # 2. Приводим к правильному количеству шагов
        mel_spec = self._fix_time_frames(mel_spec)
        
        # 3. Формируем правильную размерность
        input_data = np.expand_dims(mel_spec, axis=0)
        input_data = np.expand_dims(input_data, axis=0)
        input_data = input_data.astype(np.float32)
        
        print(f"   Вход ONNX: {input_data.shape}")
        
        # 4. Инференс
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_data}
        )
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        result = float(outputs[0][0][0] if outputs[0].ndim > 1 else outputs[0][0])
        probability = 1.0 / (1.0 + np.exp(-result))
        
        return {
            'logit': result,
            'probability': probability,
            'is_drone': probability >= 0.90,
            'inference_ms': elapsed_ms,
            'mel_shape': mel_spec.shape,
            'input_shape': input_data.shape
        }
    
    def print_result(self, result: dict):
        """Выводит результат"""
        print("\n" + "="*60)
        print("📊 РЕЗУЛЬТАТ")
        print("="*60)
        
        print(f"\n📈 Вероятность: {result['probability']:.4f} ({result['probability']*100:.2f}%)")
        print(f"📊 Logit: {result['logit']:.4f}")
        print(f"⏱️  Время инференса: {result['inference_ms']:.2f} мс")
        print(f"📐 Размер Mel: {result['mel_shape']}")
        print(f"📐 Размер входа: {result['input_shape']}")
        
        print("\n" + "="*60)
        if result['is_drone']:
            print("🚁 ВЕРДИКТ: ЭТО ДРОН! (вероятность >= 0.90)")
        else:
            print("❌ ВЕРДИКТ: НЕ ДРОН (вероятность < 0.90)")
            print(f"   (Порог: 0.90, получено: {result['probability']:.4f})")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Тест ONNX модели на аудиофайле")
    parser.add_argument('file', help='Путь к аудиофайлу')
    parser.add_argument(
        '--model',
        default='./model/drone_model.onnx',
        help='Путь к ONNX модели'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.90,
        help='Порог вероятности для детекции'
    )
    
    args = parser.parse_args()
    
    if not Path(args.file).exists():
        print(f"❌ Файл не найден: {args.file}")
        sys.exit(1)
    
    tester = DroneModelTester(args.model)
    
    try:
        audio = tester.load_audio(args.file)
    except Exception as e:
        print(f"❌ Ошибка загрузки аудио: {e}")
        sys.exit(1)
    
    result = tester.predict(audio)
    tester.print_result(result)
    
    sys.exit(0 if result['is_drone'] else 1)


if __name__ == "__main__":
    main()