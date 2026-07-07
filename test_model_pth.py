"""
test_model_pth.py — Тест PyTorch модели (.pth) на аудиофайле
"""

import torch
import torch.nn as nn
import torchaudio
import soundfile as sf
import numpy as np
import os

# -------------------- АРХИТЕКТУРА МОДЕЛИ (ДОЛЖНА СОВПАДАТЬ С train.py) --------------------
class DroneDetector(nn.Module):
    def __init__(self, n_mels=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# -------------------- ЗАГРУЗКА МОДЕЛИ --------------------
def load_model(model_path):
    """Загружает PyTorch модель из .pth файла"""
    print(f"📦 Загрузка модели: {model_path}")
    
    model = DroneDetector()
    
    if not os.path.exists(model_path):
        print(f"❌ Файл не найден: {model_path}")
        return None
    
    state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    
    print(f"✅ Модель загружена")
    
    # Подсчет параметров
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Параметров: {total_params:,}")
    
    return model

# -------------------- ЗАГРУЗКА АУДИО --------------------
def load_audio(file_path, target_sr=16000, duration=1.0):
    """Загружает аудиофайл и приводит к нужному формату"""
    print(f"\n📁 Загрузка файла: {file_path}")
    
    # Загружаем аудио
    waveform, sr = sf.read(file_path)
    
    # Если стерео → моно
    if len(waveform.shape) > 1:
        waveform = waveform.mean(axis=1)
    
    # Преобразуем в torch tensor
    waveform = torch.from_numpy(waveform).float().unsqueeze(0)
    
    # Ресемплинг если нужно
    if sr != target_sr:
        print(f"   Ресемплинг: {sr} → {target_sr} Гц")
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
    
    # Обрезаем или дополняем до 1 секунды
    n_samples = int(target_sr * duration)  # 16000
    if waveform.size(1) < n_samples:
        pad = n_samples - waveform.size(1)
        waveform = torch.nn.functional.pad(waveform, (0, pad))
        print(f"   Дополнено до 1 сек")
    else:
        waveform = waveform[:, :n_samples]
        print(f"   Обрезано до 1 сек")
    
    print(f"   Форма: {waveform.shape}")
    return waveform

# -------------------- ПРЕДСКАЗАНИЕ --------------------
def predict(model, waveform):
    """Выполняет инференс модели"""
    print("\n🔄 Выполнение инференса...")
    
    # 1. Mel-спектрограмма
    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        hop_length=256,
        n_mels=128
    )(waveform)  # (1, 128, time_frames)
    
    # 2. Логарифмическая шкала
    log_mel = torch.log(mel_spec + 1e-9)
    
    # 3. Нормализация
    mean = log_mel.mean(dim=(1, 2), keepdim=True)
    std = log_mel.std(dim=(1, 2), keepdim=True)
    log_mel = (log_mel - mean) / (std + 1e-9)
    
    # 4. Добавляем batch dimension
    log_mel = log_mel.unsqueeze(0)  # (1, 1, 128, 63)
    
    print(f"   Вход модели: {log_mel.shape}")
    
    # 5. Инференс
    with torch.no_grad():
        output = model(log_mel)
        probability = torch.sigmoid(output).item()
    
    return probability

# -------------------- ОСНОВНАЯ ФУНКЦИЯ --------------------
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Тест PyTorch модели на аудиофайле")
    parser.add_argument('file', help='Путь к аудиофайлу')
    parser.add_argument(
        '--model',
        default='./model/drone_model_best_accuracy.pth',
        help='Путь к .pth модели'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.90,
        help='Порог вероятности для детекции'
    )
    
    args = parser.parse_args()
    
    # Проверяем файл
    if not os.path.exists(args.file):
        print(f"❌ Файл не найден: {args.file}")
        return
    
    # Загружаем модель
    model = load_model(args.model)
    if model is None:
        return
    
    # Загружаем аудио
    waveform = load_audio(args.file)
    
    # Предсказание
    probability = predict(model, waveform)
    
    # Вывод результата
    print("\n" + "="*60)
    print("📊 РЕЗУЛЬТАТ")
    print("="*60)
    
    print(f"\n📈 Вероятность: {probability:.4f} ({probability*100:.2f}%)")
    
    print("\n" + "="*60)
    if probability >= args.threshold:
        print("🚁 ВЕРДИКТ: ЭТО ДРОН! (вероятность >= 0.90)")
    else:
        print("❌ ВЕРДИКТ: НЕ ДРОН (вероятность < 0.90)")
        print(f"   (Порог: {args.threshold}, получено: {probability:.4f})")
    print("="*60)

if __name__ == "__main__":
    main()