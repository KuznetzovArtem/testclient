"""
compare_pytorch_onnx.py — Сравнение PyTorch и ONNX моделей на одном файле
ОБЕ модели используют librosa для Mel-спектрограммы
"""

import torch
import torch.nn as nn
import soundfile as sf
import numpy as np
import onnxruntime as ort
import os
import librosa

# -------------------- АРХИТЕКТУРА МОДЕЛИ --------------------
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

# -------------------- ЗАГРУЗКА МОДЕЛЕЙ --------------------
def load_pytorch_model(model_path):
    model = DroneDetector()
    state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    return model

def load_onnx_model(model_path):
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    return session

# -------------------- ОБРАБОТКА АУДИО (через librosa) --------------------
def process_audio_librosa(file_path, target_sr=16000, duration=1.0):
    """Загружает аудио через librosa и приводит к нужному формату"""
    audio, sr = librosa.load(file_path, sr=target_sr, mono=True, duration=duration)
    
    n_samples = int(target_sr * duration)
    if len(audio) < n_samples:
        pad = n_samples - len(audio)
        audio = np.pad(audio, (0, pad), mode='constant')
    else:
        audio = audio[:n_samples]
    
    return audio.astype(np.float32)

def audio_to_mel_librosa(audio, sr=16000, n_fft=512, hop_length=256, n_mels=128):
    """Mel-спектрограмма через librosa (как в обучении)"""
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
        fmin=0.0,
        fmax=sr / 2
    )
    
    log_mel = np.log(mel_spec + 1e-9)
    mean = np.mean(log_mel)
    std = np.std(log_mel) + 1e-9
    log_mel = (log_mel - mean) / std
    
    return log_mel.astype(np.float32)

# -------------------- ОСНОВНАЯ ФУНКЦИЯ --------------------
def main():
    file_path = "./yes_drone/B_S2_D1_067-bebop_001_.wav"
    pth_path = "model/drone_model_best_accuracy.pth"
    onnx_path = "model/drone_model.onnx"
    
    if not os.path.exists(file_path):
        print(f"❌ Файл не найден: {file_path}")
        return
    
    print("="*60)
    print("🔬 СРАВНЕНИЕ PyTorch VS ONNX (librosa)")
    print("="*60)
    
    # 1. Загружаем модели
    print("\n📦 Загрузка моделей...")
    pytorch_model = load_pytorch_model(pth_path)
    print(f"   ✅ PyTorch модель загружена")
    
    onnx_session = load_onnx_model(onnx_path)
    print(f"   ✅ ONNX модель загружена")
    
    # 2. Загружаем и обрабатываем аудио
    print(f"\n📁 Загрузка файла: {file_path}")
    audio = process_audio_librosa(file_path)
    print(f"   Форма аудио: {audio.shape}")
    
    # 3. Получаем Mel-спектрограмму через librosa (ОДИНАКОВУЮ для обеих моделей)
    log_mel = audio_to_mel_librosa(audio)  # (128, 63)
    print(f"   Mel размер: {log_mel.shape}")
    
    # 4. PyTorch инференс
    print("\n🔄 PyTorch инференс...")
    log_mel_torch = torch.from_numpy(log_mel).float().unsqueeze(0)  # (1, 128, 63)
    log_mel_torch = log_mel_torch.unsqueeze(0)  # (1, 1, 128, 63)
    print(f"   Вход PyTorch: {log_mel_torch.shape}")
    
    with torch.no_grad():
        torch_output = pytorch_model(log_mel_torch).item()
        torch_prob = torch.sigmoid(torch.tensor(torch_output)).item()
    print(f"   PyTorch logit: {torch_output:.4f}")
    print(f"   PyTorch вероятность: {torch_prob:.4f} ({torch_prob*100:.2f}%)")
    
    # 5. ONNX инференс (тот же вход)
    print("\n🔄 ONNX инференс...")
    log_mel_np = log_mel  # уже numpy (128, 63)
    log_mel_np = np.expand_dims(log_mel_np, axis=0)  # (1, 128, 63)
    log_mel_np = np.expand_dims(log_mel_np, axis=0)  # (1, 1, 128, 63)
    print(f"   Вход ONNX: {log_mel_np.shape}")
    
    onnx_output = onnx_session.run(['output'], {'input': log_mel_np.astype(np.float32)})[0][0][0]
    onnx_prob = 1.0 / (1.0 + np.exp(-onnx_output))
    print(f"   ONNX logit: {onnx_output:.4f}")
    print(f"   ONNX вероятность: {onnx_prob:.4f} ({onnx_prob*100:.2f}%)")
    
    # 6. Сравнение
    print("\n" + "="*60)
    print("📊 СРАВНЕНИЕ")
    print("="*60)
    
    diff = abs(torch_prob - onnx_prob)
    print(f"PyTorch: {torch_prob:.4f} ({torch_prob*100:.2f}%)")
    print(f"ONNX:    {onnx_prob:.4f} ({onnx_prob*100:.2f}%)")
    print(f"Разница: {diff:.4f}")
    
    if diff < 0.01:
        print("\n✅ Модели ДАЮТ ОДИНАКОВЫЙ РЕЗУЛЬТАТ!")
    else:
        print("\n❌ Модели ДАЮТ РАЗНЫЙ РЕЗУЛЬТАТ!")
        print("   Проблема в конвертации ONNX")
        
        print(f"\n📊 Статистика Mel:")
        print(f"   mean: {log_mel.mean():.4f}, std: {log_mel.std():.4f}")

if __name__ == "__main__":
    main()