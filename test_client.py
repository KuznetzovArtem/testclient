#!/usr/bin/env python3
"""
test_client.py — Тестовый клиент для отправки WAV-файлов на сервер
Отправляет аудио через WebSocket и получает события обнаружения
"""

import asyncio
import json
import argparse
import time
import logging
from pathlib import Path
import wave
import struct
import websockets
from typing import Optional, Dict, Any

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


class DroneTestClient:
    """Тестовый клиент для отправки аудио на сервер"""
    
    def __init__(self, server_url: str = "ws://localhost:8000"):
        self.server_url = server_url
        self.audio_ws = None
        self.detection_ws = None
        self.source_id = f"test-{int(time.time())}"
        self.stream_id = None
        self.detection_results = []
        
    async def connect_audio(self):
        """Подключается к аудио-эндпоинту"""
        url = f"{self.server_url}/ws/v1/audio"
        self.audio_ws = await websockets.connect(url)
        logger.info(f"✅ Подключен к аудио: {url}")
        
        # Отправляем audio.start
        start_msg = {
            "type": "audio.start",
            "request_id": "start-001",
            "source_id": self.source_id,
            "format": {
                "encoding": "pcm_s16le",
                "sample_rate_hz": 16000,
                "channels": 1,
                "sample_width_bits": 16
            },
            "clock": {
                "t0_ms": 0,
                "wall_time_ms": int(time.time() * 1000)
            },
            "client": {
                "name": "test-client",
                "version": "0.1.0"
            }
        }
        await self.audio_ws.send(json.dumps(start_msg))
        
        # Ждем подтверждение
        response = await self.audio_ws.recv()
        data = json.loads(response)
        logger.info(f"📥 {data.get('type')}: stream_id={data.get('stream_id')}")
        self.stream_id = data.get('stream_id')
        return data
        
    async def connect_detections(self):
        """Подключается к детекшн-эндпоинту"""
        url = f"{self.server_url}/ws/v1/detections"
        self.detection_ws = await websockets.connect(url)
        logger.info(f"✅ Подключен к детекшн: {url}")
        
        # Подписываемся на события
        subscribe_msg = {
            "type": "detections.subscribe",
            "request_id": "sub-001",
            "source_id": self.source_id,
            "from_ms": 0,
            "min_probability": 0.5,
            "live": True
        }
        await self.detection_ws.send(json.dumps(subscribe_msg))
        
        # Ждем snapshot
        response = await self.detection_ws.recv()
        data = json.loads(response)
        logger.info(f"📥 {data.get('type')}: items={len(data.get('items', []))}")
        return data
        
    async def listen_detections(self):
        """Слушает события обнаружения"""
        try:
            while self.detection_ws:
                try:
                    message = await asyncio.wait_for(self.detection_ws.recv(), timeout=5.0)
                    data = json.loads(message)
                    msg_type = data.get('type')
                    
                    if msg_type == 'detection.upsert':
                        item = data.get('item', {})
                        status = item.get('status', 'unknown')
                        prob = item.get('probability', 0)
                        duration = item.get('duration_ms', 0)
                        
                        if status == 'active':
                            logger.info(f"🚁 ДРОН ОБНАРУЖЕН! "
                                      f"id={item.get('id')}, "
                                      f"p={prob:.3f}, "
                                      f"duration={duration}ms")
                        elif status == 'closed':
                            logger.info(f"✅ Событие закрыто: "
                                      f"id={item.get('id')}, "
                                      f"p={prob:.3f}, "
                                      f"duration={duration}ms")
                            
                    elif msg_type == 'detection.closed':
                        item = data.get('item', {})
                        logger.info(f"🔚 Событие завершено: "
                                  f"id={item.get('id')}, "
                                  f"p={item.get('probability', 0):.3f}")
                        
                    elif msg_type == 'pong':
                        logger.debug("🔄 Pong получен")
                        
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    break
                    
        except Exception as e:
            logger.error(f"Ошибка в listen_detections: {e}")
            
    async def send_wav(self, wav_path: str, chunk_ms: int = 100):
        """
        Отправляет WAV-файл на сервер чанками
        
        Args:
            wav_path: Путь к WAV-файлу
            chunk_ms: Размер чанка в миллисекундах (по умолчанию 100 мс)
        """
        wav_path = Path(wav_path)
        if not wav_path.exists():
            logger.error(f"❌ Файл не найден: {wav_path}")
            return
            
        # Читаем WAV
        with wave.open(str(wav_path), 'rb') as wav:
            # Проверяем формат
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            framerate = wav.getframerate()
            n_frames = wav.getnframes()
            
            logger.info(f"📁 WAV: {wav_path.name}")
            logger.info(f"   channels={channels}, sample_width={sample_width}, "
                       f"framerate={framerate}, frames={n_frames}")
            
            # Проверяем, что формат подходит
            if channels != 1 or sample_width != 2 or framerate != 16000:
                logger.warning(f"⚠️ Формат не соответствует ожидаемому: "
                             f"ожидается 16 кГц, моно, 16 бит")
                # Продолжаем, но предупреждаем
            
            # Читаем все сэмплы
            raw_data = wav.readframes(n_frames)
            
            # Вычисляем размер чанка в байтах
            bytes_per_second = framerate * channels * sample_width
            chunk_bytes = int(bytes_per_second * chunk_ms / 1000)
            
            # Отправляем чанками
            total_chunks = (len(raw_data) + chunk_bytes - 1) // chunk_bytes
            logger.info(f"📤 Отправка {total_chunks} чанков по {chunk_ms} мс...")
            
            start_time = time.time()
            
            for i in range(0, len(raw_data), chunk_bytes):
                chunk = raw_data[i:i + chunk_bytes]
                await self.audio_ws.send(chunk)
                
                # Пауза для имитации реального потока
                await asyncio.sleep(chunk_ms / 1000)
                
                if (i // chunk_bytes) % 10 == 0:
                    progress = (i / len(raw_data)) * 100
                    logger.info(f"   Прогресс: {progress:.1f}% "
                              f"({i//chunk_bytes}/{total_chunks} чанков)")
            
            elapsed = time.time() - start_time
            logger.info(f"✅ Отправка завершена за {elapsed:.2f}с")
            
            # Даем время на обработку
            await asyncio.sleep(2.0)
            
            # Отправляем audio.stop
            stop_msg = {
                "type": "audio.stop",
                "request_id": "stop-001",
                "source_id": self.source_id,
                "stream_id": self.stream_id,
                "reason": "test_complete"
            }
            await self.audio_ws.send(json.dumps(stop_msg))
            
            # Ждем ответ
            try:
                response = await asyncio.wait_for(self.audio_ws.recv(), timeout=2.0)
                data = json.loads(response)
                logger.info(f"📥 {data.get('type')}: windows={data.get('processed_windows', 0)}")
            except asyncio.TimeoutError:
                logger.warning("⚠️ Таймаут ожидания audio.stopped")
            
            # Ждем немного для получения результатов
            await asyncio.sleep(3.0)
            
    async def run_test(self, wav_paths: list):
        """
        Запускает тест с одним или несколькими WAV-файлами
        """
        try:
            # Подключаемся
            await self.connect_audio()
            await self.connect_detections()
            
            # Запускаем слушатель событий
            listener_task = asyncio.create_task(self.listen_detections())
            
            # Отправляем файлы
            for wav_path in wav_paths:
                logger.info(f"\n{'='*60}")
                logger.info(f"📁 Обработка: {Path(wav_path).name}")
                logger.info(f"{'='*60}")
                
                # Небольшая пауза между файлами
                await asyncio.sleep(1.0)
                await self.send_wav(wav_path)
                
            # Ждем завершения обработки
            await asyncio.sleep(5.0)
            
            # Завершаем
            if self.audio_ws:
                await self.audio_ws.close()
            if self.detection_ws:
                await self.detection_ws.close()
                
            listener_task.cancel()
            
        except Exception as e:
            logger.error(f"❌ Ошибка: {e}", exc_info=True)
            
    async def close(self):
        """Закрывает соединения"""
        if self.audio_ws:
            await self.audio_ws.close()
        if self.detection_ws:
            await self.detection_ws.close()


async def main():
    """Точка входа"""
    parser = argparse.ArgumentParser(
        description="Тестовый клиент для отправки WAV на сервер детекции дронов"
    )
    parser.add_argument(
        'files',
        nargs='+',
        help='Путь к WAV-файлу(ам)'
    )
    parser.add_argument(
        '--server',
        default='ws://localhost:8000',
        help='URL сервера (по умолчанию: ws://localhost:8000)'
    )
    parser.add_argument(
        '--chunk-ms',
        type=int,
        default=100,
        help='Размер чанка в мс (по умолчанию: 100)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Включить debug логирование'
    )
    
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Проверяем файлы
    for file_path in args.files:
        if not Path(file_path).exists():
            logger.error(f"❌ Файл не найден: {file_path}")
            return
    
    # Запускаем клиент
    client = DroneTestClient(args.server)
    
    try:
        await client.run_test(args.files)
    except KeyboardInterrupt:
        logger.info("⏹️ Прервано пользователем")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())