"""
Anti-Tilt System - Современная версия без моделей
Система предотвращения тильта через анализ характеристик голоса
Работает без интернета и без установки моделей!
"""

from __future__ import annotations

import sys
import os
import random
import threading
import time
from typing import Optional, Tuple
from collections import deque

try:
    import numpy as np
except ImportError:
    print("⚠️  numpy не установлен. Установите: pip install numpy")
    sys.exit(1)

try:
    import pyaudio
except ImportError:
    print("⚠️  pyaudio не установлен. Установите: pip install pyaudio")
    sys.exit(1)

try:
    import pyautogui
except ImportError:
    print("⚠️  pyautogui не установлен. Установите: pip install pyautogui")
    sys.exit(1)

try:
    import pygame
except ImportError:
    print("⚠️  pygame не установлен. Установите: pip install pygame")
    sys.exit(1)

try:
    import pyttsx3
except ImportError:
    print("⚠️  pyttsx3 не установлен. Установите: pip install pyttsx3")
    sys.exit(1)

# Проверка версии Python
if sys.version_info < (3, 8):
    print("❌ Требуется Python 3.8 или выше!")
    sys.exit(1)

# Настройки аудио
CHUNK = 2048
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100  # Стандартная частота дискретизации
RECORD_SECONDS = 3  # Длительность записи для анализа (увеличено для лучшего распознавания)
THRESHOLD_LEVEL = 3  # Количество обнаружений перед активацией

# Настройки громкости и счётчика
BACKGROUND_SOUND_VOLUME = 0.1  # Громкость фонового звука (0.0-1.0, 0.1 = 10%)
COUNTER_DECREMENT_RATE = 1  # Скорость уменьшения счётчика при нормальной речи (1 = уменьшается на 1, 0 = не уменьшается)

# Пороги для определения негативных эмоций
DEFAULT_MIN_VOLUME_FOR_ANALYSIS = 0.08  # Минимальная громкость для анализа (фильтр тишины)
VOLUME_THRESHOLD = 0.25  # Порог громкости для определения злости (0.0-1.0)
PITCH_THRESHOLD = 400  # Порог частоты основного тона (Hz) - высокий тон = злость
VOLATILITY_THRESHOLD = 0.15  # Порог волатильности (изменчивости) голоса
HIGH_FREQ_THRESHOLD = 0.5  # Порог высокочастотных компонентов (только для речи с достаточной громкостью)

# Список матерных и негативных слов (для будущего использования с распознаванием речи)
# В текущей версии не используется, так как программа анализирует только характеристики голоса
NEGATIVE_WORDS = [
    'блять', 'блядь', 'бля', 'ебал', 'ебать', 'ебаный', 'ебанутый',
    'хуй', 'хуйня', 'хуевый', 'пизда', 'пиздец',
    'сука', 'суки', 'блядина', 'еблан', 'мудак', 'мудаки',
    'долбоеб', 'долбоёб', 'заебись', 'заебал', 'уебан',
    'говно', 'гавно', 'дерьмо', 'дерьмовый', 'шлюха',
    'идиот', 'идиоты', 'тупой', 'тупая', 'тупые',
    'ненавижу', 'ненависть', 'бесит', 'бесишь', 'бесят',
    'заткнись', 'заткни', 'заткнитесь', 'заткнуться',
    'убить', 'убью', 'убил', 'убила', 'убил бы',
    'ненавижу', 'ненавижу тебя', 'ненавижу игру',
    'бомбит', 'бомбило', 'бомбит меня', 'я бомблю'
]

# Успокаивающие фразы для TTS
CALMING_PHRASES = [
    "Дыши глубже. Всё будет хорошо.",
    "Расслабься. Это всего лишь игра.",
    "Спокойствие. Ты справишься.",
    "Сделай глубокий вдох. Всё под контролем.",
    "Не переживай. Завтра будет новый день.",
    "Успокойся. Всё в порядке.",
    "Дыши. Всё пройдёт.",
    "Расслабься и подумай о чём-то приятном."
]


class VoiceAnalyzer:
    """Анализатор характеристик голоса для определения эмоций"""
    
    @staticmethod
    def calculate_rms(audio_data: np.ndarray) -> float:
        """Вычисляет RMS (Root Mean Square) - показатель громкости"""
        return float(np.sqrt(np.mean(audio_data**2)))
    
    @staticmethod
    def calculate_pitch(audio_data: np.ndarray, sample_rate: int, min_rms: float = 0.05) -> float:
        """Вычисляет частоту основного тона (pitch) через автокорреляцию"""
        # Проверяем минимальную громкость - если слишком тихо, не анализируем
        rms = VoiceAnalyzer.calculate_rms(audio_data)
        if rms < min_rms:
            return 0.0
        
        # Нормализуем данные
        audio_data = audio_data.astype(np.float32)
        max_val = np.max(np.abs(audio_data))
        if max_val == 0:
            return 0.0
        audio_data = audio_data / max_val
        
        # Автокорреляция для поиска периода
        autocorr = np.correlate(audio_data, audio_data, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # Ищем первый пик после начала (игнорируем пик в начале)
        min_period = int(sample_rate / 800)  # Минимальная частота ~800 Hz
        max_period = int(sample_rate / 80)   # Максимальная частота ~80 Hz
        
        if len(autocorr) < max_period:
            return 0.0
        
        # Ищем максимум в диапазоне человеческого голоса
        search_range = autocorr[min_period:max_period]
        if len(search_range) == 0:
            return 0.0
        
        # Проверяем, что пик достаточно выражен (не шум)
        max_corr = np.max(search_range)
        if max_corr < 0.3:  # Слишком слабый сигнал
            return 0.0
        
        peak_index = np.argmax(search_range) + min_period
        
        if peak_index > 0:
            pitch = sample_rate / peak_index
            # Проверяем разумность значения (человеческий голос: 80-500 Hz обычно)
            if 80 <= pitch <= 800:
                return float(pitch)
        return 0.0
    
    @staticmethod
    def calculate_volatility(audio_data: np.ndarray, window_size: int = 100) -> float:
        """Вычисляет волатильность (изменчивость) сигнала"""
        if len(audio_data) < window_size * 2:
            return 0.0
        
        # Разбиваем на окна и вычисляем RMS для каждого
        windows = []
        for i in range(0, len(audio_data) - window_size, window_size):
            window = audio_data[i:i + window_size]
            windows.append(VoiceAnalyzer.calculate_rms(window))
        
        if len(windows) < 2:
            return 0.0
        
        # Вычисляем стандартное отклонение
        windows_array = np.array(windows)
        volatility = float(np.std(windows_array))
        return volatility
    
    @staticmethod
    def calculate_high_freq_ratio(audio_data: np.ndarray, sample_rate: int) -> float:
        """Вычисляет отношение высокочастотных компонентов (злость = больше высоких частот)"""
        # FFT для анализа частот
        fft = np.fft.rfft(audio_data)
        magnitude = np.abs(fft)
        frequencies = np.fft.rfftfreq(len(audio_data), 1/sample_rate)
        
        # Разделяем на низкие и высокие частоты
        # Низкие: 0-1000 Hz, Высокие: 1000+ Hz
        low_freq_mask = frequencies < 1000
        high_freq_mask = frequencies >= 1000
        
        low_freq_energy = np.sum(magnitude[low_freq_mask])
        high_freq_energy = np.sum(magnitude[high_freq_mask])
        
        total_energy = low_freq_energy + high_freq_energy
        if total_energy == 0:
            return 0.0
        
        ratio = high_freq_energy / total_energy
        return float(ratio)
    
    @staticmethod
    def analyze_emotion(audio_data: np.ndarray, sample_rate: int, min_volume: float = DEFAULT_MIN_VOLUME_FOR_ANALYSIS) -> Tuple[bool, dict]:
        """
        Анализирует аудио и определяет наличие негативных эмоций
        
        Returns:
            (is_negative, metrics_dict)
        """
        # Нормализуем данные
        audio_normalized = audio_data.astype(np.float32)
        max_val = np.max(np.abs(audio_normalized))
        if max_val > 0:
            audio_normalized = audio_normalized / max_val
        
        # Вычисляем базовую громкость
        rms = VoiceAnalyzer.calculate_rms(audio_normalized)
        
        # Если слишком тихо - это тишина, не анализируем
        if rms < min_volume:
            return False, {
                'rms': rms,
                'pitch': 0.0,
                'volatility': 0.0,
                'high_freq_ratio': 0.0,
                'is_silence': True
            }
        
        # Вычисляем остальные метрики только если есть звук
        pitch = VoiceAnalyzer.calculate_pitch(audio_normalized, sample_rate, min_rms=min_volume)
        volatility = VoiceAnalyzer.calculate_volatility(audio_normalized)
        high_freq_ratio = VoiceAnalyzer.calculate_high_freq_ratio(audio_normalized, sample_rate)
        
        metrics = {
            'rms': rms,
            'pitch': pitch,
            'volatility': volatility,
            'high_freq_ratio': high_freq_ratio,
            'is_silence': False
        }
        
        # Определяем признаки негативных эмоций
        score = 0
        
        # Высокая громкость (только если действительно громко)
        if rms > VOLUME_THRESHOLD:
            score += 1
        
        # Высокий тон (злость/фрустрация) - только если pitch определён корректно
        if pitch > PITCH_THRESHOLD and pitch > 0:
            score += 1
        
        # Высокая волатильность (нестабильный голос) - только при достаточной громкости
        if volatility > VOLATILITY_THRESHOLD and rms > min_volume * 1.5:
            score += 1
        
        # Много высокочастотных компонентов - только при достаточной громкости
        # (в тишине шум микрофона может давать высокие частоты)
        if high_freq_ratio > HIGH_FREQ_THRESHOLD and rms > min_volume * 2:
            score += 1
        
        # Если 3+ признака обнаружены, считаем это негативной эмоцией
        # (повысили порог с 2 до 3 для уменьшения ложных срабатываний)
        is_negative = score >= 3
        
        return is_negative, metrics


class AntiTilt:
    """Основной класс системы Anti-Tilt"""
    
    def __init__(self) -> None:
        """Инициализация системы"""
        self.running: bool = True
        self.detection_count: int = 0
        self.activated: bool = False
        self.audio: Optional[pyaudio.PyAudio] = None
        self.tts_engine: Optional[object] = None
        self.baseline_noise_level: float = 0.0
        self.min_volume_for_analysis: float = DEFAULT_MIN_VOLUME_FOR_ANALYSIS
        self.metrics_history: deque = deque(maxlen=10)  # История метрик для калибровки
        
        # Опциональная поддержка vosk для распознавания речи
        self.vosk_model: Optional[object] = None
        self.vosk_recognizer: Optional[object] = None
        self.speech_recognition_enabled: bool = False
        self.last_recognized_text: str = ""  # Для отслеживания дубликатов
        
        try:
            self.audio = pyaudio.PyAudio()
        except Exception as e:
            print(f"❌ Ошибка инициализации аудио: {e}")
            sys.exit(1)
        
        # Инициализация TTS
        self.init_tts()
        
        # Инициализация pygame для звуков
        pygame.mixer.init()
        
        # Отключение fail-safe для pyautogui
        pyautogui.FAILSAFE = False
        
        # Калибровка базового уровня шума
        self.calibrate_noise_level()
        
        # Попытка инициализировать vosk для распознавания речи (опционально)
        self.init_vosk()
        
        if self.speech_recognition_enabled:
            print("✅ Система инициализирована с распознаванием речи!")
            print("📊 Используется: анализ характеристик голоса + распознавание слов\n")
        else:
            print("✅ Система инициализирована без моделей!")
            print("📊 Используется анализ характеристик голоса (громкость, тон, частота)")
            print("💡 Для распознавания слов установите vosk: pip install vosk\n")
    
    def init_vosk(self) -> None:
        """Инициализирует vosk для распознавания речи (опционально)"""
        try:
            import vosk
            import json
            
            # Проверяем наличие модели (пробуем более точную модель сначала)
            model_paths = [
                "vosk-model-ru-0.42",  # Более точная модель (1.5 ГБ) - рекомендуется для лучшего качества
                "vosk-model-small-ru-0.22",  # Меньшая модель (40 МБ) - быстрее, но менее точная
            ]
            
            model_path = None
            for path in model_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if not model_path:
                return  # Модель не найдена, работаем без распознавания речи
            
            print(f"🔄 Инициализация модели vosk ({model_path}) для распознавания речи...")
            self.vosk_model = vosk.Model(model_path)
            # Vosk требует 16000 Hz
            self.vosk_recognizer = vosk.KaldiRecognizer(self.vosk_model, 16000)
            self.vosk_recognizer.SetWords(True)
            self.speech_recognition_enabled = True
            print("✅ Распознавание речи активировано!\n")
            
        except ImportError:
            # vosk не установлен - это нормально, работаем без него
            pass
        except Exception as e:
            print(f"⚠️  Ошибка при инициализации vosk: {e}")
            print("   Продолжаю работу без распознавания речи.\n")
    
    def recognize_speech_streaming(self, audio_data_int16: np.ndarray) -> Optional[str]:
        """Потоковое распознавание речи для мгновенного вывода (обрабатывает накопленное аудио)"""
        if not self.vosk_recognizer:
            return None
        
        try:
            # Пересэмплируем для vosk с улучшенным алгоритмом
            audio_44100 = audio_data_int16.astype(np.float32) / 32768.0
            target_samples = max(1, int(len(audio_44100) * 16000 / RATE))
            
            if target_samples == 0:
                return None
            
            # Улучшенное пересэмплирование с антиалиасингом
            source_indices = np.linspace(0, len(audio_44100) - 1, target_samples)
            audio_16000 = np.interp(source_indices, np.arange(len(audio_44100)), audio_44100)
            
            # Применяем более сильное сглаживание для лучшего качества
            if len(audio_16000) > 5:
                # Более широкий фильтр для лучшего качества
                kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
                audio_16000 = np.convolve(audio_16000, kernel, mode='same')
            
            audio_16000_int16 = (np.clip(audio_16000, -1.0, 1.0) * 32768.0).astype(np.int16)
            audio_bytes = audio_16000_int16.tobytes()
            
            # Используем ТОЛЬКО финальные результаты для точности (не частичные)
            if self.vosk_recognizer.AcceptWaveform(audio_bytes):
                import json
                result = json.loads(self.vosk_recognizer.Result())
                text = result.get('text', '').strip()
                
                if text:
                    words = text.split()
                    # Проверяем на дубликаты - если все слова одинаковые, игнорируем
                    if len(words) > 1:
                        unique_words = set(words)
                        if len(unique_words) == 1:
                            # Все слова одинаковые - это дубликат
                            return None
                    
                    # Возвращаем только если текст достаточно длинный и содержит минимум 2 слова
                    if len(words) >= 2 or len(text) >= 8:
                        return text
            
            return None
        except Exception:
            return None
    
    def recognize_speech(self, audio_data_int16: np.ndarray) -> Optional[str]:
        """Распознаёт речь через vosk (если доступен)"""
        if not self.vosk_recognizer:
            return None
        
        try:
            # Vosk требует 16000 Hz, а мы записываем на 44100 Hz
            # Улучшенное пересэмплирование с антиалиасингом
            audio_44100 = audio_data_int16.astype(np.float32) / 32768.0
            
            # Вычисляем целевое количество сэмплов
            target_samples = int(len(audio_44100) * 16000 / RATE)
            
            if target_samples == 0:
                return None
            
            # Улучшенное пересэмплирование с линейной интерполяцией
            # Создаём индексы для пересэмплирования
            source_indices = np.linspace(0, len(audio_44100) - 1, target_samples)
            
            # Линейная интерполяция для более точного пересэмплирования
            audio_16000 = np.interp(source_indices, np.arange(len(audio_44100)), audio_44100)
            
            # Применяем простое сглаживание для уменьшения артефактов
            if len(audio_16000) > 3:
                # Простое скользящее среднее для сглаживания
                kernel = np.array([0.25, 0.5, 0.25])
                audio_16000 = np.convolve(audio_16000, kernel, mode='same')
            
            # Конвертируем обратно в int16 для vosk
            audio_16000_int16 = (np.clip(audio_16000, -1.0, 1.0) * 32768.0).astype(np.int16)
            audio_bytes = audio_16000_int16.tobytes()
            
            # Пробуем получить финальный результат
            if self.vosk_recognizer.AcceptWaveform(audio_bytes):
                import json
                result = json.loads(self.vosk_recognizer.Result())
                text = result.get('text', '')
                if text:
                    return text
            
            # Всегда проверяем частичный результат (он более отзывчивый)
            import json
            partial_result = json.loads(self.vosk_recognizer.PartialResult())
            partial_text = partial_result.get('partial', '')
            
            # Возвращаем частичный результат, если он достаточно длинный
            if partial_text and len(partial_text.strip()) > 0:
                return partial_text
            
            return None
        except Exception as e:
            # Тихая ошибка - просто возвращаем None
            return None
    
    def analyze_speech_for_negative_words(self, text: str) -> bool:
        """Анализирует текст на наличие негативных слов"""
        if not text:
            return False
        
        text_lower = text.lower()
        return any(word in text_lower for word in NEGATIVE_WORDS)
    
    def calibrate_noise_level(self) -> None:
        """Калибрует базовый уровень шума микрофона"""
        print("🔧 Калибровка уровня шума микрофона...")
        print("   Пожалуйста, сохраняйте тишину в течение 3 секунд...")
        
        stream = None
        try:
            stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )
            
            frames = []
            for _ in range(0, int(RATE / CHUNK * 3)):  # 3 секунды калибровки
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)
            
            audio_data = b''.join(frames)
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            audio_normalized = audio_array.astype(np.float32) / 32768.0
            
            # Вычисляем средний уровень шума
            self.baseline_noise_level = VoiceAnalyzer.calculate_rms(audio_normalized)
            
            # Устанавливаем минимальный порог немного выше уровня шума
            self.min_volume_for_analysis = max(0.08, self.baseline_noise_level * 2.5)
            
            print(f"✅ Калибровка завершена. Базовый шум: {self.baseline_noise_level:.4f}")
            print(f"   Минимальный порог анализа: {self.min_volume_for_analysis:.4f}\n")
            
        except Exception as e:
            print(f"⚠️  Ошибка калибровки: {e}")
            print("   Используются стандартные значения.\n")
        finally:
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
    
    def init_tts(self) -> None:
        """Инициализирует TTS движок"""
        try:
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)  # Скорость речи
            self.tts_engine.setProperty('volume', 0.8)  # Громкость
            
            # Пытаемся установить русский голос, если доступен
            voices = self.tts_engine.getProperty('voices')
            for voice in voices:
                if 'russian' in voice.name.lower() or 'ru' in voice.id.lower():
                    self.tts_engine.setProperty('voice', voice.id)
                    break
        except Exception as e:
            print(f"⚠️  Ошибка инициализации TTS: {e}")
            self.tts_engine = None
    
    def get_relaxing_sound_file(self) -> str:
        """Возвращает путь к файлу расслабляющего звука"""
        sound_file = "waterfall.mp3"
        if not os.path.exists(sound_file):
            print(f"💡 Подсказка: поместите файл {sound_file} в папку проекта")
            print("   для воспроизведения расслабляющего звука.")
        return sound_file
    
    def play_relaxing_sound(self, sound_file: str) -> None:
        """Воспроизводит расслабляющий звук"""
        try:
            if os.path.exists(sound_file):
                pygame.mixer.music.load(sound_file)
                pygame.mixer.music.set_volume(BACKGROUND_SOUND_VOLUME)  # Устанавливаем громкость
                pygame.mixer.music.play(-1)  # Зацикливание
            else:
                print(f"⚠️  Файл {sound_file} не найден. Пропускаю воспроизведение звука.")
        except Exception as e:
            print(f"❌ Ошибка при воспроизведении звука: {e}")
    
    def speak_calming_phrase(self) -> None:
        """Произносит успокаивающую фразу"""
        if not self.tts_engine:
            return
        
        phrase = random.choice(CALMING_PHRASES)
        try:
            self.tts_engine.say(phrase)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"❌ Ошибка при синтезе речи: {e}")
    
    def close_game(self) -> None:
        """Закрывает активное окно игры (Alt+F4)"""
        try:
            print("🔄 Закрываю игру...")
            pyautogui.hotkey('alt', 'f4')
            time.sleep(0.5)  # Небольшая задержка для закрытия окна
        except Exception as e:
            print(f"❌ Ошибка при закрытии игры: {e}")
    
    def record_and_analyze(self) -> None:
        """Записывает аудио с микрофона и анализирует эмоции"""
        if not self.audio:
            return
        
        stream = None
        try:
            stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )
            
            frames = []
            all_frames_for_analysis = []  # Для финального анализа голоса
            accumulated_audio = []  # Накопленное аудио для распознавания
            
            # Потоковое распознавание речи (если vosk включен)
            recognized_text = None
            is_negative_words = False
            text_already_printed = False  # Флаг, чтобы не дублировать вывод
            
            # Записываем аудио с потоковой обработкой
            for i in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)
                all_frames_for_analysis.append(data)
                
                # Потоковое распознавание речи (непрерывное накопление и обработка)
                if self.speech_recognition_enabled:
                    accumulated_audio.append(data)
                    
                    # Обрабатываем каждые 6-8 чанков (больше аудио = точнее распознавание)
                    # Но не слишком часто, чтобы не перегружать
                    if len(accumulated_audio) >= 6:
                        # Объединяем накопленное аудио
                        accumulated_bytes = b''.join(accumulated_audio)
                        accumulated_array = np.frombuffer(accumulated_bytes, dtype=np.int16)
                        
                        chunk_text = self.recognize_speech_streaming(accumulated_array)
                        
                        # Обрабатываем только финальные результаты (не частичные)
                        if chunk_text:
                            chunk_text = chunk_text.strip()
                            words = chunk_text.split()
                            
                            # КРИТИЧНО: Проверяем на дубликаты - если все слова одинаковые, игнорируем
                            if len(words) > 1:
                                unique_words = set(words)
                                if len(unique_words) == 1:
                                    # Все слова одинаковые - это дубликат типа "привет привет привет"
                                    # Игнорируем и продолжаем накапливать
                                    pass
                                else:
                                    # Разные слова - проверяем дальше
                                    # Проверяем, что это новый текст или расширение существующего
                                    is_new_text = (not self.last_recognized_text or 
                                                 chunk_text != self.last_recognized_text)
                                    
                                    # Проверяем, что текст расширился (если был предыдущий)
                                    is_extended = (self.last_recognized_text and 
                                                 chunk_text.startswith(self.last_recognized_text) and
                                                 len(chunk_text) > len(self.last_recognized_text) + 3)  # +3 для реального расширения
                                    
                                    # Проверяем, что это не просто повтор предыдущего текста
                                    is_different = (not self.last_recognized_text or 
                                                   chunk_text != self.last_recognized_text)
                                    
                                    if (is_new_text or is_extended) and is_different:
                                        recognized_text = chunk_text
                                        self.last_recognized_text = chunk_text
                                        is_negative_words = self.analyze_speech_for_negative_words(recognized_text)
                                        text_already_printed = True
                                        
                                        # Выводим только если содержит минимум 2 разных слова (или негативное)
                                        if len(words) >= 2 or is_negative_words:
                                            if is_negative_words:
                                                print(f"💬 \"{recognized_text}\" ⚠️")
                                            else:
                                                print(f"💬 \"{recognized_text}\"")
                                            
                                            # Очищаем буфер после успешного распознавания
                                            accumulated_audio = []
                                        else:
                                            # Сохраняем для возможного расширения, но не выводим пока
                                            recognized_text = chunk_text
                                            self.last_recognized_text = chunk_text
                            elif len(words) == 1:
                                # Одно слово - сохраняем, но не выводим пока (ждём расширения)
                                if not self.last_recognized_text or chunk_text != self.last_recognized_text:
                                    recognized_text = chunk_text
                                    self.last_recognized_text = chunk_text
            
            # Объединяем все фреймы для финального анализа голоса
            audio_data = b''.join(all_frames_for_analysis)
            audio_array_int16 = np.frombuffer(audio_data, dtype=np.int16)
            
            # Нормализуем в диапазон [-1, 1] для анализа голоса
            audio_array = audio_array_int16.astype(np.float32) / 32768.0
            
            # Анализируем эмоции по характеристикам голоса
            is_negative_voice, metrics = VoiceAnalyzer.analyze_emotion(
                audio_array, RATE, self.min_volume_for_analysis
            )
            
            # Если распознавание не произошло в потоке, пробуем финальное распознавание
            if self.speech_recognition_enabled and not recognized_text and not metrics.get('is_silence', False):
                recognized_text = self.recognize_speech(audio_array_int16)
                if recognized_text and recognized_text != self.last_recognized_text:
                    is_negative_words = self.analyze_speech_for_negative_words(recognized_text)
                    self.last_recognized_text = recognized_text
                    text_already_printed = False  # Нужно будет вывести
            
            # Объединяем результаты: если есть негативные слова ИЛИ признаки в голосе
            is_negative = is_negative_voice or is_negative_words
            
            # Сохраняем метрики в историю
            self.metrics_history.append(metrics)
            
            # Не выводим метрики - только распознанный текст (если не был выведен в потоке)
            if recognized_text and not text_already_printed:
                if is_negative_words:
                    print(f"💬 \"{recognized_text}\" ⚠️")
                else:
                    print(f"💬 \"{recognized_text}\"")
            
            if is_negative:
                reason = []
                if is_negative_voice:
                    reason.append("характеристики голоса")
                if is_negative_words:
                    reason.append("негативные слова")
                
                self.detection_count += 1
                # Выводим только если достигнут порог, чтобы не засорять вывод
                if self.detection_count >= THRESHOLD_LEVEL and not self.activated:
                    print(f"⚠️  Обнаружены признаки негативных эмоций ({', '.join(reason)})! "
                          f"(Счёт: {self.detection_count}/{THRESHOLD_LEVEL})")
                    self.activate_anti_tilt()
            else:
                # Уменьшаем счётчик, если эмоции нормальные (контролируется COUNTER_DECREMENT_RATE)
                if self.detection_count > 0 and COUNTER_DECREMENT_RATE > 0:
                    self.detection_count = max(0, self.detection_count - COUNTER_DECREMENT_RATE)
                    
        except Exception as e:
            print(f"❌ Ошибка при записи/анализе: {e}")
        finally:
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
    
    def activate_anti_tilt(self) -> None:
        """Активирует систему Anti-Tilt"""
        if self.activated:
            return
        
        self.activated = True
        print("\n" + "=" * 50)
        print("🚨 АКТИВАЦИЯ ANTI-TILT СИСТЕМЫ 🚨")
        print("=" * 50)
        
        # Закрываем игру
        self.close_game()
        
        # Воспроизводим расслабляющий звук
        sound_file = self.get_relaxing_sound_file()
        sound_thread = threading.Thread(
            target=self.play_relaxing_sound,
            args=(sound_file,),
            daemon=True
        )
        sound_thread.start()
        
        # Произносим успокаивающие фразы
        for _ in range(3):  # Повторяем несколько раз
            self.speak_calming_phrase()
            time.sleep(2)
        
        # Сбрасываем состояние через некоторое время
        time.sleep(10)
        self.activated = False
        self.detection_count = 0
        pygame.mixer.music.stop()
        print("✅ Система Anti-Tilt деактивирована. Продолжаю мониторинг...\n")
    
    def run(self) -> None:
        """Основной цикл программы"""
        print("=" * 50)
        print("🎮 ANTI-TILT СИСТЕМА ЗАПУЩЕНА 🎮")
        print("=" * 50)
        print(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
        print("📊 Анализ характеристик голоса (без моделей, без интернета)")
        print("🎯 Определение: громкость, тон, волатильность, частотный спектр")
        print("При обнаружении признаков негативных эмоций будет активирована система.")
        print("Для остановки нажмите Ctrl+C")
        print("=" * 50 + "\n")
        
        try:
            while self.running:
                if not self.activated:
                    self.record_and_analyze()
                else:
                    time.sleep(1)  # Ждём, пока система активна
                    
        except KeyboardInterrupt:
            print("\n\n🛑 Остановка программы...")
            self.running = False
        finally:
            self.cleanup()
    
    def cleanup(self) -> None:
        """Очистка ресурсов"""
        try:
            if self.audio:
                self.audio.terminate()
            pygame.mixer.quit()
            print("✅ Программа остановлена.")
        except Exception as e:
            print(f"⚠️  Ошибка при очистке ресурсов: {e}")


def main() -> None:
    """Точка входа в программу"""
    try:
        app = AntiTilt()
        app.run()
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
