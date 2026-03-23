""" Base Audio From Mistral Common """
import base64
from dataclasses import dataclass
import io
import logging
import os
import re
from enum import Enum
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING
import hashlib
import numpy as np
import requests
import soundfile as sf
import soxr
from panta_audio_preprocessing.constant import SAMPLING_RATE 
logger = logging.getLogger(__name__)


available_formats = sf.available_formats()
AudioFormat = Enum("AudioFormat", {format_name: format_name for format_name in available_formats})  
EXPECTED_FORMAT_VALUES = [v.value.lower() for v in AudioFormat.__members__.values()]

@dataclass
class SegmentRecord:
    id: str
    name_file: str
    transcription_whisper: str
    transcription_canary: str 
    duration: float
    start_time: float
    score_transcription: float | None = None
    music_detection: bool | None = None


class AudioPanta:
    def __init__(self,
                 audio_array: np.ndarray,
                 sampling_rate: int,
                 format: str,
                 name_file: str,
                 start_time: float,
                 transcription_whisper: str | None,
                 transcription_canary: str | None,
                 score: float | None = None,
                 music_detection: float | None = None
        ) -> None:
        r"""
        Args:
            audio_array: The audio data as a numpy array.
            sampling_rate: The sampling rate of the audio in Hz.
            format: The format of the audio file.
            name_file: The name of the audio file.
            start_time: The start time of the audio in seconds.
            transcription_whisper: The transcription_whisper of the audio.
            transcription_canary: transcription_canary
            score: The score obtained by the transcriber.
        """
        self.audio_array = audio_array
        self.sampling_rate = sampling_rate
        self.format = format
        ### Unforce Sampling rate to constante ###
        if self.sampling_rate != SAMPLING_RATE:
            self.resample(SAMPLING_RATE)
        self.name_file = name_file
        self.start_time = round(start_time, 2) # in seconds
        self.transcription_whisper = transcription_whisper
        self.transcription_canary = transcription_canary
        self.score = score
        name_file_path = Path(name_file)
        self.name = f"{name_file_path.stem}_{self.start_time}_{name_file_path.suffix}"
        self.music_detection = music_detection
        self._check_valid()

    def __repr__(self) -> str:
        return (
            f"Audio - sampling_rate={self.sampling_rate} Hz, "
            f"duration={len(self.audio_array) / self.sampling_rate:.2f}s, "
            f"shape={self.audio_array.shape}"
        )

    def _check_valid(self) -> None:
        assert isinstance(self.audio_array, np.ndarray), type(np.ndarray)
        assert self.audio_array.ndim == 1, f"{self.audio_array.ndim=}"
        assert self.format in EXPECTED_FORMAT_VALUES, f"{self.format=} not in {EXPECTED_FORMAT_VALUES=}"
        assert self.name_file is not None
        assert self.sampling_rate == SAMPLING_RATE

    @property
    def duration(self) -> float:
        r"""Calculate the duration of the audio in seconds.

        Returns:
           The duration of the audio in seconds.
        """
        # in seconds
        duration: float = self.audio_array.shape[0] / self.sampling_rate
        return duration

    @staticmethod
    def from_url(url: str, strict: bool = True) -> "AudioPanta":
        r"""Create an AudioPanta instance from a URL.

        Args:
            url: The URL of the audio file.
            strict: Whether to strictly enforce mono audio.

        Returns:
            An instance of the AudioPanta class.
        """
        try:
            response = requests.get(url)
            response.raise_for_status()
            return AudioPanta.from_bytes(response.content, strict=strict)
        except requests.RequestException as e:  # Something went wrong with the request.
            raise ValueError(f"Failed to download audio from URL: {url}") from e
        except Exception as e:  # Something went wrong with the audio file.
            raise ValueError(f"Failed to create AudioPanta instance from URL: {url} .") from e

    @staticmethod
    def from_base64(audio_base64: str, strict: bool = True) -> "AudioPanta":
        r"""Create an AudioPanta instance from a base64 encoded string.

        Args:
            audio_base64: The base64 encoded audio data.
            strict: Whether to strictly enforce mono audio. Defaults to True.

        Returns:
            An instance of the AudioPanta class.
        """
        if re.match(r"^data:audio/\w+;base64,", audio_base64):  # Remove the prefix if it exists
            audio_base64 = audio_base64.split(",")[1]

        try:
            audio_bytes = base64.b64decode(audio_base64)
        except Exception as e:
            raise ValueError("base64 decoding failed. Please check the input string is a valid base64.") from e

        return AudioPanta.from_bytes(audio_bytes, strict=strict)

    @staticmethod
    def from_file(file: str, strict: bool = False) -> "AudioPanta":
        r"""Create an AudioPanta instance from an audio file.

        Args:
            file: Path to the audio file.
            strict: Whether to strictly enforce mono audio. Defaults to False.

        Returns:
            An instance of the AudioPanta class.
        """
        if isinstance(file, str) and file.startswith("file://"):
            file = file[7:]

        if not Path(file).exists():
            raise FileNotFoundError(f"{file=} does not exist")

        with open(file, "rb") as f:
            audio_bytes = f.read()

        return AudioPanta.from_bytes(audio_bytes, strict=strict, name_file=str(Path(file).absolute()))

    @staticmethod
    def from_bytes(audio_bytes: bytes, strict: bool = True, name_file: str = None) -> "AudioPanta":
        r"""Create an AudioPanta instance from bytes.

        Args:
            audio_bytes: The audio data as bytes.
            strict: Whether to strictly enforce mono audio. Defaults to True.

        Returns:
            An instance of the AudioPanta class.
        """
        # Read the bytes into an audio file.
        with io.BytesIO(audio_bytes) as audio_file:
            with sf.SoundFile(audio_file) as f:
                # Read the entire audio data
                audio_array = f.read(dtype="float32")
                sampling_rate = f.samplerate
                audio_format = f.format

        format_enum = AudioFormat(audio_format)
        format = format_enum.value.lower()

        if audio_array.ndim != 1:
            if strict:
                raise ValueError(f"{audio_array.ndim=}")
            else:
                audio_array = audio_array.mean(axis=1)

        return AudioPanta(
            audio_array=audio_array,
            sampling_rate=sampling_rate,
            format=format,
            name_file=name_file,
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
            )

    def to_base64(self, format: str, prefix: bool = False) -> str:
        r"""Convert the audio data to a base64 encoded string.

        Args:
            format: The format to encode the audio in.
            prefix: Whether to add a data prefix to the base64 encoded string.

        Returns:
            The base64 encoded audio data.
        """
        assert format in EXPECTED_FORMAT_VALUES, f"{format=} not in {EXPECTED_FORMAT_VALUES=}"

        with io.BytesIO() as audio_file:
            sf.write(audio_file, self.audio_array, self.sampling_rate, format=format.upper())
            audio_file.seek(0)
            base64_str = base64.b64encode(audio_file.read()).decode("utf-8")
        if prefix:
            base64_str = f"data:audio/{format.lower()};base64,{base64_str}"
        return base64_str

    @staticmethod
    def from_raw_audio(audio: "RawAudio") -> "AudioPanta":
        r"""Create an AudioPanta instance from a RawAudio object.

        Args:
            audio: The RawAudio object containing audio data.

        Returns:
            An instance of the AudioPanta class.
        """
        if isinstance(audio.data, bytes):
            return AudioPanta.from_bytes(audio.data)
        elif isinstance(audio.data, str):
            return AudioPanta.from_base64(audio.data)
        else:
            raise ValueError(f"Unsupported audio data type: {type(audio.data)}")

    def resample(self, new_sampling_rate: int) -> None:
        r"""Resample audio data to a new sampling rate.

        Args:
            new_sampling_rate: The new sampling rate to resample the audio to.
        """
        if self.sampling_rate == new_sampling_rate:
            return
        self.audio_array = soxr.resample(self.audio_array, self.sampling_rate, new_sampling_rate, quality="HQ")
        self.sampling_rate = new_sampling_rate

    def save(self,  path_to_save: str = None) -> None:
        r"""Save the audio data to a file.

        Args:
            path: The path to save the audio file to.
        """
        if path_to_save is None:
            name_file = self.name
        else:
            name_file = os.path.join(path_to_save) 
        sf.write(str(name_file), self.audio_array, self.sampling_rate, format=self.format.upper())
    
    def build_segment_record(self, path_to_save: str = None) -> SegmentRecord:
        if path_to_save is None:
            name_file = self.name
        else:
            name_file = os.path.join(path_to_save, self.name) 
        id = hashlib.sha256(f'{name_file}_{self.transcription_whisper}_{self.transcription_canary}_{self.duration}'.encode()).hexdigest()
        return SegmentRecord(
            id=id,
            name_file=name_file,
            transcription_whisper=self.transcription_whisper,
            transcription_canary=self.transcription_canary,
            duration=self.duration,
            start_time=self.start_time,
            score_transcription=self.score,
            music_detection=self.music_detection
        )
