import os
import tempfile
import io
from pathlib import Path
import pytest
import numpy as np
import soundfile as sf

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta, SegmentRecord
from panta_audio_preprocessing.constant import SAMPLING_RATE


@pytest.fixture
def sample_audio_path():
    """Fixture to provide a sample audio file path."""
    return Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "2.mp3"


@pytest.fixture
def sample_audio_array():
    """Fixture to provide a sample audio array."""
    # Create a simple sine wave for testing
    duration = 1.0  # seconds
    freq = 440  # Hz
    t = np.linspace(0, duration, int(SAMPLING_RATE * duration), endpoint=False)
    audio_array = np.sin(2 * np.pi * freq * t).astype(np.float32)
    return audio_array


@pytest.fixture
def sample_audio_bytes(sample_audio_array):
    """Fixture to provide sample audio as bytes."""
    with io.BytesIO() as buffer:
        sf.write(buffer, sample_audio_array, SAMPLING_RATE, format='WAV')
        buffer.seek(0)
        return buffer.read()


class TestAudioPantaInit:
    def test_init_valid(self, sample_audio_array):
        """Test valid initialization."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=24_000,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper='test whisper',
            transcription_canary='test canary',
            score=0.9,
            music_detection=True
        )
        assert audio.sampling_rate == SAMPLING_RATE
        assert audio.format == 'wav'
        assert audio.name_file == 'test.wav'
        assert audio.start_time == 0.0
        assert audio.transcription_whisper == 'test whisper'
        assert audio.transcription_canary == 'test canary'
        assert audio.score == 0.9
        assert audio.music_detection is True
        assert audio.name == 'test_0.0_.wav'


    def test_init_invalid_ndim(self, sample_audio_array):
        """Test initialization with invalid audio array dimensions."""
        audio_2d = np.stack([sample_audio_array, sample_audio_array])
        with pytest.raises(AssertionError):
            AudioPanta(
                audio_array=audio_2d,
                sampling_rate=24_000,
                format='wav',
                name_file='test.wav',
                start_time=0.0,
                transcription_whisper=None,
                transcription_canary=None
            )

    def test_init_invalid_format(self, sample_audio_array):
        """Test initialization with invalid format."""
        with pytest.raises(AssertionError):
            AudioPanta(
                audio_array=sample_audio_array,
                sampling_rate=24_000,
                format='invalid',
                name_file='test.wav',
                start_time=0.0,
                transcription_whisper=None,
                transcription_canary=None
            )


class TestAudioPantaFromFile:
    def test_from_file_valid(self, sample_audio_path):
        """Test loading from a valid file."""
        audio = AudioPanta.from_file(str(sample_audio_path), strict=False)
        assert isinstance(audio, AudioPanta)
        assert audio.sampling_rate == 16_000
        assert audio.format in ['mp3', 'wav', 'flac']  # Depending on file

    def test_from_file_not_exists(self):
        """Test loading from a non-existent file."""
        with pytest.raises(FileNotFoundError):
            AudioPanta.from_file('non_existent.wav')

    def test_from_file_file_url(self, sample_audio_path):
        """Test loading from a file:// URL."""
        file_url = f"file://{sample_audio_path}"
        audio = AudioPanta.from_file(file_url, strict=False)
        assert isinstance(audio, AudioPanta)


class TestAudioPantaFromBytes:
    def test_from_bytes_valid(self, sample_audio_bytes):
        """Test loading from valid bytes."""
        audio = AudioPanta.from_bytes(sample_audio_bytes, name_file="test.wav")
        assert isinstance(audio, AudioPanta)
        assert audio.sampling_rate == SAMPLING_RATE

    def test_from_bytes_stereo_to_mono(self, sample_audio_array):
        """Test converting stereo to mono."""
        # Create stereo audio
        stereo = np.stack([sample_audio_array, sample_audio_array])
        with io.BytesIO() as buffer:
            sf.write(buffer, stereo.T, SAMPLING_RATE, format='WAV')
            buffer.seek(0)
            bytes_data = buffer.read()

        audio = AudioPanta.from_bytes(bytes_data, strict=False, name_file='test.wav')
        assert audio.audio_array.ndim == 1

    def test_from_bytes_stereo_strict(self, sample_audio_array):
        """Test stereo audio with strict=True raises error."""
        stereo = np.stack([sample_audio_array, sample_audio_array])
        with io.BytesIO() as buffer:
            sf.write(buffer, stereo.T, SAMPLING_RATE, format='WAV')
            buffer.seek(0)
            bytes_data = buffer.read()

        with pytest.raises(ValueError):
            AudioPanta.from_bytes(bytes_data, strict=True, name_file="test.wav")





class TestAudioPantaProperties:
    def test_duration(self, sample_audio_array):
        """Test duration property."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        expected_duration = len(sample_audio_array) / SAMPLING_RATE
        assert audio.duration == pytest.approx(expected_duration, rel=1e-6)


class TestAudioPantaMethods:
    def test_resample(self, sample_audio_array):
        """Test resampling."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=16_000,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        original_length = len(audio.audio_array)
        audio.resample(22050)
        assert audio.sampling_rate == 22050
        # Length should change proportionally
        expected_length = int(original_length * 22050 / 16_000)
        assert len(audio.audio_array) == pytest.approx(expected_length, abs=1)

    def test_resample_same_rate(self, sample_audio_array):
        """Test resampling to same rate does nothing."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        original_array = audio.audio_array.copy()
        audio.resample(SAMPLING_RATE)
        np.testing.assert_array_equal(audio.audio_array, original_array)

    def test_save(self, sample_audio_array):
        """Test saving audio."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, 'saved.wav')
            audio.save(path)
            assert os.path.exists(path)

    def test_save_default_name(self, sample_audio_array):
        """Test saving with default name."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            audio.save()
            assert os.path.exists(audio.name)

    def test_build_segment_record(self, sample_audio_array):
        """Test building segment record."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=1.5,
            transcription_whisper='whisper text',
            transcription_canary='canary text',
            score=0.85,
            music_detection=False
        )
        record = audio.build_segment_record()
        assert isinstance(record, SegmentRecord)
        assert record.id is not None
        assert record.name_file == audio.name
        assert record.transcription_whisper == 'whisper text'
        assert record.transcription_canary == 'canary text'
        assert record.duration == audio.duration
        assert record.start_time == 1.5
        assert record.score_transcription == 0.85
        assert record.music_detection is False

    def test_build_segment_record_with_path(self, sample_audio_array):
        """Test building segment record with custom path."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            record = audio.build_segment_record(temp_dir)
            expected_path = os.path.join(temp_dir, audio.name)
            assert record.name_file == expected_path


# Legacy tests for compatibility
def test_init_model(sample_audio_path):
    audio = AudioPanta.from_file(str(sample_audio_path), strict=False)
    assert audio.duration > 0
    assert audio.sampling_rate == SAMPLING_RATE


def test_save_audio(sample_audio_path):
    audio = AudioPanta.from_file(str(sample_audio_path), strict=False)
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, 'test.wav')
        audio.save(path)
        assert Path(path).exists()


def test_good_sampling_rate(sample_audio_path):
    audio = AudioPanta.from_file(str(sample_audio_path), strict=False)
    assert audio.sampling_rate == SAMPLING_RATE

    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, 'test.wav')
        audio.save(path)
        audio_loaded = AudioPanta.from_file(path, strict=False)
        assert audio_loaded.sampling_rate == SAMPLING_RATE


if __name__ == '__main__':
    array = sample_audio_array()
    model = TestAudioPantaMethods()
    model.test_resample(array)