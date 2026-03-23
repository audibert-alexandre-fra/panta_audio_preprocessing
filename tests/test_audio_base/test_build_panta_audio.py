import os
import tempfile
import base64
import io
from pathlib import Path
from unittest.mock import patch, MagicMock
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


@pytest.fixture
def sample_audio_base64(sample_audio_bytes):
    """Fixture to provide sample audio as base64."""
    return base64.b64encode(sample_audio_bytes).decode('utf-8')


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
        audio = AudioPanta.from_bytes(sample_audio_bytes)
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

        audio = AudioPanta.from_bytes(bytes_data, strict=False)
        assert audio.audio_array.ndim == 1

    def test_from_bytes_stereo_strict(self, sample_audio_array):
        """Test stereo audio with strict=True raises error."""
        stereo = np.stack([sample_audio_array, sample_audio_array])
        with io.BytesIO() as buffer:
            sf.write(buffer, stereo.T, SAMPLING_RATE, format='WAV')
            buffer.seek(0)
            bytes_data = buffer.read()

        with pytest.raises(ValueError):
            AudioPanta.from_bytes(bytes_data, strict=True)


class TestAudioPantaFromBase64:
    def test_from_base64_valid(self, sample_audio_base64):
        """Test loading from valid base64."""
        audio = AudioPanta.from_base64(sample_audio_base64)
        assert isinstance(audio, AudioPanta)

    def test_from_base64_with_prefix(self, sample_audio_base64):
        """Test loading from base64 with data prefix."""
        prefixed = f"data:audio/wav;base64,{sample_audio_base64}"
        audio = AudioPanta.from_base64(prefixed)
        assert isinstance(audio, AudioPanta)

    def test_from_base64_invalid(self):
        """Test loading from invalid base64."""
        with pytest.raises(ValueError):
            AudioPanta.from_base64("invalid_base64")


class TestAudioPantaFromUrl:
    @patch('requests.get')
    def test_from_url_valid(self, mock_get, sample_audio_bytes):
        """Test loading from a valid URL."""
        mock_response = MagicMock()
        mock_response.content = sample_audio_bytes
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        audio = AudioPanta.from_url('http://example.com/audio.wav')
        assert isinstance(audio, AudioPanta)

    @patch('requests.get')
    def test_from_url_request_error(self, mock_get):
        """Test loading from URL with request error."""
        mock_get.side_effect = Exception("Request failed")

        with pytest.raises(ValueError):
            AudioPanta.from_url('http://example.com/audio.wav')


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

    def test_to_base64(self, sample_audio_array):
        """Test converting to base64."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        b64 = audio.to_base64('wav')
        assert isinstance(b64, str)
        # Should be able to decode back
        decoded = base64.b64decode(b64)
        assert len(decoded) > 0

    def test_to_base64_with_prefix(self, sample_audio_array):
        """Test converting to base64 with prefix."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        b64 = audio.to_base64('wav', prefix=True)
        assert b64.startswith('data:audio/wav;base64,')

    def test_to_base64_invalid_format(self, sample_audio_array):
        """Test converting to base64 with invalid format."""
        audio = AudioPanta(
            audio_array=sample_audio_array,
            sampling_rate=SAMPLING_RATE,
            format='wav',
            name_file='test.wav',
            start_time=0.0,
            transcription_whisper=None,
            transcription_canary=None
        )
        with pytest.raises(AssertionError):
            audio.to_base64('invalid')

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


class TestAudioPantaFromRawAudio:
    def test_from_raw_audio_bytes(self, sample_audio_bytes):
        """Test from RawAudio with bytes."""
        class RawAudio:
            def __init__(self, data):
                self.data = data

        raw_audio = RawAudio(sample_audio_bytes)
        audio = AudioPanta.from_raw_audio(raw_audio)
        assert isinstance(audio, AudioPanta)

    def test_from_raw_audio_base64(self, sample_audio_base64):
        """Test from RawAudio with base64."""
        class RawAudio:
            def __init__(self, data):
                self.data = data

        raw_audio = RawAudio(sample_audio_base64)
        audio = AudioPanta.from_raw_audio(raw_audio)
        assert isinstance(audio, AudioPanta)

    def test_from_raw_audio_invalid(self):
        """Test from RawAudio with invalid data."""
        class RawAudio:
            def __init__(self, data):
                self.data = data

        raw_audio = RawAudio(123)  # Invalid type
        with pytest.raises(ValueError):
            AudioPanta.from_raw_audio(raw_audio)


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