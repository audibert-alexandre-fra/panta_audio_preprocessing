import librosa
import numpy as np

from panta_audio_preprocessing.constant import MIN_DURATION
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta


def find_split_points(audio: np.ndarray, sr: float, search_start: int=25, search_end: int=30) -> np.ndarray | None:
    """
    """
    frame_length = 512
    hop_length = 128
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    split_points = []
    current = 0
    while current + search_end * sr < len(audio):
        frame_start = (current + search_start * sr) // hop_length
        frame_end   = (current + search_end * sr)   // hop_length
        frame_end   = min(frame_end, len(rms))
        
        quietest_frame  = frame_start + np.argmin(rms[frame_start:frame_end])
        quietest_sample = quietest_frame * hop_length
        
        split_points.append(quietest_sample)
        current = quietest_sample  # repart du point de coupe trouvé
    
    if len(audio) - current > MIN_DURATION  * sr:
        split_points.append(len(audio))
    if len(split_points) == 0:
        return None
    return np.array(split_points)


def split_all_audio(audios: list[AudioPanta] | None) -> list[AudioPanta] | None:
    if audios is None:
        return None
    all_audios = []
    for audio in audios:
        split_points = find_split_points(audio.audio_array, audio.sampling_rate)
        if split_points is None:
            continue
        start = 0
        for end in split_points:
            new_audio = AudioPanta(
                audio_array=audio.audio_array[start:end],
                sampling_rate=audio.sampling_rate,
                format=audio.format,
                name_file=audio.name_file,
                start_time=audio.start_time + start / audio.sampling_rate,
                transcription_kyutai=None,
                transcription_whisper=None
            )
            all_audios.append(new_audio)
            start = end
    if len(all_audios) == 0:
        return None
    return all_audios
    