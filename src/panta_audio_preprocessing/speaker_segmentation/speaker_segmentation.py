""" Module for speaker segmentation (diarization) based on https://github.com/pyannote"""
from collections import defaultdict
import warnings

from pyannote.core.segment import Segment
warnings.filterwarnings("ignore", category=UserWarning) # Ignore warnings
import math
from pathlib import Path
from typing import Any

from pyannote.audio import Pipeline
import torch

from panta_audio_preprocessing.constant import MAX_BLANKS_DURATION, MIN_SEGMENT_DURATION
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta



#Path to load the model locally
model_path = Path(__file__).parent.parent / "pre_trained_weights" /"pyannote_sd/models--pyannote--speaker-diarization-community-1/snapshots/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
class SpeakerIdentificater:
    def __init__(self) -> None:
        """ Constructor for our Speaker Identificateur"""
        self.pipeline = Pipeline.from_pretrained(str(model_path)) # Load the model
        # Move the model to the GPU if available
        self.pipeline.to(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) #
    

    def __call__(self, audios: list[AudioPanta] | None) -> list[AudioPanta] | None:
        """ Call function 

        Args:
            audios (list[AudioPanta] | None): None or many audios to process

        Returns:
            list[AudioPanta] | None: Return audios or None
        """
        # Sanity check
        if audios is None:
            return None
        # List of outputs
        all_output: list[AudioPanta] = []
        # Iterate over the audios
        for audio in audios:
            waveform = torch.from_numpy(audio.audio_array).reshape(1, -1)
            # Use this forme to avoid the use of ffmpeg
            inputs = {
                "waveform": waveform,
                "sample_rate": audio.sampling_rate # 
            }
            # Run the pipeline
            output = self.pipeline(inputs, preload=False)
            # Remove overlapping
            tracks = list(output.speaker_diarization.itertracks(yield_label=True))
            if len(tracks) == 0:
                return None
            tracks = [(track[0], track[2]) for track in tracks]
            # speaker_diarization = merge_tracks(tracks)
            speaker_diarization = filter_overlapping(tracks)
            # speaker_diarization = filter_overlapping(list(output.speaker_diarization))
            if speaker_diarization is None:
                continue
            sr = audio.sampling_rate
            audio_len = len(audio.audio_array)
            for turn in speaker_diarization:
                if turn.duration > MIN_SEGMENT_DURATION:
                    start_idx = max(0, math.floor(turn.start * sr))
                    end_idx = min(math.ceil(turn.end * sr), audio_len)
                    audio_save = AudioPanta(
                        audio_array=audio.audio_array[start_idx:end_idx],
                        sampling_rate=sr,
                        format=audio.format,
                        name_file=audio.name_file,
                        start_time=audio.start_time + turn.start,
                        transcription_whisper=audio.transcription_whisper,
                        transcription_canary=audio.transcription_canary
                    )
                    all_output.append(audio_save)
        if len(all_output) == 0:
            return None
        return all_output


def filter_overlapping(list_to_remove_overlap: list["Segment", Any]) -> list["Segment", Any] | None:
    """ Function to remove overlapping

    Returns:
        _type_: list["Segment", Any] | None or None if overlapping
    """
    # Sanity check
    if len(list_to_remove_overlap) == 0:
        return None # If no length return None
    overlapping_segments = found_overlapping_area(list_to_remove_overlap) # Segment without possible merging, should keep it for remerging
    score = [0]*len(list_to_remove_overlap) # score of overlapping segment
    for i in range(len(list_to_remove_overlap)):
        for interdit_segment in overlapping_segments:
            if list_to_remove_overlap[i][0].intersects(interdit_segment):
                score[i] += 1
    final_list = [list_to_remove_overlap[i] for i in range(len(list_to_remove_overlap)) if score[i] == 0]
    if len(final_list) == 0:
        return None
    # merging:
    # group by speaker
    dictionnary_same_speaker = defaultdict(list)
    for segment_speaker, speaker in final_list:
        dictionnary_same_speaker[speaker].append(segment_speaker)
    final_list_segment = []
    for list_segment in dictionnary_same_speaker.values():
        list_segment = sorted(list_segment, key=lambda s: s.start)
        previous_segment = None
        for segment in list_segment:
            if previous_segment is None:
                previous_segment = segment
                continue
            if previous_segment.intersects(segment) or (segment.start - previous_segment.end) < MAX_BLANKS_DURATION:
                new_segment = previous_segment | segment
                if any(new_segment.intersects(o) for o in overlapping_segments):
                    final_list_segment.append(previous_segment)
                    previous_segment = segment
                else:
                    previous_segment = new_segment
            else:
                final_list_segment.append(previous_segment)
                previous_segment = segment
        if previous_segment is not None:
            final_list_segment.append(previous_segment)
    return final_list_segment


def found_overlapping_area(list_to_remove_overlap: list["Segment", Any]) -> list[tuple[Segment, Any]]:
    """ Found all overlapping area"""
    list_of_overlapping_area = []
    for i in range(len(list_to_remove_overlap)):
        for j in range(i+1, len(list_to_remove_overlap)):
            if list_to_remove_overlap[i][1] != list_to_remove_overlap[j][1] and list_to_remove_overlap[i][0].intersects(list_to_remove_overlap[j][0]):
                list_of_overlapping_area.append(list_to_remove_overlap[i][0] & list_to_remove_overlap[j][0])
    return list_of_overlapping_area

def merge_tracks(tracks):
    dictionnary_same_speaker = defaultdict(list)
    for segment_speaker, speaker in tracks:
        dictionnary_same_speaker[speaker].append(segment_speaker)
    final_list_segment = []
    for list_segment in dictionnary_same_speaker.values():
        list_segment = sorted(list_segment, key=lambda s: s.start)
        previous_segment = None
        for segment in list_segment:
            if previous_segment is None:
                previous_segment = segment
                continue
            if previous_segment.intersects(segment) or (segment.start - previous_segment.end) < MAX_BLANKS_DURATION:
                new_segment = previous_segment | segment
                previous_segment = new_segment
            else:
                final_list_segment.append(previous_segment)
                previous_segment = segment
        if previous_segment is not None:
            final_list_segment.append(previous_segment)
    return final_list_segment


if __name__ == '__main__':
    SpeakerIdentificater()