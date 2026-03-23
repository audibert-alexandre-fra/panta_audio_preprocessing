""" Pipeline to process all audio files in a folder and store the result in a database """
import os
from pathlib import Path

import tarfile
from time import time

from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.constant import BATCH_SIZE
from panta_audio_preprocessing.filter.music_filter import MusicDetector
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.speaker_segmentation.speaker_segmentation import SpeakerIdentificater
from panta_audio_preprocessing.transcriber.french_transcriber import WhisperTranscriber
from panta_audio_preprocessing.transcriber.utils import find_split_points, split_all_audio
from panta_audio_preprocessing.vad.vad import Vad
import logging
import evaluate
from panta_audio_preprocessing.transcriber.transcriber_canary import CanaryTranscriber
import re
import unicodedata
wer_metric = evaluate.load("wer")


def normalize_text(text: str) -> str:
    """ Normalize text for Asr

    Args:
        text (str): text as input

    Returns:
        str: return text
    """
    text = text.lower() # 1. lowercase
    text = ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )# 2. remove accents / diacritics
    text = re.sub(r"[^\w\s]", " ", text) # 3. remove punctuation
    text = re.sub(r"\s+", " ", text).strip()# 4. normalize whitespace
    words = text.split()
    words = [w[:-1] if w.endswith('s') else w for w in words]# 5. remove trailing 's' (plural normalization)
    return " ".join(words)


class Pipeline:
    def __init__(self) -> None:
        """ Constructor """
        self.vad = Vad() # Init VAD
        self.speaker_identificateur = SpeakerIdentificater() # Init SpeakerIdentificater
        self.transcriber = WhisperTranscriber() # Init FrenchSpeechTranscriber
        self.transcriber_2 = CanaryTranscriber()
        self.music_detection = MusicDetector()
    
    def process(self, audio: AudioPanta) -> list[AudioPanta] | None:
        """ Process audio file """
        logging.info(f' File processed {audio.name_file}')
        logging.info(f' First steps {audio}')
        time_vad = time()
        audio_va: list[AudioPanta] | None = self.vad(audio=audio) # VAD
        logging.info(f' Second steps {audio_va}, time vad {time() - time_vad}')
        time_diarization = time()
        audio_va_speaker: list[AudioPanta] | None = self.speaker_identificateur(audios=audio_va) # SpeakerIdentificater
        logging.info(f' Third steps {len(audio_va_speaker)}, diarization {time() - time_diarization}')
        time_split = time()
        audio_split = split_all_audio(audio_va_speaker)
        if audio_split is None:
            return None
        logging.info(f"Step 4 len audio split {audio_split}, time split {time() - time_split}")
        time_transcription = time()
        for i in range(0, len(audio_split), BATCH_SIZE):
            audios = audio_split[i:min(i + BATCH_SIZE, len(audio_split))]
            a = time()
            self.transcriber.get_transcribe_batch(audios=audios) # Transcriber
            logging.info(f" {time() - a} time whisper")
            logging.info(f" Device canary{ self.transcriber_2.device}")
            a = time()
            self.transcriber_2.get_transcribe_batch(audios=audios)
            logging.info(f" {time() - a} time canary")
            for audio in audios:
                audio.score = wer_metric.compute(
                    predictions=[normalize_text(audio.transcription_whisper)],
                    references=[normalize_text(audio.transcription_canary)]
                )
                self.music_detection(audio=audio)
        logging.info(f"END PROCESS audio, time transcription: {time() - time_transcription}")
        return audio_split

    def process_folder_transcription(self, folder_path: str) -> None:
        """
        The idea is to process all audio files in a folder and store the result in a database, and to build a new folder
        """
        folder_path = Path(folder_path).resolve()
        if not folder_path.exists():
            raise FileNotFoundError(f"{folder_path} does not exist")
        folder_path = Path(folder_path).resolve()
        bdd_name = folder_path.parent / (f"{folder_path.stem}_processed.db")
        bdd = PantaDB(db_path=bdd_name)
        name_new_folder = f"{folder_path.stem}_processed"
        path_to_build_folder = folder_path.parent / (name_new_folder)
        os.makedirs(str(path_to_build_folder), exist_ok=True)
        if not folder_path.suffix == ".tar":
            logging.info(f"{folder_path} is not a normal folder")
            for root, dirs, files in os.walk(str(folder_path)):
                for file in files:
                    if file.endswith((".mp3", ".mp4", ".wav")):
                        full_path = Path(os.path.join(root, file)).resolve()
                        relative_path = full_path.relative_to(folder_path)
                        output_folder = path_to_build_folder / relative_path
                        output_folder.parent.mkdir(parents=True, exist_ok=True)
                        audios = self.process(audio=AudioPanta.from_file(str(full_path), strict=False))
                        if audios is not None and len(audios) != 0:
                            for audio in audios:
                                audio.save(output_folder.parent / audio.name)
                                bdd.insert(audio.build_segment_record(name_new_folder / relative_path.parent))
        else:
            logging.info(f"{folder_path} is a tar file")
            tar_folder = tarfile.open(folder_path)
            for member in tar_folder.getmembers():
                if member.name.endswith((".mp3", ".mp4", ".wav")):
                    extract_one = tar_folder.extractfile(member)
                    older_name_in_path = Path(name_new_folder) / Path(*Path(member.name).parts[1:])
                    new_path_in_folder = path_to_build_folder.parent / older_name_in_path
                    new_path_in_folder.parent.mkdir(parents=True, exist_ok=True)
                    audio = AudioPanta.from_bytes(audio_bytes=extract_one.read(), strict=False, name_file=str(Path(member.name).name))
                    audios = self.process(audio=audio)
                    if audios is not None and len(audios) != 0:
                        for audio in audios:
                            audio.save(folder_path.parent / older_name_in_path.parent / audio.name)
                            bdd.insert(audio.build_segment_record(older_name_in_path.parent))



if __name__ == '__main__':
    text_1 = "à l'usage des nouvelles technos et évidemment au plus proche des consos on va sans doute faire évoluer Elocasto très probablement"
    text_2 = "à l'usage des nouvelles techno et évidemment au plus proche des conso, on va sans doute faire évoluer Hello Casto, très probablement."
    text_1_process = normalize_text(text_1)
    text_2_process = normalize_text(text_2)
    print(text_1_process)
    print(text_2_process)
    score = wer_metric.compute(
                predictions=[text_1_process],
                references=[text_2_process]
            )
    print(score)







                    
                                





