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
from tqdm import tqdm
from evaluate import load
from datasets import DownloadConfig

hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
logging.info(f"HF_HOME = {hf_home}")

cache_dir = os.path.join(hf_home, "modules", "evaluate_modules")
logging.info(f"Cache directory utilisé pour evaluate: {cache_dir}")

logging.info("download wer")
download_config = DownloadConfig(force_download=False)
try:
    wer_metric = evaluate.load("/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface/modules/evaluate_modules/metrics/evaluate-metric--wer/e41eaa77ca7152430cd94704de20946c1b004b5b488ab5d20b26fb81c6c15506/wer.py")
except:
    logging.info("Try download online")
    wer_metric = evaluate.load("wer")

logging.info("end download wer")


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
        logging.info("Load VAD")
        self.vad = Vad() # Init VAD
        logging.info("load speaker_identifcateur")
        self.speaker_identificateur = SpeakerIdentificater() # Init SpeakerIdentificater
        logging.info("load whisper")
        self.transcriber = WhisperTranscriber() # Init FrenchSpeechTranscriber
        logging.info("Load canary")
        self.transcriber_2 = CanaryTranscriber()
        logging.info("Load music detector")
        #self.music_detection = MusicDetector()
        logging.info("End building pipeline")
    
    def process(self, audio: AudioPanta | list[AudioPanta]) -> list[AudioPanta] | None:
        """ Process audio file """
        logging.info(f' First steps {audio}')
        time_vad = time()
        if isinstance(audio, list):
            audio_va = []
            for single in audio:
                detection: list[AudioPanta] | None = self.vad(audio=single) # VAD
                if detection is not None:
                    audio_va.extend(detection)
            if len(audio_va) == 0:
                return None
        else:
            audio_va: list[AudioPanta] | None = self.vad(audio=audio) # VAD
        logging.info(f' Second steps {audio_va}, time vad {time() - time_vad}')
        time_diarization = time()
        audio_va_speaker: list[AudioPanta] | None = self.speaker_identificateur(audios=audio_va) # SpeakerIdentificater
        if audio_va_speaker is None:
            return None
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
                try:
                    audio.score = wer_metric.compute(
                        predictions=[normalize_text(audio.transcription_whisper)],
                        references=[normalize_text(audio.transcription_canary)]
                    )
                except Exception as e:
                    logging.info(f"Error computing WER for audio {audio.name}: {e}")
                    audio.score = 1.0
                #self.music_detection(audio=audio)
        logging.info(f"END PROCESS audio, time transcription: {time() - time_transcription}")
        return audio_split

    def process_folder_transcription(self, folder_path: str, sub_folder: list | None) -> None:
        """
        The idea is to process all audio files in a folder and store the result in a database, and to build a new folder
        """
        folder_path = Path(folder_path).resolve()
        if not folder_path.exists():
            raise FileNotFoundError(f"{folder_path} does not exist")
        bdd_name = folder_path.parent / (f"{folder_path.stem}_processed.db")
        bdd = PantaDB(db_path=bdd_name)
        name_new_folder = f"{folder_path.stem}_processed"
        path_to_build_folder = folder_path.parent / (name_new_folder) # Absolute path to folder to put data
        os.makedirs(str(path_to_build_folder), exist_ok=True)
        # if not folder_path.suffix == ".tar":
        #     logging.info(f"{folder_path} is not a normal folder")
        #     for root, dirs, files in os.walk(str(folder_path)):
        #         for file in files:
        #             if file.endswith((".mp3", ".mp4", ".wav")):
        #                 full_path = Path(os.path.join(root, file)).resolve()
        #                 relative_path = full_path.relative_to(folder_path)
        #                 output_folder = path_to_build_folder / relative_path
        #                 output_folder.parent.mkdir(parents=True, exist_ok=True)
        #                 audios = self.process(audio=AudioPanta.from_file(str(full_path), strict=False))
        #                 if audios is not None and len(audios) != 0:
        #                     for audio in audios:
        #                         audio.save(output_folder.parent / audio.name)
        #                         bdd.insert(audio.build_segment_record(name_new_folder / relative_path.parent))
        # else:
        logging.info(f"{folder_path} is a tar file")
        tar_folder = tarfile.open(folder_path)
        batch = []
        already_seing = bdd.get_all_files()
        logging.info(f"seing path {already_seing}")
        for member in tqdm(tar_folder.getmembers()):
            logging.info(f"file name{member.name}")
            parts = Path(member.name).parts  # 👈 AJOUT

            if sub_folder is not None:       # 👈 AJOUT
            	if not any(folder in parts for folder in sub_folder):
            		continue

            if member.name.endswith((".mp3", ".mp4", ".wav")):
                name_file_in_tar = str(Path(name_new_folder) / Path(*Path(member.name).parts[1:]))
                if name_file_in_tar in already_seing:
                    continue
                extract_one = tar_folder.extractfile(member) # Extract one file
                if extract_one is None:
                    logging.warning(f"Could not extract {member.name} from tar file")
                    continue
                older_name_in_path = path_to_build_folder / Path(*Path(member.name).parts[1:]) # Absolute path with new name, in new folder
                older_name_in_path.parent.mkdir(parents=True, exist_ok=True)
                audio = AudioPanta.from_bytes(
                    audio_bytes=extract_one.read(),
                    strict=False,
                    name_file=name_file_in_tar
                )
                batch.append(audio)
                if len(batch) == BATCH_SIZE:
                    results = self.process(audio=batch)
                    if results is not None:
                        for audio in results:
                            audio.save_with_name_file_path(path_to_save=path_to_build_folder.parent)
                            bdd.insert(audio.build_segment_record())
                    batch = []
        if batch:
            results = self.process(audio=batch)
            if results is not None:
                for audio in results:
                        audio.save_with_name_file_path(path_to_save=path_to_build_folder.parent)
                        bdd.insert(audio.build_segment_record())







                    
                                





