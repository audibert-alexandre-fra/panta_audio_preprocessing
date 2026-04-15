from pathlib import Path
from time import time
import logging
import os
import argparse

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["EVALUATE_OFFLINE"] = "1"
logging.basicConfig(
    level=logging.INFO,                 # mettre INFO au lieu de WARNING par défaut
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
from panta_audio_preprocessing.pipeline.pipeline import Pipeline

def process_tar(tar_path: str, sub_folder: list | None = None):
    logging.info("Début de la Création de la pipeline")
    pipeline = Pipeline()
    logging.info("La Pipeline a été créée, on lance l'expérience")
    pipeline_start = time()

    pipeline.process_folder_transcription(tar_path, sub_folder=sub_folder)

    print(time() - pipeline_start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traitement d'un fichier TAR")

    name_file = "/lustre/fsn1/projects/rech/oou/uid39ok/audiocite/wavs.tar"

    parser.add_argument(
        "--tar_path",
        default=name_file,
        help="Chemin vers le fichier TAR à traiter"
    )
    parser.add_argument(
        "--sub_folder",
        nargs="*",   # permet de passer 0, 1 ou plusieurs valeurs
        default=None,
        help="Liste de sous-dossiers à traiter (optionnel)"
    )

    args = parser.parse_args()

    process_tar(
        tar_path=args.tar_path,
        sub_folder=args.sub_folder
    )
