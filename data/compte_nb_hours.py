import os
import soundfile as sf

def get_wav_duration(filepath):
    try:
        with sf.SoundFile(filepath) as f:
            return len(f) / f.samplerate
    except Exception as e:
        print(f"Erreur avec {filepath}: {e}")
        return 0


def count_wav_hours(folder_path):
    total_seconds = 0
    file_count = 0

    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(".wav"):
                filepath = os.path.join(root, file)
                duration = get_wav_duration(filepath)
                
                if duration > 0:
                    total_seconds += duration
                    file_count += 1

    total_hours = total_seconds / 3600
    return total_hours, file_count


if __name__ == "__main__":
    folder = "/lustre/fsn1/projects/rech/oou/uid39ok/epac/ESTER2"

    hours, count = count_wav_hours(folder)

    print(f"Nombre de fichiers WAV : {count}")
    print(f"Durée totale : {hours:.2f} heures")