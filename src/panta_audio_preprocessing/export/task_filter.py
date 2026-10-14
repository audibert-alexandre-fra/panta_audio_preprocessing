""" Task specific selection of the segments produced by the global segmentation of the pipeline """
from collections import Counter
from dataclasses import dataclass
import logging

from panta_audio_preprocessing.bdd.bdd import PantaDB


# Classic Whisper / Canary hallucinations on silence or noise (lowercase)
HALLUCINATIONS = (
    "sous-titrage",
    "sous-titres",
    "amara.org",
    "merci d'avoir regardé",
    "abonnez-vous",
)
# Under this duration, silences around the speech make the chars per second ratio meaningless
MIN_DURATION_FOR_MIN_CPS = 2.0 # in seconds
DURATION_BUCKETS = (1, 3, 10, 20) # in seconds, only used for the log of the selected distribution


@dataclass(frozen=True)
class TaskProfile:
    name: str
    min_duration: float # in seconds
    max_duration: float # in seconds
    max_score: float # WER between whisper and canary
    min_chars_per_second: float
    max_chars_per_second: float # above it, the transcription is probably looping
    allow_music: bool
    require_end_punctuation: bool # keep only segments ending on a complete sentence


STT_PROFILE = TaskProfile(
    name="speech2text",
    min_duration=0.3,
    max_duration=30.0,
    max_score=0.1,
    min_chars_per_second=5.0,
    max_chars_per_second=25.0,
    allow_music=True,
    require_end_punctuation=False,
)

TTS_PROFILE = TaskProfile(
    name="text2speech",
    min_duration=2.0,
    max_duration=20.0,
    max_score=0.1,
    min_chars_per_second=8.0,
    max_chars_per_second=20.0,
    allow_music=False,
    require_end_punctuation=True,
)


@dataclass
class Segment:
    name_file: str
    duration: float
    transcription_whisper: str | None
    transcription_canary: str | None
    score_transcription: float | None
    music_detection: bool | None


def rejection_reason(profile: TaskProfile, segment: Segment) -> str | None:
    """ Return why a segment is rejected for a task, None if it is kept """
    text = (segment.transcription_canary or "").strip()
    if not text:
        return "empty transcription"
    if not profile.min_duration <= segment.duration <= profile.max_duration:
        return "duration"
    if segment.score_transcription is None or segment.score_transcription >= profile.max_score:
        return "whisper/canary disagreement"
    if not profile.allow_music and segment.music_detection:
        return "music"
    if any(hallucination in text.lower() for hallucination in HALLUCINATIONS):
        return "hallucination"
    chars_per_second = len(text) / segment.duration
    if chars_per_second > profile.max_chars_per_second:
        return "too many chars per second"
    if segment.duration >= MIN_DURATION_FOR_MIN_CPS and chars_per_second < profile.min_chars_per_second:
        return "too few chars per second"
    if profile.require_end_punctuation and not text.endswith((".", "!", "?", "…")):
        return "incomplete sentence"
    return None


def select_segments(db: PantaDB, profile: TaskProfile) -> list[Segment]:
    """ Read all the segments of the database and keep the ones matching the task profile """
    rows = db.conn.execute("""
        SELECT name_file, duration, transcription_whisper, transcription_canary, score_transcription, music_detection
        FROM segments
    """).fetchall()
    segments = [Segment(*row) for row in rows]
    if not profile.allow_music and any(segment.music_detection is None for segment in segments):
        logging.warning("Some segments have no music detection, they are considered without music")

    selected = []
    rejected = Counter()
    for segment in segments:
        reason = rejection_reason(profile, segment)
        if reason is None:
            selected.append(segment)
        else:
            rejected[reason] += 1
    log_selection(profile, segments, selected, rejected)
    return selected


def log_selection(profile: TaskProfile, segments: list[Segment], selected: list[Segment], rejected: Counter) -> None:
    """ Print a summary of the selection, to tune the profiles """
    print(f"[{profile.name}] {len(selected)}/{len(segments)} segments kept, "
          f"{sum(s.duration for s in segments) / 3600:.2f}h -> {sum(s.duration for s in selected) / 3600:.2f}h")
    for reason, count in rejected.most_common():
        print(f"    rejected ({reason}): {count}")
    lower = 0
    for upper in (*DURATION_BUCKETS, float("inf")):
        bucket = [s for s in selected if lower <= s.duration < upper]
        print(f"    [{lower}s, {upper}s[: {len(bucket)} segments, {sum(s.duration for s in bucket) / 3600:.2f}h")
        lower = upper
