"""Malayalam voices, and how the model speaks at inference time.

The model was trained on one speaker, Jahnavi. The other voices are made from her while the sound is generated: the
pitch moves, and the resonances of the vocal tract move separately from it. They are not other people.
"""
from math import log
from typing import NamedTuple


class Voice(NamedTuple):
    label: str
    semitones: float = 0.0
    formant: float = 1.0        # scale of the vocal-tract resonances
    pitch_range: float = 1.0

    @property
    def pitch_shift(self):
        return self.semitones * log(2) / 12


VOICES = {
    "Jahnavi": Voice("Jahnavi"),
    "deep": Voice("Woman, deep", -3, 0.94),
    "young": Voice("Woman, young", 2.5, 1.07, 1.1),
    "bright": Voice("Woman, bright", 4, 1.14, 1.15),
    "man": Voice("Man", -9, 0.86, 1.1),
    "older-man": Voice("Man, older", -12, 0.83, 0.9),
}
# Measured against 36 held-out recordings: pitch as steady, and sounds and pauses closer to as varied and as long, as theirs.
STYLE = {"smooth": 1.0, "rhythm": 1.17, "pause": 1.17}


def names(config):
    """The voice names a checkpoint can speak with."""
    return tuple(VOICES) if tuple(config.speakers) == ("Jahnavi",) else tuple(config.speakers)
