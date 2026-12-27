"""Malayalam front end. Needs eSpeak NG for the last two tests."""
import shutil
import pytest
from tiny_voca import malayalam as ml

espeak = pytest.mark.skipif(not shutil.which("espeak-ng"), reason="eSpeak NG is not installed")


def test_inventory_matches_the_published_voice():
    assert len(ml.SYMBOLS) == 108
    from tiny_voca.text import frontend_fingerprint
    assert frontend_fingerprint("ml-IN") == "0f4792af17b37ddaa11aca79443481f92fc6db2f1151191edf6f2f540d4d079a"


def test_lexicon_words_keep_initial_stop():
    assert ml.phonemize("പുഴ").symbols[1] == "p"


def test_latin_words_are_reported():
    assert ml.phonemize("നാളെ meeting ഉണ്ട്").unknown == ("meeting",)


def test_sentences():
    assert len(ml.sentences("ശരി. സുഖമാണോ? വരാം!")) == 3


@espeak
def test_digits_are_read():
    assert not ml.phonemize("വില 250 രൂപ").unknown


@espeak
def test_batched_words_match_single_words():
    words = ["മഴയാണ്", "ക്ലൗഡിലേക്ക്", "പള്ളിയിലേക്ക്"]
    assert ml.raw_words(words) == [ml.raw_words([w])[0] for w in words]
