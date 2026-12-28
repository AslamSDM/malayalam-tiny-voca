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


def small_voice():
    import torch
    from tiny_voca.config import Config
    from tiny_voca.model import TinyVoca
    torch.manual_seed(1)
    model = TinyVoca(Config(language="ml-IN", speakers=("Jahnavi",), channels=32, heads=2, feedforward=64, kernel=3, encoder_layers=1,
                            prosody_layers=1, acoustic_layers=1, predictor_channels=16, cep_causal=12, cep_anti=4, noise_cep=8, max_frames=2000)).eval()
    torch.nn.init.normal_(model.vocoder.harmonic.weight, std=0.05)    # both start at zero, which would hide mistakes
    torch.nn.init.normal_(model.vocoder.noise.weight, std=0.05)
    model.duration.out.bias.data[0] = 1.5
    return model


@pytest.mark.parametrize("name", ["Jahnavi", "deep", "young", "bright", "man", "older-man"])
def test_exported_voices_match(name):
    import torch
    from tiny_voca import voices
    from tiny_voca.export import Exportable
    from tiny_voca.infer import speak
    model, text = small_voice(), "നമസ്കാരം, സുഖമാണോ?"
    wave, phones, details = speak(model, text, name)
    v, one = voices.VOICES[name], lambda x: torch.tensor([x])
    noise = torch.randn(len(wave), generator=torch.Generator().manual_seed(0))[None]
    with torch.no_grad():
        audio, durations = Exportable(model, True)(torch.tensor([phones.ids]), torch.tensor([phones.stress]), one(0), one(1.0), one(v.pitch_shift),
                                                   one(v.pitch_range), one(v.formant), noise)
    assert durations.tolist() == details["durations"].tolist()
    assert torch.nn.functional.mse_loss(audio[0], wave) < 1e-4 * wave.square().mean()


def test_formant_of_one_is_the_trained_voice():
    import torch
    from tiny_voca.model import cepstrum_response, warped_response
    causal, anti = torch.randn(1, 3, 80) * 0.1, torch.randn(1, 3, 16) * 0.1
    assert (cepstrum_response(causal, anti, 512) - warped_response(causal, anti, 512, 1.0)).abs().max() < 1e-3


def test_smooth_pitch_leaves_silence_alone():
    import torch
    from tiny_voca.model import TinyVoca
    prosody = torch.randn(1, 40, 3); prosody[:, 10:20, 1] = -1; prosody[:, 20:, 1] = 1; prosody[:, :10, 1] = 1
    out = TinyVoca.smooth_pitch(prosody, torch.ones(1, 40, dtype=torch.bool), 1.0)
    assert torch.equal(out[:, 10:20], prosody[:, 10:20]) and torch.equal(out[..., 1:], prosody[..., 1:])
    assert out[:, 20:, 0].diff().abs().mean() < prosody[:, 20:, 0].diff().abs().mean()


def test_manglish_words_become_malayalam():
    from tiny_voca import manglish
    assert manglish.convert("Eda, ninakku chaya veno?") == "എടാ, നിനക്ക് ചായ വേണോ?"
    assert manglish.convert("മഴ 250, ശരി!") == "മഴ 250, ശരി!"
    assert manglish.convert("njan 5 maniku").startswith("ഞാൻ 5 ")
    assert not manglish.LATIN.search(manglish.convert("vaikunneram thrissur amma'yude"))
