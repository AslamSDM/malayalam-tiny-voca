# Malayalam Tiny Voca

Malayalam Tiny Voca is a small Malayalam text-to-speech model. It has 4.54 million parameters and makes 24 kHz audio in one synthetic voice. It runs offline on a CPU. You do not need a GPU.

The model reads Malayalam script and digits. For words that are not in its lexicon of 43,497 words, it uses eSpeak NG.

The design comes from [Tiny Voca](https://github.com/n4ze3m/tiny-voca). The model predicts the duration, pitch, and energy of each sound, and a source-filter synthesizer makes the audio from them.

The voice weights are on Hugging Face: [Aslamsdm/malayalam-tiny-voca](https://huggingface.co/Aslamsdm/malayalam-tiny-voca) (`malayalam-tiny-voca.pt`, 18 MB).

## Samples

Listen to [plain.wav](samples/plain.wav), [numbers.wav](samples/numbers.wav), [english_loanwords.wav](samples/english_loanwords.wav), [hard_sounds.wav](samples/hard_sounds.wav), and [long_paragraph.wav](samples/long_paragraph.wav). The text of the long paragraph is in [long_paragraph.txt](samples/long_paragraph.txt).

## Setup

```bash
git clone https://github.com/AslamSDM/malayalam-tiny-voca
cd malayalam-tiny-voca
./setup.sh
```

`setup.sh` installs eSpeak NG with Homebrew if it is missing. Then it makes a Python environment in `.venv` (with uv, or with Python 3.10 to 3.13), downloads the voice, and writes a test clip to `speech.wav`.

On Linux, install eSpeak NG first with `sudo apt install espeak-ng`, then run `./setup.sh`. We did not test the scripts on Linux. The scripts do not support Windows.

## Use

```bash
./speak.sh "ഇന്ന് നല്ല മഴയാണ്."
```

This writes `speech.wav`. On a Mac, it also plays the clip. If you add more options, the script writes the file but does not play it.

The command-line tool has more options:

```bash
.venv/bin/malayalam-speak --text "നമസ്കാരം, സുഖമാണോ?" --output hello.wav
.venv/bin/malayalam-speak --text-file story.txt --output story.wav --speed 0.9 --pitch-shift 0.058
```

Give the text with `--text` or `--text-file`. It can be of any length, and the tool reads it one sentence at a time. `--output` is the WAV file (default `speech.wav`). `--speed` 1 is normal speed. `--pitch-shift` 0.058 raises the pitch by about one semitone. Run `.venv/bin/malayalam-speak --help` for all options.

From Python:

```python
import soundfile as sf
from tiny_voca.infer import load_model, speak_text

model = load_model()  # downloads the voice the first time
wave, _ = speak_text(model, "നമസ്കാരം, സുഖമാണോ?", "Jahnavi")
sf.write("hello.wav", wave.numpy(), 24000)
```

### Speed

We measured on an Apple M4 Pro with one CPU core. We spoke the same text again, so the pronunciation was already in the cache:

| Audio length | Time to make it |
| --- | --- |
| 0.8 s | 5 ms |
| 3.3 s | 18 ms |
| 20.8 s | 109 ms |

That is about 140 to 190 times faster than real time. In the voice agent, new sentences took 10 to 42 ms. The first sentence after start takes about 0.2 s.

The process uses 190 MB of memory after it loads the model and about 380 MB after use. About 155 MB of that is PyTorch and other libraries.

## Voice agent (experimental)

The voice agent lets you talk to a local language model in Malayalam. It needs an Apple Silicon Mac with macOS 15 or later.

```bash
./setup.sh --talk
./talk.sh
```

The audio goes through these steps: microphone, Silero VAD, Bodhan Indic-Transcribe Flex (set to Malayalam only), Gemma 4 E4B, then this voice. The first setup downloads about 6.5 GB. After that, all parts run on your Mac. The agent used about 7.4 GB of memory on an M4 Pro.

We tested the agent only with recorded synthetic speech that we sent in as if it came from a microphone. We did not test it with a real microphone yet. In that test, the voice started 0.9 to 1.2 s after the speech ended. Much of that time is a 0.7 s wait that the agent does on purpose, to know that you stopped talking.

While the agent speaks, it ignores the microphone, so it does not hear itself. With `--headphones`, it keeps listening, and you can interrupt it.

Other options: `--text` to type instead of talking, `--pause 1.0` for the seconds of silence that end your turn (default 0.7), `--llm` for a different MLX chat model, and `--speed` and `--pitch` for the voice.

## Training

```bash
uv pip install --python .venv/bin/python -e ".[train]"
training/train.sh data
training/train.sh run 40000
```

`training/train.sh data` downloads and prepares [Hansda/malayalam-maya2-jahnavi-20h](https://huggingface.co/datasets/Hansda/malayalam-maya2-jahnavi-20h). The download is 2.7 GB, and the data uses about 7 GB in total. `training/train.sh run 40000` trains to step 40,000. If you run it again, it continues from the last saved step.

We trained the published voice from zero for 40,000 steps on 9,448 clips (18.33 hours). We used the GPU of an Apple M4 Pro through PyTorch MPS. This took about 4 hours of training time. Keep the laptop lid open: if you close it, the Mac goes to sleep. For an NVIDIA GPU, set `DEVICE=cuda`.

The mel error on held-out clips was 0.601 at step 25,000 and 0.591 at step 40,000. More steps on the same data gave only a small improvement.

## How good is it

We did not do a formal listening test (MOS). One Malayalam speaker listened to the samples and said that the words are clear.

We also gave `samples/long_paragraph.wav` to the Bodhan speech recognizer. The paragraph has 59 words and is not in the training scripts. The recognizer got one word wrong (0.2% letter errors). This is one recognizer on one paragraph. It is not a benchmark.

## Limits

- It has one voice.
- It cannot read English words in Latin letters. It stops with an error. Write these words in Malayalam script, for example മീറ്റിംഗ്.
- It has no regional accents and no control of emotion.
- It can say names and rare words incorrectly.
- The output is a little quiet.

The voice is synthetic. Tell your listeners that the voice is synthetic. Do not use it to impersonate a person or to deceive people.

## Licence and credits

- Code: Apache-2.0 (see `LICENSE`). `agent/bodhan.py` is a port of MIT code from [Muesli](https://github.com/Muesli-HQ/muesli).
- Voice weights and `samples/`: CC BY-SA 4.0, because the training data has that licence.

This project uses work from:

- [Tiny Voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m
- [tiny-voca-nl](https://github.com/tetsuo/tiny-voca-nl) by tetsuo
- [multilingual-browser-tts](https://github.com/DarvinX/multilingual-browser-tts) by DarvinX
- [Hansda/malayalam-maya2-jahnavi-20h](https://huggingface.co/datasets/Hansda/malayalam-maya2-jahnavi-20h) by Tamal Hansda, synthetic speech from the Jahnavi voice of Maya 2 Native by Maya Research
- [eSpeak NG](https://github.com/espeak-ng/espeak-ng)
- [Muesli](https://github.com/Muesli-HQ/muesli)

You download some parts separately, for example eSpeak NG, Bodhan, and Gemma. Each has its own licence. Read those licences before you use this project for commercial work. `NOTICE` has the full details.
