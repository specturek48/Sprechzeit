# Sprechzeit

Practise spoken German on a Mac. Record a B1 presentation, reply to a local AI conversation partner, or shadow a sentence. Review the German transcript before requesting an estimate, then try the suggested improvement out loud.

This is an independent practice tool. It is not endorsed by an examination provider. No examiner calibration study has been performed.

## Start on macOS

Tested on Apple Silicon with Python 3.14 and Chrome. Use Python 3.11 or newer. Install the German system voice Anna if it is missing. The first setup needs internet access and several GB of space. No paid API key is required.

1. With Homebrew installed, run `brew install python ffmpeg whisper-cpp ollama`.
2. Run `ollama serve` in another terminal if Ollama is not running. Run `ollama pull gemma3:4b`. The app starts its own loopback-only Ollama process when grading or generating questions.
3. In this directory run `./setup.sh`. This creates a virtual environment and verifies the downloaded [Whisper Turbo Q5 model](https://huggingface.co/ggerganov/whisper.cpp).
4. Run `.venv/bin/python server.py --exam`. Open [B1 speaking](http://127.0.0.1:17639/sprechen) or [shadowing](http://127.0.0.1:17639/). Allow microphone access or import an audio file. Press Control-C in the terminal to stop.

The app uses local models after setup. If another copy is running, choose unused ports with `SPRECH_PORT=18700 SPRECH_LLM_PORT=18701 .venv/bin/python server.py --exam`.

## Adaptive speaking practice

Select a dialogue and click **Start conversation**. Gemma receives the topic and conversation so far for each new question. Correct a misheard reply and click **Generate follow-up** to replace the pending question. Planning has five turns and discussion has four. After a presentation, an optional practice question is outside the task score.

## Practice scoring

| Exam | Exercise | Estimated points |
| --- | --- | --- |
| Goethe B1 or ÖSD ZB1 | Planning | 28 |
| Goethe B1 or ÖSD ZB1 | Presentation | 40 |
| telc Deutsch B1 | Discussion or planning | 24 plus optional listener rating up to 6 |

In a presentation, cover the structure, personal experience, home country, advantages and disadvantages with your opinion, and a closing. In dialogue mode record only your own replies. Give at least two replies and 25 words overall. These are app minimums. Use files below 16 MB and seven minutes. The microphone stops after 6½ minutes.

Grammar is assessed in a separate call using only your answers. Common hesitation sounds, immediate restarts and some explicit repairs are filtered before grading. Review **German used for grading** to check what changed. The filter can miss repairs or remove intentional repetitions. The original transcript and speech events remain available. **Regrade transcript** in rating history creates a new estimate within the 20-entry history. The model picks a practice focus with a reviewed example.

Whisper can normalize mistakes. Correct only recognition errors. Gemma proposes bands and feedback using the transcript. Python converts those bands to points. Quoted evidence is checked against the transcript, but judgments can still be wrong. Timing and pause counts are descriptive. The model can misinterpret speech or overlook a decision. An optional telc pronunciation mark must come from someone listening to the audio. It is not included in the saved AI subtotal.

This does not simulate the entire exam. Goethe and ÖSD follow-up discussion and module-wide pronunciation, and telc introductions, are outside the current scope. Do not interpret one task as a pass or fail result.

Sources: [Goethe model tasks](https://bfu.goethe.de/b1_mod/sprechen.php), [Goethe score sheet, pp. 46–47](https://www.goethe.de/resources/files/pdf124/b1_modellsatz_erwachsene_11_web311111811111111.pdf), [ÖSD ZB1](https://osd.at/portfolio-item/osd-zertifikat-b1-zb1/), [telc B1 official practice test, pp. 34–35](https://www.telc.net/sprachpruefungen/deutsch/zertifikat-deutsch-telc-deutsch-b1/).

## Privacy and customization

The service listens on 127.0.0.1. Use a trusted personal Mac. Do not expose it through a network proxy. Audio is decoded locally with temporary working files. The browser keeps up to 20 text ratings in local storage. Shadowing progress and up to 50 text attempts live in data/progress.sqlite3. Clear each history in its corresponding view. Use only your own speech or material you have permission to process.

The included course contains original examples. Add personal sentences through Custom text. If editing course.json append new groups and exercises to preserve position-based identifiers. Keep any private course edits out of commits.

Optional shadowing phoneme estimates require PyTorch and transformers 4.57.6 plus config.json, vocab.json and model.safetensors from [q1805 HuBERT German IPA v2](https://huggingface.co/q1805/hubert_large-german-IPA-v2) in an ipa folder. The optional model is CC BY-NC 4.0. It is not needed for exam practice. These estimates are noisy and do not determine the speaking score.

Run `python3 -m unittest -v` for offline rubric tests without a model. MIT covers the project code. External models and tools retain their own licenses, including the [Gemma terms](https://ai.google.dev/gemma/terms).

## Pause log

Sprechzeit measures quiet intervals on the original timeline before trimming long silences for transcription. Pauses of at least 0.60 seconds are logged, and pauses of at least 2 seconds are highlighted. Leading and trailing silence are separate. Each partner reply has its own clock. Replay includes 1.6 seconds of context on each side while the audio is available. The separate log stores timing for 20 transcribed takes in the browser, including unrated takes. Saved ratings keep their own timing. Clear both histories to remove both copies.

The detector uses 20 ms audio energy frames. Noise can hide pauses and quiet words can resemble silence. Repetitions and fillers come from the transcript and may be missed. These are practice signals without automatic point deductions.

## Optional German verbatim mode

After the base installation, run `./setup-verbatim.sh` (tested with Python 3.14 on Apple Silicon). This downloads [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), about 912 MB plus a separate Python environment. No weights are included. The local worker uses the original audio, German verbatim decoding and word alignment. It runs once per speaking take. Shadowing still uses Whisper.

Click a word or possible speech event to replay it, or compare the Whisper reading before grading. The editable transcript defaults to Nano when available and falls back to Whisper otherwise. Simple text patterns flag fillers, immediately repeated phrases, visible cut-offs and possible corrections. They may miss or misclassify events. These labels do not impose point penalties. The speech log stores event types and times. Saved ratings also include the flagged phrases, but no audio.
