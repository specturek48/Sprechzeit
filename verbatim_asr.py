"""Read 16 kHz int16 mono PCM on stdin and return time-aligned German speech."""

import json
import os
import sys
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false"
)
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def main():
    audio = (
        np.frombuffer(sys.stdin.buffer.read(), dtype="<i2").astype(np.float32) / 32768
    )
    path = str(Path(__file__).parent.resolve() / "verbatim" / "model")
    torch.set_num_threads(6)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    with torch.inference_mode():
        inputs = processor.apply_transcription_request(
            audio, language="de", transcript_mode="verbatim"
        )
        out = model.generate(**inputs, return_alignment_logits=True)
        transcripts = processor.decode(out.sequences, skip_special_tokens=True)
        words = processor.align_word_timestamps(
            transcripts,
            out.alignment_logits,
            inputs["attention_mask"],
            language="de",
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]["chunks"]
        transcript = processor.decode(
            out.sequences,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]
        print(
            json.dumps(
                {
                    "text": transcript,
                    "words": [[w["text"], *map(float, w["timestamp"])] for w in words],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
