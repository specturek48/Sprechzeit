"""Optional local literal transcription for B1 recordings."""

import json
import re
import subprocess
from pathlib import Path


def markers(words):
    norm = [re.sub(r"[^a-zäöüß]", "", w[0].lower()) for w in words]
    found = []

    def add(kind, i, j):
        found.append(
            dict(
                kind=kind,
                start=words[i][1],
                end=words[j - 1][2],
                phrase=" ".join(w[0] for w in words[i:j]),
            )
        )

    previous_end = 0
    for i, token in enumerate(norm):
        if re.fullmatch(r"(?:ä+h*m*|ö+h*m+|u+h+m*|h+m+|mm+)", token):
            add("Filler", i, i + 1)
        if re.search(r"[a-zäöüß][-‐‑]$", words[i][0], re.I):
            add("Cut-off", i, i + 1)
        if token in (
            "nein",
            "quatsch",
            "beziehungsweise",
            "vielmehr",
            "korrektur",
        ) or norm[i : i + 2] in (["ich", "meine"], ["besser", "gesagt"]):
            add("Possible correction", max(i - 2, 0), min(i + 4, len(words)))
        if not token or i < previous_end:
            continue
        for size in range(min(6, (len(norm) - i) // 2), 0, -1):
            if (
                norm[i : i + size] == norm[i + size : i + 2 * size]
                and words[i + size][1] - words[i + size - 1][2] < 4
            ):
                previous_end = i + 2 * size
                add("Repeat", i, previous_end)
                break
    return sorted(found, key=lambda v: v["start"])


def enrich(raw, sample):
    sample["engine"] = "Whisper Turbo"
    interpreter = Path("verbatim/env/bin/python")
    if (
        not interpreter.exists()
        or not Path("verbatim/model/model.safetensors").exists()
    ):
        return sample
    try:
        job = subprocess.run(
            [str(interpreter), "verbatim_asr.py"],
            input=raw,
            capture_output=True,
            check=True,
            timeout=210,
        )
        data = json.loads(job.stdout)
        words = data["words"]
        if not words or not data["text"].strip():
            raise ValueError("Empty result")
        events = markers(words)
        sample.update(
            engine="Cohere Transcribe 2 Nano · verbatim",
            comparison=sample["text"],
            text=data["text"],
            words=words,
            events=events,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        subprocess.SubprocessError,
    ):
        sample["fallback"] = True
    return sample
