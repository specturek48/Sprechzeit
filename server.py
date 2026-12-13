import base64
import difflib
import functools
import json
import os
import re
import subprocess as sp
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.chdir(Path(__file__).parent)
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HOME=str(Path("cache").resolve()),
    PATH="/opt/homebrew/bin:" + os.environ["PATH"],
)
port = int(os.getenv("SPRECH_PORT", "17639"))
host = f"127.0.0.1:{port}"
url = "http://" + host
lock = threading.Lock()


def run(*a):
    return sp.run(a, check=True, capture_output=True, timeout=240).stdout


@functools.lru_cache(maxsize=60)
def voice(text, speed, clip=None):
    if clip:
        data = Path("clips", clip + ".pcm").read_bytes()
        if speed == 155:
            return data
        ratio = {120: "0.8", 95: "0.6"}[speed]
        return sp.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-af",
                "atempo=" + ratio,
                "-f",
                "s16le",
                "-",
            ],
            input=data,
            capture_output=True,
            check=True,
        ).stdout
    with tempfile.TemporaryDirectory() as d:
        p = d + "/voice.aiff"
        run("say", "-v", "Anna", "-r", str(speed), "-o", p, "--", text)
        return convert(Path(p).read_bytes())


def convert(audio):
    return sp.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-t",
            "420",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ],
        input=audio,
        capture_output=True,
        check=True,
        timeout=20,
    ).stdout


@functools.cache
def engine():
    import torch
    from transformers import HubertForCTC

    torch.set_num_threads(5)
    return (
        torch,
        HubertForCTC.from_pretrained("ipa", local_files_only=True).eval(),
        {v: k for k, v in json.load(open("ipa/vocab.json")).items()},
    )


def phones(data):
    if len(data) > 32000 * 18:
        import numpy as np

        parts = []
        while len(data) > 32000 * 18:
            frames = (
                np.frombuffer(data[: 32000 * 17], dtype="<i2")
                .astype(float)
                .reshape(-1, 800)
            )
            end = (240 + int(np.argmin((frames[240:] ** 2).mean(axis=1)))) * 1600 + 800
            parts.append(phones(data[:end]))
            data = data[end:]
        return " ".join(parts + [phones(data)])
    torch, m, v = engine()
    x = torch.frombuffer(bytearray(data), dtype=torch.int16).float()
    x = (x - x.mean()) / (x.std() + 1e-5)
    with torch.inference_mode():
        ids = m(x[None]).logits.argmax(-1)[0].unique_consecutive().tolist()
    return "".join(v.get(i, "") for i in ids if i < 66).replace("|", " ").strip()


@functools.lru_cache(maxsize=60)
def reference(text, clip):
    return phones(voice(text, 155, clip))


def transcribe(audio, detailed=False):
    import numpy as np

    try:
        raw = convert(audio)
    except sp.CalledProcessError:
        raise ValueError(
            "Could not decode audio. Try a WAV, MP3, M4A or WebM recording."
        )
    if len(raw) >= 420 * 32000:
        raise ValueError("Use a recording shorter than seven minutes.")
    x = np.frombuffer(raw, dtype="<i2").astype(float)
    frames = x[: len(x) // 320 * 320].reshape(-1, 320)
    level = np.sqrt((frames**2).mean(axis=1))
    active = np.where(level > max(55, level.max(initial=0) * 0.035))[0]
    if len(active) < 6:
        raise ValueError("Too little speech. Check your microphone and try again.")
    # Shorten long silences only in the analysis copy.
    keep = np.zeros(len(level), bool)
    for i in active:
        keep[max(0, i - 12) : i + 13] = True
    data = frames[keep].astype("<i2").tobytes()

    import wave

    with tempfile.TemporaryDirectory() as d:
        # Decode short windows at the quietest phrase breaks to prevent skipped clauses.
        paths = []
        rest = data
        while rest:
            end = len(rest)
            if end > 32000 * 22:
                frames = (
                    np.frombuffer(rest[: 32000 * 21], dtype="<i2")
                    .astype(float)
                    .reshape(-1, 160)
                )
                power = np.convolve((frames**2).mean(axis=1), np.ones(18), mode="same")
                end = (1300 + int(np.argmin(power[1300:2080]))) * 320
            path = d + "/take" + str(len(paths)) + ".wav"
            paths.append(path)
            with wave.open(path, "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(rest[:end])
            rest = rest[end:]
        args = ["whisper-cli", "-m", "whisper.bin", "-l", "de", "-nt", "-np", *paths]
        try:
            heard = run(*args)
        except sp.CalledProcessError:
            heard = run(*args, "-ng")
    heard = " ".join(heard.decode().split())
    import re

    if not re.search(r"[a-zA-ZäöüÄÖÜß]", heard):
        raise ValueError("No clear words detected. Please try again.")
    from delivery import timing

    sample = dict(
        text=heard,
        seconds=round(len(raw) / 32000, 2),
        timing=timing(level, len(raw) / 32000),
    )
    if detailed:
        from speech_detail import enrich

        enrich(raw, sample)
    return sample, data


def analyze(audio, text, clip):
    sample, data = transcribe(audio)
    heard = sample["text"]
    if not Path("ipa/model.safetensors").exists():
        return dict(heard=heard, ref="", actual="", changes=[])
    ref = reference(text, clip)
    actual = phones(data)
    clean = lambda s: re.sub("[ ˈˌ]", "", s)
    a, b = map(clean, [ref, actual])
    cmp = difflib.SequenceMatcher(None, a, b, autojunk=False)
    changes = [
        (a[i:j], b[k:l])
        for op, i, j, k, l in cmp.get_opcodes()
        if op == "replace" and j - i == l - k == 1
    ]
    return dict(
        heard=heard,
        ref=ref,
        actual=actual,
        changes=changes if cmp.ratio() > 0.52 else [],
    )


tips = {
    "œ": "For short ö as in möchte, start with the vowel in Bett. Keep your tongue there and round your lips. Practise können, möchte, zwölf.",
    "ø": "For long ö, hold the vowel in See and round your lips without moving your tongue. Practise schön and hören.",
    "y": "For ü, say a long German i and round your lips while keeping your tongue forward. Practise Tür, früh and Bücher.",
    "ç": "For the soft ch in ich, start with the tongue position for a German j as in ja. Let air flow through without turning your voice on. Practise ich, mich, dich.",
    "x": "For ch in auch, let air pass through a narrow gap at the back of your mouth. Keep your tongue relaxed. Practise auch, Buch and acht.",
    "ʃ": "For sch, round your lips slightly and make a steady sh sound. Try Schule, then the start of Straße.",
    "ŋ": "For ng, lift the back of your tongue and let the sound flow through your nose. In lang, stop before adding a separate g.",
    "ʊ": "Keep the u in Mutter short and relaxed. Compare it with the longer, closer vowel in Mut.",
    "ɪ": "Keep the i short and relaxed as in bitten. Compare it with the longer, closer vowel in bieten.",
    "ɛ": "For the short open vowel in Bett, keep your lips unrounded and your jaw slightly open. Try Bett and nett.",
    "ə": "For a weak final e as in bitte, relax your tongue and keep the last vowel very short.",
    "ː": "Listen for a held vowel in the reference. Compare the long vowel in bieten with the short vowel in bitten.",
}


def tutor(d):
    heard = d["actual"]
    key = next((k for k in tips if k in d["ref"] and k not in heard), None) or next(
        (k for k in tips if k in d["ref"]), None
    )
    return dict(
        tip=tips.get(
            key,
            "Play the model at 0.8×. Tap once on the loudest syllable of each main word. Keep the same beats as you repeat the sentence at normal speed.",
        )
    )


clips = {
    r["clip"]: r["de"]
    for g in json.loads(Path("course.json").read_text())
    for r in g["rows"]
    if r["clip"]
}
from progress import attempt, progress


class Handler(BaseHTTPRequestHandler):
    def reply(self, b, mime="application/json", code=200):
        if isinstance(b, dict):
            b = json.dumps(b).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.headers.get("Host") != host:
            return self.send_error(403)
        if self.path in ("/", "/shadow"):
            return self.reply(
                Path("index.html").read_bytes(), "text/html; charset=utf-8"
            )
        if self.path == "/sprechen":
            return self.reply(
                Path("sprechen.html").read_bytes(), "text/html; charset=utf-8"
            )
        if self.path == "/course.json":
            return self.reply(Path("course.json").read_bytes())
        if self.path == "/health":
            return self.reply(dict(app="Sprechzeit"))
        self.send_error(404)

    def do_POST(self):
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin") != url
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.send_error(403)
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n < 24000000:
            return self.send_error(413)
        try:
            d = json.loads(self.rfile.read(n))
            if self.path == "/partner":
                from rater import partner

                return self.reply(partner(d))
            if self.path == "/rate":
                from rater import grade

                return self.reply(grade(d))
            if self.path == "/transcribe":
                with lock:
                    return self.reply(
                        transcribe(base64.b64decode(d["audio"]), detailed=True)[0]
                    )
            if self.path == "/progress":
                return self.reply(progress(d))
            text = d["target"].strip()
            if not 0 < len(text) <= (2500 if d.get("clip") else 200) or "[[" in text:
                raise ValueError("Use 1–200 characters of plain German.")
            clip = d.get("clip")
            if clip is not None and clips.get(clip) != text:
                raise ValueError("Clip and text do not match.")
            with lock:
                if self.path == "/voice":
                    return self.reply(
                        voice(text, int(d["speed"]), clip), "application/octet-stream"
                    )
                if self.path == "/analyze":
                    r = analyze(base64.b64decode(d["audio"]), text, clip)
                    try:
                        r["saved"] = attempt(d, r)
                    except Exception:
                        r["saved"] = None
                    return self.reply(r)
                if self.path == "/coach":
                    return self.reply(tutor(d))
            self.send_error(404)
        except ValueError as e:
            self.reply(dict(error=str(e)), code=400)
        except Exception as e:
            print(type(e), getattr(e, "stderr", b"")[-350:], flush=True)
            self.reply(
                dict(error="Local processing failed. Try again or restart Sprechzeit."),
                code=500,
            )


if __name__ == "__main__":
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        if json.load(urllib.request.urlopen(url + "/health"))["app"] == "Sprechzeit":
            sp.run(["open", url + ("/sprechen" if "--exam" in sys.argv else "")])
            sys.exit()
        raise
    print("Sprechzeit • " + url + " • Press Control-C to quit.", flush=True)
    if "--quiet" not in sys.argv:
        sp.Popen(["open", url + ("/sprechen" if "--exam" in sys.argv else "")])
    import signal

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if Path("ipa/model.safetensors").exists():
        threading.Thread(target=engine, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
