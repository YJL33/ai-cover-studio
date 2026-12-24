import hashlib
import re
import subprocess
from pathlib import Path
from typing import Callable, Optional, Tuple


class YouTubeBlockedError(RuntimeError):
    """Raised when YouTube blocks a cloud/Colab IP with bot verification."""


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\-\u4e00-\u9fff ]+", "", name).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:60] or "song"


def compute_file_hash(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def normalize_to_wav(input_path: Path, output_wav: Path, sample_rate: int = 44100) -> Path:
    """Convert any audio format to 44.1kHz stereo 16-bit PCM WAV via ffmpeg."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg 轉檔失敗: {res.stderr[-400:]}")
    return output_wav


def download_youtube_audio(
    url: str,
    dest_dir: Path,
    cookies_path: Optional[Path] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, str]:
    """Download best audio from YouTube or YouTube Music via yt-dlp."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if log:
        log(f"正在從 YouTube / YT Music 下載音訊...")

    # First fetch title cleanly
    title_cmd = ["yt-dlp", "--no-playlist", "--get-title", url]
    if cookies_path and cookies_path.exists():
        title_cmd.extend(["--cookies", str(cookies_path)])

    title_res = subprocess.run(title_cmd, capture_output=True, text=True)
    if title_res.returncode != 0:
        err = (title_res.stderr or "") + (title_res.stdout or "")
        if "Sign in to confirm" in err or "bot" in err.lower() or "429" in err:
            raise YouTubeBlockedError(
                "YouTube 阻擋了目前的雲端 IP（機器人驗證）。"
                "請改用「直接上傳本機音檔」，或在進階設定上傳 cookies.txt 後重試。"
            )
        raise RuntimeError(f"無法讀取 YouTube 連結：{err[-300:]}")

    raw_title = title_res.stdout.strip().splitlines()[0] if title_res.stdout.strip() else "yt_song"
    safe_title = _sanitize_name(raw_title)

    out_template = str(dest_dir / f"{safe_title}.%(ext)s")
    dl_cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "-o",
        out_template,
        url,
    ]
    if cookies_path and cookies_path.exists():
        dl_cmd.extend(["--cookies", str(cookies_path)])

    dl_res = subprocess.run(dl_cmd, capture_output=True, text=True)
    if dl_res.returncode != 0:
        err = (dl_res.stderr or "") + (dl_res.stdout or "")
        if "Sign in to confirm" in err or "bot" in err.lower() or "429" in err:
            raise YouTubeBlockedError(
                "YouTube 阻擋了目前的雲端 IP（機器人驗證）。"
                "請改用「直接上傳本機音檔」，或在進階設定上傳 cookies.txt 後重試。"
            )
        raise RuntimeError(f"yt-dlp 下載失敗：{err[-400:]}")

    wav_path = dest_dir / f"{safe_title}.wav"
    if not wav_path.exists():
        candidates = sorted(dest_dir.glob(f"{safe_title}.*"))
        if not candidates:
            raise FileNotFoundError("下載完成但找不到輸出音檔。")
        wav_path = normalize_to_wav(candidates[0], wav_path)

    if log:
        log(f"下載完成：{raw_title}")
    return wav_path, safe_title


def prepare_song_input(
    work_dir: Path,
    yt_url: Optional[str] = None,
    local_audio_path: Optional[Path] = None,
    cookies_path: Optional[Path] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, str, str]:
    """Ingest either a local uploaded file or a YT/YT Music URL into a normalized 44.1kHz WAV.

    Returns:
        (normalized_wav_path, safe_song_title, song_hash)
    """
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if local_audio_path and Path(local_audio_path).exists():
        src = Path(local_audio_path)
        safe_title = _sanitize_name(src.stem)
        if log:
            log(f"使用本機上傳音檔：{src.name}")
        norm_wav = normalize_to_wav(src, raw_dir / f"{safe_title}_norm.wav")
    elif yt_url and yt_url.strip():
        dl_wav, safe_title = download_youtube_audio(
            yt_url.strip(), raw_dir, cookies_path=cookies_path, log=log
        )
        norm_wav = normalize_to_wav(dl_wav, raw_dir / f"{safe_title}_norm.wav")
    else:
        raise ValueError("請提供 YouTube / YT Music 連結，或上傳一個音檔。")

    song_hash = compute_file_hash(norm_wav)
    return norm_wav, safe_title, song_hash
