import hashlib
import re
import subprocess
from pathlib import Path
from typing import Callable, Optional, Tuple


class YouTubeBlockedError(RuntimeError):
    """Raised when YouTube blocks or region-locks a cloud/Colab IP."""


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
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ac", "2", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(output_wav),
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
    dest_dir.mkdir(parents=True, exist_ok=True)
    if log:
        log("正在從 YouTube / YT Music 下載音訊...")

    cmd = [
        "yt-dlp", "--no-playlist", "-f", "bestaudio/best",
        "-x", "--audio-format", "wav", "--audio-quality", "0",
        "-o", str(dest_dir / "%(id)s.%(ext)s"), url,
    ]
    if cookies_path and cookies_path.exists():
        cmd.extend(["--cookies", str(cookies_path)])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err = (res.stderr or "") + (res.stdout or "")
        if any(k in err.lower() for k in ("sign in to confirm", "bot", "unavailable", "429")):
            raise YouTubeBlockedError(
                "YouTube 阻擋或鎖區了目前的美國雲端 IP。請改用「直接上傳本機音檔」，或在進階設定上傳 cookies.txt。"
            )
        raise RuntimeError(f"yt-dlp 下載失敗：{err[-400:]}")

    wavs = sorted(dest_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wavs:
        raise FileNotFoundError("下載完成但找不到輸出音檔。")
    safe_title = _sanitize_name(wavs[0].stem)
    if log:
        log(f"下載完成：{wavs[0].name}")
    return wavs[0], safe_title


def prepare_song_input(
    work_dir: Path,
    yt_url: Optional[str] = None,
    local_audio_path: Optional[Path] = None,
    cookies_path: Optional[Path] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, str, str]:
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

    return norm_wav, safe_title, compute_file_hash(norm_wav)
