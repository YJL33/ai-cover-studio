from pathlib import Path
from typing import Callable, Optional, Tuple
import subprocess
import numpy as np
import soundfile as sf

from .config import PipelineConfig


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _load_stereo_44k(path: Path, target_sr: int = 44100) -> np.ndarray:
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    if sr != target_sr:
        tmp = path.with_suffix(".44k.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-ar", str(target_sr), "-ac", "2", str(tmp)],
            check=True,
            capture_output=True,
        )
        data, _ = sf.read(str(tmp), always_2d=True, dtype="float32")
        tmp.unlink(missing_ok=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return data


def mix_ai_cover(
    ai_lead_wav: Path,
    instrumental_wav: Path,
    output_base_path: Path,
    cfg: PipelineConfig,
    backing_wav: Optional[Path] = None,
    lead_gain_db: Optional[float] = None,
    backing_gain_db: Optional[float] = None,
    instrumental_gain_db: Optional[float] = None,
    reverb_wet: Optional[float] = None,
    keep_backing: Optional[bool] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, Path]:
    """Apply studio vocal chain (HPF, Compressor, subtle Reverb, Limiter) via pedalboard
    and blend with backing vocals + instrumental, exporting both WAV and 320kbps MP3.
    """
    from pedalboard import Compressor, HighpassFilter, Limiter, Pedalboard, Reverb

    if log:
        log("正在進行自動人聲後製（HPF / 壓縮 / 空間殘響）與母帶混音...")

    sr = 44100
    lead = _load_stereo_44k(ai_lead_wav, sr)
    inst = _load_stereo_44k(instrumental_wav, sr)

    wet = reverb_wet if reverb_wet is not None else cfg.reverb_wet_level
    board = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=85.0),
            Compressor(threshold_db=-16.0, ratio=3.0, attack_ms=5.0, release_ms=100.0),
            Reverb(
                room_size=cfg.reverb_room_size,
                damping=0.5,
                wet_level=wet,
                dry_level=1.0 - (wet * 0.4),
            ),
            Limiter(threshold_db=-1.0),
        ]
    )
    # pedalboard expects shape (channels, samples)
    lead_fx = board(lead.T, sr).T

    # Align lengths safely
    tracks = [lead_fx, inst]
    use_backing = (keep_backing if keep_backing is not None else cfg.keep_backing_vocals) and backing_wav and backing_wav.exists()
    backing = _load_stereo_44k(backing_wav, sr) if use_backing else None
    if backing is not None:
        tracks.append(backing)

    max_len = max(t.shape[0] for t in tracks)

    def _pad(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] < max_len:
            return np.pad(arr, ((0, max_len - arr.shape[0]), (0, 0)))
        return arr

    l_gain = _db_to_linear(lead_gain_db if lead_gain_db is not None else cfg.lead_gain_db)
    i_gain = _db_to_linear(instrumental_gain_db if instrumental_gain_db is not None else cfg.instrumental_gain_db)
    b_gain = _db_to_linear(backing_gain_db if backing_gain_db is not None else cfg.backing_gain_db)

    mixed = _pad(lead_fx) * l_gain + _pad(inst) * i_gain
    if backing is not None:
        mixed = mixed + _pad(backing) * b_gain

    # Master limiter & peak safety normalization (-1 dBFS)
    master_board = Pedalboard([Limiter(threshold_db=-1.0)])
    mixed = master_board(mixed.T, sr).T
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)

    output_base_path.parent.mkdir(parents=True, exist_ok=True)
    out_wav = output_base_path.with_suffix(".wav")
    out_mp3 = output_base_path.with_suffix(".mp3")

    sf.write(str(out_wav), mixed, sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(out_wav), "-b:a", "320k", str(out_mp3)],
        check=True,
        capture_output=True,
    )

    if log:
        log(f"混音輸出完成：{out_mp3.name}")
    return out_mp3, out_wav
