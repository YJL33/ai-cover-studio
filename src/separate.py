from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional
import shutil

from .config import PipelineConfig


@dataclass
class SeparatedStems:
    instrumental: Path
    vocals_raw: Path
    lead_vocals: Path
    backing_vocals: Optional[Path]
    dry_lead: Path


def _resolve_output_paths(files: List[str], output_dir: Path) -> List[Path]:
    return [Path(f) if Path(f).is_absolute() else (output_dir / f) for f in files]


def _pick_stem(paths: List[Path], include_tokens: List[str], exclude_tokens: Optional[List[str]] = None) -> Optional[Path]:
    exclude_tokens = exclude_tokens or []
    for p in paths:
        name = p.name.lower()
        if any(tok in name for tok in include_tokens) and not any(ex in name for ex in exclude_tokens):
            return p
    return None


def separate_song_3stage(
    song_wav: Path,
    song_hash: str,
    cfg: PipelineConfig,
    force_rerun: bool = False,
    log: Optional[Callable[[str], None]] = None,
) -> SeparatedStems:
    cache_dir = cfg.stems_cache_dir / song_hash
    inst_target = cache_dir / "instrumental.wav"
    vocals_raw_target = cache_dir / "vocals_raw.wav"
    lead_target = cache_dir / "lead_vocals.wav"
    backing_target = cache_dir / "backing_vocals.wav"
    dry_lead_target = cache_dir / "dry_lead.wav"

    if not force_rerun and inst_target.exists() and dry_lead_target.exists() and lead_target.exists():
        if log:
            log("命中 Google Drive 分離快取！跳過三階段分離（省下約 2～3 分鐘）。")
        return SeparatedStems(
            instrumental=inst_target,
            vocals_raw=vocals_raw_target if vocals_raw_target.exists() else lead_target,
            lead_vocals=lead_target,
            backing_vocals=backing_target if backing_target.exists() else None,
            dry_lead=dry_lead_target,
        )

    from audio_separator.separator import Separator

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = cache_dir / "_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sep = Separator(
        model_file_dir=str(cfg.separator_models_dir),
        output_dir=str(tmp_dir),
        output_format="WAV",
    )

    if log:
        log(f"[1/3] 主唱與伴奏分離 ({cfg.vocal_model})...")
    sep.load_model(model_filename=cfg.vocal_model)
    out1 = _resolve_output_paths(sep.separate(str(song_wav)), tmp_dir)
    vocals_p = _pick_stem(out1, ["(vocals)", "vocals"], exclude_tokens=["instrumental"])
    inst_p = _pick_stem(out1, ["(instrumental)", "instrumental", "no_vocals"])
    if not vocals_p or not inst_p:
        raise RuntimeError(f"Pass 1 分離結果異常：{out1}")
    shutil.move(str(vocals_p), str(vocals_raw_target))
    shutil.move(str(inst_p), str(inst_target))

    if log:
        log(f"[2/3] 去和聲分離主唱 ({cfg.karaoke_model})...")
    sep.load_model(model_filename=cfg.karaoke_model)
    out2 = _resolve_output_paths(sep.separate(str(vocals_raw_target)), tmp_dir)
    lead_p = _pick_stem(out2, ["(vocals)", "vocals"], exclude_tokens=["instrumental"])
    backing_p = _pick_stem(out2, ["(instrumental)", "instrumental"])
    shutil.move(str(lead_p), str(lead_target)) if lead_p else shutil.copy2(str(vocals_raw_target), str(lead_target))
    if backing_p:
        shutil.move(str(backing_p), str(backing_target))

    if log:
        log(f"[3/3] 去除殘響取得乾淨乾聲 ({cfg.dereverb_model})...")
    sep.load_model(model_filename=cfg.dereverb_model)
    out3 = _resolve_output_paths(sep.separate(str(lead_target)), tmp_dir)
    dry_p = _pick_stem(out3, ["(no reverb)", "no_reverb", "noreverb", "dry"]) or _pick_stem(
        out3, ["vocals", "lead"], exclude_tokens=["(reverb)"]
    )
    shutil.move(str(dry_p), str(dry_lead_target)) if dry_p else shutil.copy2(str(lead_target), str(dry_lead_target))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    if log:
        log("三階段人聲淨化完成並已寫入 Google Drive 快取。")

    return SeparatedStems(
        instrumental=inst_target,
        vocals_raw=vocals_raw_target,
        lead_vocals=lead_target,
        backing_vocals=backing_target if backing_target.exists() else None,
        dry_lead=dry_lead_target,
    )
