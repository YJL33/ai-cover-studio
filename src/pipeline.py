from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional
import shutil

from .config import PipelineConfig
from .ingest import prepare_song_input
from .mix import mix_ai_cover
from .model_resolver import VoiceModelCandidate, download_and_extract_model
from .rvc_infer import run_rvc_inference, train_artist_model_headless
from .separate import separate_song_3stage


@dataclass
class CoverResult:
    mp3_path: Path
    wav_path: Path
    song_hash: str
    song_title: str


def generate_ai_cover(
    candidate: VoiceModelCandidate,
    cfg: PipelineConfig,
    yt_url: Optional[str] = None,
    local_audio_path: Optional[Path] = None,
    cookies_path: Optional[Path] = None,
    pitch: int = 0,
    auto_pitch: bool = True,
    keep_backing: bool = True,
    lead_gain_db: float = 0.0,
    instrumental_gain_db: float = -1.0,
    reverb_wet: float = 0.12,
    log: Optional[Callable[[str], None]] = None,
) -> CoverResult:
    work_dir = cfg.root_dir / "_session"
    work_dir.mkdir(parents=True, exist_ok=True)

    song_wav, song_title, song_hash = prepare_song_input(
        work_dir=work_dir,
        yt_url=yt_url,
        local_audio_path=local_audio_path,
        cookies_path=cookies_path,
        log=log,
    )
    stems = separate_song_3stage(song_wav=song_wav, song_hash=song_hash, cfg=cfg, log=log)
    pth_path, index_path = download_and_extract_model(
        candidate=candidate,
        models_cache_dir=cfg.models_cache_dir,
        log=log,
    )

    ai_lead_wav = work_dir / f"{song_hash}_{pth_path.stem}_p{pitch}.wav"
    run_rvc_inference(
        input_wav=stems.dry_lead,
        output_wav=ai_lead_wav,
        pth_path=pth_path,
        index_path=index_path,
        cfg=cfg,
        pitch=pitch,
        auto_pitch=auto_pitch,
        log=log,
    )

    out_base = cfg.outputs_dir / f"{song_title}_by_{pth_path.stem[:30]}"
    out_mp3, out_wav = mix_ai_cover(
        ai_lead_wav=ai_lead_wav,
        instrumental_wav=stems.instrumental,
        backing_wav=stems.backing_vocals,
        output_base_path=out_base,
        cfg=cfg,
        lead_gain_db=lead_gain_db,
        instrumental_gain_db=instrumental_gain_db,
        reverb_wet=reverb_wet,
        keep_backing=keep_backing,
        log=log,
    )
    return CoverResult(mp3_path=out_mp3, wav_path=out_wav, song_hash=song_hash, song_title=song_title)


def build_dataset_and_train_artist(
    artist_name: str,
    cfg: PipelineConfig,
    yt_urls: Optional[List[str]] = None,
    local_files: Optional[List[Path]] = None,
    cookies_path: Optional[Path] = None,
    epochs: int = 150,
    log: Optional[Callable[[str], None]] = None,
):
    work_dir = cfg.root_dir / "_train_prep" / artist_name
    dataset_dir = cfg.datasets_dir / artist_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    inputs = []
    for u in (yt_urls or []):
        if u.strip():
            inputs.append(("url", u.strip()))
    for f in (local_files or []):
        inputs.append(("file", Path(f)))

    for idx, (kind, val) in enumerate(inputs, start=1):
        if log:
            log(f"=== 處理訓練素材 {idx}/{len(inputs)} ===")
        song_wav, title, song_hash = prepare_song_input(
            work_dir=work_dir,
            yt_url=val if kind == "url" else None,
            local_audio_path=val if kind == "file" else None,
            cookies_path=cookies_path,
            log=log,
        )
        stems = separate_song_3stage(song_wav=song_wav, song_hash=song_hash, cfg=cfg, log=log)
        shutil.copy2(stems.dry_lead, dataset_dir / f"{idx:02d}_{title}_dry.wav")

    model_log_dir = cfg.applio_dir / "logs" / artist_name
    if not (model_log_dir / "extracted").exists() and not list(dataset_dir.glob("*.wav")):
        raise ValueError("Google Drive 尚無此歌手的訓練素材，請至少上傳 1～5 首音檔。")

    return train_artist_model_headless(
        model_name=artist_name,
        dataset_dir=dataset_dir,
        cfg=cfg,
        epochs=epochs,
        save_every_epoch=25,
        log=log,
    )
