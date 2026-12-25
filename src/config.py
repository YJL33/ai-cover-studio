from dataclasses import dataclass, field
from pathlib import Path
import os


def detect_drive_root() -> Path:
    """Use Google Drive for persistent cache when mounted in Colab; fallback to local ./work."""
    colab_drive = Path("/content/drive/MyDrive")
    if colab_drive.exists():
        return colab_drive / "ai_cover_studio"
    return Path(os.environ.get("AI_COVER_WORKDIR", "./work")).resolve()


@dataclass
class PipelineConfig:
    root_dir: Path = field(default_factory=detect_drive_root)
    applio_dir: Path = field(default_factory=lambda: Path(os.environ.get("APPLIO_DIR", "/content/Applio")))

    # 4B High-Quality 3-stage separation models
    vocal_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    karaoke_model: str = "UVR_MDXNET_KARA_2.onnx"
    dereverb_model: str = "Reverb_HQ_By_FoxJoy.onnx"

    # RVC Inference defaults
    f0_method: str = "rmvpe"
    index_rate: float = 0.75
    volume_envelope: float = 0.25
    protect: float = 0.33

    # Audio mixing defaults (in dB)
    lead_gain_db: float = 0.0
    backing_gain_db: float = -3.0
    instrumental_gain_db: float = -1.0
    reverb_room_size: float = 0.18
    reverb_wet_level: float = 0.12
    keep_backing_vocals: bool = True

    @property
    def models_cache_dir(self) -> Path:
        p = self.root_dir / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def applio_logs_dir(self) -> Path:
        p = self.root_dir / "applio_logs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def separator_models_dir(self) -> Path:
        p = self.root_dir / "separator_models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def stems_cache_dir(self) -> Path:
        p = self.root_dir / "stems_cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def outputs_dir(self) -> Path:
        p = self.root_dir / "outputs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def datasets_dir(self) -> Path:
        p = self.root_dir / "datasets"
        p.mkdir(parents=True, exist_ok=True)
        return p
