from pathlib import Path
from typing import Callable, Optional, Tuple
import shutil
import subprocess
import sys

from .config import PipelineConfig


def _get_applio_python(applio_dir: Path) -> str:
    venv_py = applio_dir / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def run_rvc_inference(
    input_wav: Path,
    output_wav: Path,
    pth_path: Path,
    index_path: Optional[Path],
    cfg: PipelineConfig,
    pitch: int = 0,
    auto_pitch: bool = False,
    index_rate: Optional[float] = None,
    protect: Optional[float] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """Run headless RVC voice conversion via Applio's Click CLI (`core.py infer`)."""
    core_py = cfg.applio_dir / "core.py"
    if not core_py.exists():
        raise FileNotFoundError(
            f"找不到 Applio ({core_py})。請先執行 Colab 第 1 格安裝環境。"
        )

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    py_bin = _get_applio_python(cfg.applio_dir)

    cmd = [
        py_bin,
        "core.py",
        "infer",
        "--input-path",
        str(input_wav),
        "--output-path",
        str(output_wav),
        "--pth-path",
        str(pth_path),
        "--index-path",
        str(index_path) if index_path else "",
        "--pitch",
        str(int(pitch)),
        "--index-rate",
        str(index_rate if index_rate is not None else cfg.index_rate),
        "--volume-envelope",
        str(cfg.volume_envelope),
        "--protect",
        str(protect if protect is not None else cfg.protect),
        "--f0-method",
        cfg.f0_method,
        "--split-audio",
    ]
    if auto_pitch:
        cmd.append("--proposed-pitch")

    if log:
        mode_desc = "自動估算音高" if auto_pitch else f"音高偏移 {pitch:+d} 半音"
        log(f"正在執行 RVC 語音轉換（RMVPE, {mode_desc}）...")

    res = subprocess.run(cmd, cwd=str(cfg.applio_dir), capture_output=True, text=True)
    if res.returncode != 0 or not output_wav.exists():
        err_tail = (res.stderr or res.stdout or "")[-600:]
        raise RuntimeError(f"Applio RVC 推論失敗：\n{err_tail}")

    if log:
        log("RVC 語音轉換完成。")
    return output_wav


def train_artist_model_headless(
    model_name: str,
    dataset_dir: Path,
    cfg: PipelineConfig,
    epochs: int = 250,
    batch_size: int = 8,
    sample_rate: int = 48000,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, Optional[Path]]:
    """Method B Fallback: Headless Applio training pipeline (preprocess -> extract -> index -> train)."""
    core_py = cfg.applio_dir / "core.py"
    if not core_py.exists():
        raise FileNotFoundError(f"找不到 Applio ({core_py})，請先執行安裝儲存格。")

    py_bin = _get_applio_python(cfg.applio_dir)

    steps = [
        (
            "[訓練 1/4] 音檔前處理與切片 (Preprocess)",
            [
                py_bin, "core.py", "preprocess",
                "--model-name", model_name,
                "--dataset-path", str(dataset_dir),
                "--sample-rate", str(sample_rate),
            ],
        ),
        (
            "[訓練 2/4] 提取 RMVPE 音高與特徵 (Extract)",
            [
                py_bin, "core.py", "extract",
                "--model-name", model_name,
                "--f0-method", "rmvpe",
                "--sample-rate", str(sample_rate),
                "--gpu", "0",
            ],
        ),
        (
            "[訓練 3/4] 建立音色檢索索引 (Index)",
            [
                py_bin, "core.py", "index",
                "--model-name", model_name,
                "--index-algorithm", "Auto",
            ],
        ),
        (
            f"[訓練 4/4] 開始訓練 RVC 模型 ({epochs} Epochs，約需 20～40 分鐘)...",
            [
                py_bin, "core.py", "train",
                "--model-name", model_name,
                "--total-epoch", str(epochs),
                "--batch-size", str(batch_size),
                "--sample-rate", str(sample_rate),
                "--save-every-epoch", "50",
                "--save-only-latest",
                "--gpu", "0",
            ],
        ),
    ]

    for title, cmd in steps:
        if log:
            log(title)
        res = subprocess.run(cmd, cwd=str(cfg.applio_dir), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"{title} 失敗：\n{(res.stderr or res.stdout)[-600:]}")

    # Copy trained inference weights & index into persistent Drive models cache
    applio_log_dir = cfg.applio_dir / "logs" / model_name
    pths = sorted(
        [p for p in applio_log_dir.glob("*.pth") if not p.name.startswith(("G_", "D_"))],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    idxs = sorted(applio_log_dir.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pths:
        raise FileNotFoundError(f"訓練結束但在 {applio_log_dir} 找不到 .pth 檔。")

    dest_dir = cfg.models_cache_dir / model_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_pth = dest_dir / pths[0].name
    shutil.copy2(pths[0], final_pth)

    final_idx = None
    if idxs:
        final_idx = dest_dir / idxs[0].name
        shutil.copy2(idxs[0], final_idx)

    if log:
        log(f"專屬模型訓練完成並已永久儲存至：{dest_dir}")
    return final_pth, final_idx
