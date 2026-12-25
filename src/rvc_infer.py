from pathlib import Path
from typing import Callable, List, Optional, Tuple
import shutil
import subprocess
import sys

from .config import PipelineConfig
from .model_resolver import sync_trained_models_from_logs


def _get_applio_python(applio_dir: Path) -> str:
    venv_py = applio_dir / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _run_stream(cmd: List[str], cwd: Path, log: Optional[Callable[[str], None]] = None) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
            if log and any(k in line.lower() for k in ("epoch", "saving", "saved", "completed", "error", "traceback", "failed")):
                log(line)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError("\n".join(tail[-20:]))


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
    core_py = cfg.applio_dir / "core.py"
    if not core_py.exists():
        raise FileNotFoundError(f"找不到 Applio ({core_py})。請先執行 Colab 第 1 格安裝環境。")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    py_bin = _get_applio_python(cfg.applio_dir)

    cmd = [
        py_bin, "core.py", "infer",
        "--input-path", str(input_wav),
        "--output-path", str(output_wav),
        "--pth-path", str(pth_path),
        "--index-path", str(index_path) if index_path else "",
        "--pitch", str(int(pitch)),
        "--index-rate", str(index_rate if index_rate is not None else cfg.index_rate),
        "--volume-envelope", str(cfg.volume_envelope),
        "--protect", str(protect if protect is not None else cfg.protect),
        "--f0-method", cfg.f0_method,
        "--split-audio",
    ]
    if auto_pitch:
        cmd.append("--proposed-pitch")

    if log:
        mode_desc = "自動估算音高" if auto_pitch else f"音高偏移 {pitch:+d} 半音"
        log(f"正在執行 RVC 語音轉換（RMVPE, {mode_desc}）...")

    _run_stream(cmd, cwd=cfg.applio_dir, log=log)
    if not output_wav.exists():
        raise RuntimeError("Applio 推論結束但未產出轉換音檔。")
    if log:
        log("RVC 語音轉換完成。")
    return output_wav


def train_artist_model_headless(
    model_name: str,
    dataset_dir: Path,
    cfg: PipelineConfig,
    epochs: int = 150,
    batch_size: int = 8,
    sample_rate: int = 48000,
    save_every_epoch: int = 25,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, Optional[Path]]:
    core_py = cfg.applio_dir / "core.py"
    if not core_py.exists():
        raise FileNotFoundError(f"找不到 Applio ({core_py})，請先執行安裝儲存格。")

    py_bin = _get_applio_python(cfg.applio_dir)
    model_log_dir = cfg.applio_dir / "logs" / model_name

    if not (model_log_dir / "extracted").exists():
        prep_steps = [
            (
                "[訓練 1/4] 音檔前處理與切片 (Preprocess)",
                [py_bin, "core.py", "preprocess", "--model-name", model_name, "--dataset-path", str(dataset_dir), "--sample-rate", str(sample_rate)],
            ),
            (
                "[訓練 2/4] 提取 RMVPE 音高與特徵 (Extract)",
                [py_bin, "core.py", "extract", "--model-name", model_name, "--f0-method", "rmvpe", "--sample-rate", str(sample_rate), "--gpu", "0"],
            ),
            (
                "[訓練 3/4] 建立音色檢索索引 (Index)",
                [py_bin, "core.py", "index", "--model-name", model_name, "--index-algorithm", "Auto"],
            ),
        ]
        for title, cmd in prep_steps:
            if log:
                log(title)
            _run_stream(cmd, cwd=cfg.applio_dir, log=log)
    else:
        if log:
            log("✅ 偵測到 Google Drive 上已有切片與特徵，直接接續訓練！")

    if log:
        log(f"[訓練 4/4] 啟動訓練（目標 {epochs} Epochs，每 {save_every_epoch} Epoch 即時存檔進 Drive）...")

    train_cmd = [
        py_bin, "core.py", "train",
        "--model-name", model_name,
        "--total-epoch", str(epochs),
        "--batch-size", str(batch_size),
        "--sample-rate", str(sample_rate),
        "--save-every-epoch", str(save_every_epoch),
        "--save-only-latest",
        "--gpu", "0",
    ]
    try:
        _run_stream(train_cmd, cwd=cfg.applio_dir, log=log)
    finally:
        sync_trained_models_from_logs(cfg.applio_logs_dir, cfg.models_cache_dir)

    dest_dir = cfg.models_cache_dir / model_name
    pths = sorted(
        [p for p in dest_dir.glob("*.pth") if not p.name.startswith(("G_", "D_"))],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    idxs = sorted(dest_dir.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pths:
        raise FileNotFoundError(f"訓練結束但在 {dest_dir} 找不到 .pth 檔。")

    if log:
        log(f"🎉 專屬模型已永久儲存至 Google Drive：{dest_dir}")
    return pths[0], (idxs[0] if idxs else None)
