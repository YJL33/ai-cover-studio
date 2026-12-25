from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple
import json
import re
import shutil
import zipfile
import requests


@dataclass
class VoiceModelCandidate:
    label: str
    artist_query: str
    source: str
    download_url: str
    repo_id: Optional[str] = None
    filename: Optional[str] = None
    pth_path: Optional[Path] = None
    index_path: Optional[Path] = None


def _slugify(text: str) -> str:
    s = re.sub(r"[^\w\-\u4e00-\u9fff]+", "_", text.strip())
    return s.strip("_")[:60] or "voice_model"


def sync_trained_models_from_logs(applio_logs_dir: Path, models_dir: Path) -> None:
    """Sync any trained or checkpointed .pth/.index from Drive applio_logs into models_dir."""
    if not applio_logs_dir.exists():
        return
    for folder in applio_logs_dir.iterdir():
        if not folder.is_dir():
            continue
        pths = sorted(
            [p for p in folder.glob("*.pth") if not p.name.startswith(("G_", "D_"))],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not pths:
            continue
        dest = models_dir / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pths[0], dest / pths[0].name)
        idxs = sorted(folder.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
        if idxs:
            shutil.copy2(idxs[0], dest / idxs[0].name)


def list_cached_models(models_dir: Path, applio_logs_dir: Optional[Path] = None) -> List[VoiceModelCandidate]:
    if applio_logs_dir is not None:
        sync_trained_models_from_logs(applio_logs_dir, models_dir)
    results: List[VoiceModelCandidate] = []
    if not models_dir.exists():
        return results
    for folder in sorted(models_dir.iterdir()):
        if not folder.is_dir():
            continue
        infer_pths = sorted(
            [p for p in folder.rglob("*.pth") if not p.name.startswith(("G_", "D_"))],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not infer_pths:
            continue
        idxs = sorted(folder.rglob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
        results.append(
            VoiceModelCandidate(
                label=f"[Google Drive 已就緒] {folder.name} ({infer_pths[0].name})",
                artist_query=folder.name,
                source="local_cache",
                download_url="",
                pth_path=infer_pths[0],
                index_path=idxs[0] if idxs else None,
            )
        )
    return results


def search_curated_catalog(query: str, catalog_path: Path) -> List[VoiceModelCandidate]:
    if not catalog_path.exists():
        return []
    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    q = query.lower().strip()
    matches = []
    for item in data.get("artists", []):
        url = (item.get("url") or "").strip()
        if not url:
            continue
        haystack = " ".join([item.get("name", "")] + item.get("tags", [])).lower()
        if not q or q in haystack:
            matches.append(
                VoiceModelCandidate(
                    label=f"[精選目錄] {item['name']}",
                    artist_query=item["name"],
                    source="catalog",
                    download_url=url,
                )
            )
    return matches


def search_huggingface_rvc_models(
    artist_query: str,
    max_repos: int = 12,
    max_results: int = 15,
    log: Optional[Callable[[str], None]] = None,
) -> List[VoiceModelCandidate]:
    from huggingface_hub import HfApi

    api = HfApi()
    q = artist_query.strip()
    if not q:
        return []
    if log:
        log(f"正在 Hugging Face 搜尋「{q}」的 RVC 聲音模型...")

    seen_repos = set()
    repos = []
    for search_term in [f"{q} rvc", q]:
        try:
            for m in api.list_models(search=search_term, sort="downloads", direction=-1, limit=max_repos):
                if m.id not in seen_repos:
                    seen_repos.add(m.id)
                    repos.append(m)
        except Exception:
            continue

    candidates: List[VoiceModelCandidate] = []
    q_tokens = [t for t in re.split(r"\s+", q.lower()) if t]

    for repo in repos:
        if len(candidates) >= max_results:
            break
        try:
            files = api.list_repo_files(repo.id)
        except Exception:
            continue

        zip_files = [f for f in files if f.lower().endswith(".zip")]
        for zf in zip_files:
            combined = f"{repo.id}/{zf}".lower()
            if all(tok in combined for tok in q_tokens) or "rvc" in repo.id.lower():
                candidates.append(
                    VoiceModelCandidate(
                        label=f"[HF] {repo.id} / {Path(zf).name}",
                        artist_query=q,
                        source="huggingface",
                        download_url=f"https://huggingface.co/{repo.id}/resolve/main/{zf}",
                        repo_id=repo.id,
                        filename=zf,
                    )
                )
                if len(candidates) >= max_results:
                    break

        if not zip_files:
            pth_files = [
                f for f in files
                if f.lower().endswith(".pth") and not Path(f).name.startswith(("G_", "D_"))
            ]
            if pth_files:
                candidates.append(
                    VoiceModelCandidate(
                        label=f"[HF-PTH] {repo.id} / {Path(pth_files[0]).name}",
                        artist_query=q,
                        source="huggingface",
                        download_url=f"https://huggingface.co/{repo.id}/resolve/main/{pth_files[0]}",
                        repo_id=repo.id,
                        filename=pth_files[0],
                    )
                )

    if log:
        log(f"找到 {len(candidates)} 個候選模型。")
    return candidates


def download_and_extract_model(
    candidate: VoiceModelCandidate,
    models_cache_dir: Path,
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, Optional[Path]]:
    if candidate.source == "local_cache" and candidate.pth_path and candidate.pth_path.exists():
        return candidate.pth_path, candidate.index_path

    folder_name = _slugify(
        f"{candidate.repo_id}_{Path(candidate.filename).stem}"
        if candidate.repo_id and candidate.filename
        else candidate.artist_query
    )
    target_dir = models_cache_dir / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    existing_pths = [p for p in target_dir.rglob("*.pth") if not p.name.startswith(("G_", "D_"))]
    if existing_pths:
        existing_idxs = list(target_dir.rglob("*.index"))
        if log:
            log(f"使用已快取模型：{target_dir.name}")
        return existing_pths[0], (existing_idxs[0] if existing_idxs else None)

    url = candidate.download_url.strip()
    if not url:
        raise ValueError("模型下載連結為空。")
    if log:
        log(f"正在下載聲音模型：{url}")

    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    is_zip = url.lower().split("?")[0].endswith(".zip")
    dl_file = target_dir / ("model.zip" if is_zip else Path(url.split("?")[0]).name)
    with open(dl_file, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    if is_zip:
        if log:
            log("正在解壓縮模型檔...")
        with zipfile.ZipFile(dl_file, "r") as zf:
            zf.extractall(target_dir)
        dl_file.unlink(missing_ok=True)

    pths = [p for p in sorted(target_dir.rglob("*.pth")) if not p.name.startswith(("G_", "D_"))]
    if not pths:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise FileNotFoundError("下載的模型檔中找不到推論用 .pth，請換另一個候選模型。")

    idxs = sorted(target_dir.rglob("*.index"))
    if log:
        log(f"模型就緒：{pths[0].name}" + (f" + {idxs[0].name}" if idxs else "（無 .index 檔，將純用 .pth）"))
    return pths[0], (idxs[0] if idxs else None)
