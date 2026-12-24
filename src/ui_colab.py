from pathlib import Path
from typing import Dict, List, Optional, Tuple
import tempfile

import ipywidgets as widgets
from IPython.display import Audio, HTML, clear_output, display

from .config import PipelineConfig
from .ingest import YouTubeBlockedError
from .model_resolver import (
    VoiceModelCandidate,
    list_cached_models,
    search_curated_catalog,
    search_huggingface_rvc_models,
)
from .pipeline import build_dataset_and_train_artist, generate_ai_cover


def _extract_uploaded_files(uploader: widgets.FileUpload, dest_dir: Path) -> List[Path]:
    """Handle both ipywidgets v7 (dict) and v8 (tuple of dicts) upload formats."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    val = uploader.value
    if not val:
        return saved

    items = val.values() if isinstance(val, dict) else val
    for info in items:
        name = info.get("metadata", {}).get("name") or info.get("name") or "uploaded_audio.wav"
        content = info["content"]
        out_path = dest_dir / name
        with open(out_path, "wb") as f:
            f.write(bytes(content))
        saved.append(out_path)
    return saved


def launch_colab_ui(repo_root: Optional[Path] = None):
    """Render a native embedded Web UI inside Google Colab using ipywidgets (zero tunnels / zero ban risk)."""
    cfg = PipelineConfig()
    catalog_path = (repo_root or Path.cwd()) / "models_catalog.json"
    tmp_upload_dir = Path(tempfile.mkdtemp(prefix="ai_cover_uploads_"))

    candidate_map: Dict[str, VoiceModelCandidate] = {}

    # ---------------- Header ----------------
    header = HTML(
        """
        <div style="padding:14px 18px;border-radius:10px;background:linear-gradient(135deg,#1e293b,#0f172a);color:#f8fafc;margin-bottom:12px;">
          <h2 style="margin:0 0 4px 0;font-size:20px;">AI Cover Studio (Colab 免費內嵌版)</h2>
          <div style="font-size:13px;color:#cbd5e1;">
            輸入「歌曲連結或音檔」＋「歌手名稱」→ 自動三階段人聲淨化 (BS-Roformer + Karaoke + De-Reverb) → RVC 轉換 → 自動混音輸出
          </div>
        </div>
        """
    )

    # ================ TAB 1: Cover Generator ================
    yt_input = widgets.Text(
        placeholder="貼上 YouTube / YouTube Music 連結（例如 https://music.youtube.com/watch?v=...）",
        description="歌曲連結：",
        layout=widgets.Layout(width="95%"),
        style={"description_width": "90px"},
    )
    song_uploader = widgets.FileUpload(
        accept=".mp3,.wav,.flac,.m4a,.ogg",
        multiple=False,
        description="或上傳音檔",
    )

    artist_input = widgets.Text(
        placeholder="輸入歌手英文或中文名（例如 Taylor Swift, Ado, Jay Chou）",
        description="目標歌手：",
        layout=widgets.Layout(width="68%"),
        style={"description_width": "90px"},
    )
    search_btn = widgets.Button(
        description="搜尋聲音模型",
        button_style="info",
        icon="search",
        layout=widgets.Layout(width="25%"),
    )

    model_dropdown = widgets.Dropdown(
        options=[("請先搜尋歌手，或直接貼上下方模型網址", "")],
        description="選擇模型：",
        layout=widgets.Layout(width="95%"),
        style={"description_width": "90px"},
    )
    direct_url_input = widgets.Text(
        placeholder="（選填）若你已有 Hugging Face / voice-models 的 .zip 直連網址可直接貼上",
        description="自訂模型網址：",
        layout=widgets.Layout(width="95%"),
        style={"description_width": "90px"},
    )

    auto_pitch_cb = widgets.Checkbox(
        value=True,
        description="自動估算音高偏移（推薦；取消勾選即可用手動滑桿微調）",
        indent=False,
    )
    pitch_slider = widgets.IntSlider(
        value=0,
        min=-12,
        max=12,
        step=1,
        description="手動音高：",
        layout=widgets.Layout(width="75%"),
        style={"description_width": "90px"},
    )
    keep_backing_cb = widgets.Checkbox(
        value=True,
        description="保留原曲和聲（Backing Vocals）讓副歌更有層次",
        indent=False,
    )
    lead_gain_slider = widgets.FloatSlider(
        value=0.0, min=-6.0, max=6.0, step=0.5, description="人聲音量(dB)：",
        style={"description_width": "100px"},
    )
    inst_gain_slider = widgets.FloatSlider(
        value=-1.0, min=-6.0, max=6.0, step=0.5, description="伴奏音量(dB)：",
        style={"description_width": "100px"},
    )
    reverb_slider = widgets.FloatSlider(
        value=0.12, min=0.0, max=0.4, step=0.02, description="空間殘響：",
        style={"description_width": "100px"},
    )
    cookies_uploader = widgets.FileUpload(
        accept=".txt",
        multiple=False,
        description="上傳 cookies.txt（若 YT 擋 IP 時使用）",
        layout=widgets.Layout(width="320px"),
    )

    adv_box = widgets.Accordion(
        children=[
            widgets.VBox([
                auto_pitch_cb,
                pitch_slider,
                keep_backing_cb,
                widgets.HBox([lead_gain_slider, inst_gain_slider]),
                reverb_slider,
                cookies_uploader,
            ])
        ]
    )
    adv_box.set_title(0, "進階設定（音高、混音音量、YouTube cookies 備案）")
    adv_box.selected_index = None  # Collapsed by default

    gen_btn = widgets.Button(
        description="開始生成 AI 翻唱",
        button_style="success",
        icon="music",
        layout=widgets.Layout(width="260px", height="42px"),
    )

    log_output = widgets.Output(
        layout=widgets.Layout(
            border="1px solid #cbd5e1",
            padding="10px",
            max_height="240px",
            overflow_y="auto",
            width="95%",
        )
    )
    result_output = widgets.Output()

    def _log(msg: str):
        with log_output:
            print(msg)

    def _refresh_dropdown(query: str = ""):
        candidate_map.clear()
        items: List[VoiceModelCandidate] = []
        items.extend(list_cached_models(cfg.models_cache_dir))
        items.extend(search_curated_catalog(query, catalog_path))
        if query.strip():
            items.extend(search_huggingface_rvc_models(query, log=_log))

        if not items:
            model_dropdown.options = [("找不到現成模型 — 請換關鍵字、貼直連網址，或切換至「訓練新歌手」分頁", "")]
            return

        opts = []
        for idx, c in enumerate(items):
            key = f"cand_{idx}"
            candidate_map[key] = c
            opts.append((c.label, key))
        model_dropdown.options = opts
        model_dropdown.value = opts[0][1]

    def on_search_click(_):
        log_output.clear_output()
        _refresh_dropdown(artist_input.value)

    def on_generate_click(_):
        log_output.clear_output()
        result_output.clear_output()
        gen_btn.disabled = True
        try:
            # Resolve cookies if uploaded
            cookie_files = _extract_uploaded_files(cookies_uploader, tmp_upload_dir / "cookies")
            cookies_path = cookie_files[0] if cookie_files else None

            # Resolve song upload if provided
            song_files = _extract_uploaded_files(song_uploader, tmp_upload_dir / "songs")
            local_audio = song_files[0] if song_files else None

            # Resolve voice model candidate
            if direct_url_input.value.strip():
                cand = VoiceModelCandidate(
                    label="Custom URL",
                    artist_query=artist_input.value.strip() or "custom_artist",
                    source="direct_url",
                    download_url=direct_url_input.value.strip(),
                )
            else:
                key = model_dropdown.value
                if not key or key not in candidate_map:
                    raise ValueError("請先搜尋並選擇一個歌手模型，或貼上模型 .zip 下載網址。")
                cand = candidate_map[key]

            res = generate_ai_cover(
                candidate=cand,
                cfg=cfg,
                yt_url=yt_input.value.strip() or None,
                local_audio_path=local_audio,
                cookies_path=cookies_path,
                pitch=pitch_slider.value,
                auto_pitch=auto_pitch_cb.value,
                keep_backing=keep_backing_cb.value,
                lead_gain_db=lead_gain_slider.value,
                instrumental_gain_db=inst_gain_slider.value,
                reverb_wet=reverb_slider.value,
                log=_log,
            )

            with result_output:
                display(HTML(f"<h4>生成完成：{res.mp3_path.name}</h4>"))
                display(Audio(filename=str(res.mp3_path)))
                dl_btn = widgets.Button(description="下載 MP3 成品", button_style="primary", icon="download")

                def _dl(_):
                    try:
                        from google.colab import files as colab_files
                        colab_files.download(str(res.mp3_path))
                    except Exception:
                        print(f"檔案已儲存於：{res.mp3_path}")

                dl_btn.on_click(_dl)
                display(dl_btn)
                print(f"已同步備份至：{res.mp3_path}")

        except YouTubeBlockedError as e:
            _log(f"⚠️ {e}")
        except Exception as e:
            _log(f"❌ 發生錯誤：{e}")
        finally:
            gen_btn.disabled = False

    search_btn.on_click(on_search_click)
    gen_btn.on_click(on_generate_click)

    # Pre-load cached models on startup
    _refresh_dropdown("")

    tab_cover = widgets.VBox(
        [
            yt_input,
            song_uploader,
            widgets.HBox([artist_input, search_btn], layout=widgets.Layout(width="95%")),
            model_dropdown,
            direct_url_input,
            adv_box,
            gen_btn,
            log_output,
            result_output,
        ],
        layout=widgets.Layout(gap="8px", padding="10px"),
    )

    # ================ TAB 2: Train New Artist (Method B) ================
    train_name = widgets.Text(
        placeholder="輸入新歌手代號（建議英文無空白，例如 MyArtist）",
        description="模型名稱：",
        layout=widgets.Layout(width="90%"),
        style={"description_width": "90px"},
    )
    train_urls = widgets.Textarea(
        placeholder="每行貼上 1 個該歌手的 YouTube / YT Music 連結（建議 3～5 首，約 10～15 分鐘人聲）",
        description="歌曲連結：",
        layout=widgets.Layout(width="90%", height="110px"),
        style={"description_width": "90px"},
    )
    train_uploader = widgets.FileUpload(
        accept=".mp3,.wav,.flac,.m4a",
        multiple=True,
        description="或批次上傳 3～5 首音檔",
    )
    train_epochs = widgets.IntSlider(
        value=250, min=100, max=400, step=50, description="Epochs：",
        style={"description_width": "90px"},
    )
    train_btn = widgets.Button(
        description="開始自動去伴奏並訓練模型（約 25～40 分鐘）",
        button_style="warning",
        icon="cogs",
        layout=widgets.Layout(width="360px", height="40px"),
    )
    train_log = widgets.Output(
        layout=widgets.Layout(
            border="1px solid #cbd5e1",
            padding="10px",
            max_height="260px",
            overflow_y="auto",
            width="95%",
        )
    )

    def _tlog(msg: str):
        with train_log:
            print(msg)

    def on_train_click(_):
        train_log.clear_output()
        train_btn.disabled = True
        try:
            name = train_name.value.strip()
            if not name:
                raise ValueError("請先輸入模型名稱。")
            urls = [u.strip() for u in train_urls.value.splitlines() if u.strip()]
            files = _extract_uploaded_files(train_uploader, tmp_upload_dir / "train_songs")
            cookie_files = _extract_uploaded_files(cookies_uploader, tmp_upload_dir / "cookies")
            cookies_path = cookie_files[0] if cookie_files else None

            build_dataset_and_train_artist(
                artist_name=name,
                cfg=cfg,
                yt_urls=urls,
                local_files=files,
                cookies_path=cookies_path,
                epochs=train_epochs.value,
                log=_tlog,
            )
            _tlog("🎉 訓練完成！切回「生成 AI 翻唱」分頁即可在模型下拉選單中直接使用。")
            _refresh_dropdown("")
        except Exception as e:
            _tlog(f"❌ 訓練失敗：{e}")
        finally:
            train_btn.disabled = False

    train_btn.on_click(on_train_click)

    tab_train = widgets.VBox(
        [
            HTML("<p style='margin:0;color:#475569;'>找不到現成歌手模型時，丟入 3～5 首該歌手的歌曲，系統會自動去伴奏／去殘響並訓練出專屬模型存到你的 Google Drive。</p>"),
            train_name,
            train_urls,
            train_uploader,
            train_epochs,
            train_btn,
            train_log,
        ],
        layout=widgets.Layout(gap="8px", padding="10px"),
    )

    tabs = widgets.Tab(children=[tab_cover, tab_train])
    tabs.set_title(0, "🎵 生成 AI 翻唱")
    tabs.set_title(1, "🎙️ 訓練新歌手模型 (找不到模型時用)")

    display(header, tabs)
