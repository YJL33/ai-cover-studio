# AI Cover Studio (100% 免費 GitHub + Google Colab 版)

輸入「一首歌（YouTube / YT Music 連結或本機音檔）」＋「歌手名稱」，自動在 Google Colab 免費 T4 GPU 上完成三階段人聲淨化、RVC 語音轉換與自動混音，產出高品質 AI 翻唱成品。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YJL33/ai-cover-studio/blob/main/notebooks/AI_Cover_Studio_Colab.ipynb)

## 為什麼選這個架構？
- **100% 免費：** 只需 GitHub + Google 帳號，不需付費 GPU，也不需申請第三方帳號。
- **不踩 Colab 免費版封鎖線：** 透過 Colab 原生 `ipywidgets` 內嵌操作介面，不開 Gradio 公開網址、不架 Ngrok/Tunnel。
- **免手動找 `.pth` / `.index`：** 內建 Hugging Face 歌手模型搜尋器＋Google Drive 永久快取；冷門歌手也可直接切換至「訓練新歌手模型」分頁自動去伴奏並訓練。
- **高品質三階段人聲處理（免裝 UVR / Audacity）：**
  1. `BS-Roformer` 分離人聲與伴奏
  2. `UVR_MDXNET_KARA_2` 抽離和聲，避免合音出現機械音
  3. `Reverb_HQ_By_FoxJoy` 去除空間殘響取得純淨乾聲
  4. `Applio (RVC v2 + RMVPE)` 無介面語音轉換（支援自動音高估算與手動微調，且快取分離結果）
  5. `pedalboard + ffmpeg` 自動人聲後製與母帶混音（320kbps MP3 + WAV）

## 快速開始（3 步驟）
1. 在 GitHub 建立新儲存庫 `ai-cover-studio`（建議設為 Public，才能直接用上方 `Open in Colab` 按鈕一鍵開啟；若設 Private，直接把 `notebooks/AI_Cover_Studio_Colab.ipynb` 上傳到 Colab 即可）。
2. 將本專案所有檔案 push 到該儲存庫。
3. 點擊上方 **Open in Colab** → 切換執行階段為 **T4 GPU** → 依序執行 Cell 1 與 Cell 2 即可開始使用。

## 專案目錄結構
```text
ai-cover-studio/
├── notebooks/
│   └── AI_Cover_Studio_Colab.ipynb   # Google Colab 一鍵啟動筆記本
├── src/
│   ├── config.py                     # 路徑、Drive 快取與模型預設值
│   ├── ingest.py                     # YT/YT Music 下載（含 cookies 備案）與轉檔
│   ├── separate.py                   # audio-separator 三階段人聲分離與快取
│   ├── model_resolver.py             # Hugging Face 歌手模型自動搜尋與下載快取
│   ├── rvc_infer.py                  # Applio CLI 無介面推論與訓練封裝
│   ├── mix.py                        # pedalboard + ffmpeg 自動混音母帶
│   ├── pipeline.py                   # 完整翻唱與訓練流程串接
│   └── ui_colab.py                   # Colab 原生 ipywidgets 網頁操作介面
├── models_catalog.json               # 自訂常用歌手模型書籤
└── requirements.txt
```

## 注意事項
- 若 YouTube 偶爾阻擋 Colab 雲端 IP（出現機器人驗證提示），可改用「直接上傳本機音檔」，或在進階設定上傳 `cookies.txt`。
- 本工具僅供個人非商業娛樂與技術學習用途，請尊重原創音樂與藝人聲音權益。


## Ref
