# AI Cover Studio (100% 免費 GitHub + Google Colab 版)

輸入「歌曲（YouTube 連結或本機音檔）」＋「歌手名稱」，在 Google Colab 免費 T4 GPU 上完成三階段人聲淨化、RVC 語音轉換與自動混音，產出高品質 AI 翻唱。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YJL33/ai-cover-studio/blob/main/notebooks/AI_Cover_Studio_Colab.ipynb)

## 特色與已內建修復
- **100% 免費、零 Tunnel 封鎖：** 使用 Colab 原生 `ipywidgets` 內嵌操作介面，不開 Gradio 公開網址或 Ngrok。
- **Google Drive 永久保存與斷點續訓：** `/content/Applio/logs` 自動連結至 Google Drive（`ai_cover_studio/applio_logs`），每 25 Epoch 即時存檔；就算 Colab 中途斷線，重連後輸入相同模型名稱直接接續訓練，不遺失進度。
- **已自動處理 Colab Python 3.13 / 新版 PyTorch 相容性：** Cell 1 自動移除衝突的 `torchvision`、補丁 `@torch.jit.script`，並自動下載 `core.py prerequisites` 預訓練底模。
- **高品質三階段人聲淨化與自動混音：** `BS-Roformer` → `MDX-Net Karaoke` → `Reverb_HQ_By_FoxJoy` → `Applio (RMVPE)` → `pedalboard + ffmpeg`。

## 使用步驟
1. 點擊上方 **Open in Colab** → 切換執行階段為 **T4 GPU**。
2. 執行 **Cell 1**（掛載 Drive、安裝環境與全部自動修復）。
3. 執行 **Cell 2** 啟動內嵌操作介面，上傳音檔或貼上連結即可生成翻唱或訓練專屬歌手模型。
