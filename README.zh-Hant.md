# nnDeck

[English](README.md) | 繁體中文 | [简体中文](README.zh-Hans.md)

**具備圖形化介面的下一代自動化醫療影像訓練架構。**

在自己的電腦上訓練醫療影像分割模型，不用打指令。訓練好之後拿來分析新影像，直接列出每個病灶的位置、大小和信心分數。

> **僅供研究使用。** nnDeck 不是醫療器材，結果不能直接用來診斷或決定治療。

![檢視畫面：在磁振造影中找到的兩個結構](docs/viewer.png)

<sub>影像資料：Medical Segmentation Decathlon，CC BY-SA 4.0。圖中的模型只練了幾分鐘。</sub>

## 可以做什麼

- **自動設定。** 依照顯示卡、記憶體和你的影像決定所有訓練參數。
- **看得出錯在哪。** 專家標註和兩個模型疊在同一張影像上，病例從成績最差的排起。
- **一顆一顆算。** 除了重疊程度，還會列出找到幾顆、漏掉幾顆、誤報幾顆。
- **資料不外流。** 影像不會上傳，結果裡不含 DICOM 的病人姓名和原始檔名。
- **可以擴充。** 能匯入自己的模型、自己寫的 PyTorch 網路、外掛，也能接本機的大語言模型。

## 在 Windows 上使用

需要 Windows 10 或 11、20 GB 以上的空間。訓練需要 6 GB 以上的 NVIDIA 顯示卡，建議 8 GB 以上。

1. 把 zip 解壓縮。
2. 雙擊 `nnDeck.exe`。第一次開啟需要幾分鐘。
3. 在首頁按「下載並安裝」，取得訓練引擎（3 到 5 GB）。

程式沒有簽章，Windows 可能會警告「不明的發行者」。如果打不開，可以執行 `nnDeck.exe --details` 看詳細訊息。

## 從原始碼執行

```bash
pip install -r requirements.txt      # Python 3.12
python -m nndeck --browser
```

訓練引擎一樣在首頁安裝，需要先裝 [uv](https://docs.astral.sh/uv/)。Linux 和 macOS 的測試沒有 Windows 完整。

## 更多說明

- [方案與架構](docs/plan.zh-Hant.md)
- [寫外掛](docs/plugins.md)（英文）
- [使用自己的網路](docs/networks.md)（英文）
- [大語言模型、HTTP 與 MCP](docs/interfaces.md)（英文）
- [使用到的第三方軟體](THIRD_PARTY.md)（英文）

## 0.1.0 的限制

- 真正的偵測網路還在規劃，目前的病灶是從分割結果換算出來的。
- 還不能在 nnDeck 裡畫標註或修改標註。
- DICOM 只能讀影像，還不支援 DICOM SEG 和 RTSTRUCT 標註。
- 檢視功能只支援立體影像，不支援 PNG 之類的單張圖片。

本專案使用 Claude 協助撰寫。MIT 授權，Copyright (c) 2026 Acriz Lu。
