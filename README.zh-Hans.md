# nnDeck

[English](README.md) | [繁體中文](README.zh-Hant.md) | 简体中文

**具备图形化界面的下一代自动化医疗影像训练架构。**

在自己的电脑上训练医疗影像分割模型，不用输入命令。训练好之后拿来分析新影像，直接列出每个病灶的位置、大小和信心分数。

> **仅供研究使用。** nnDeck 不是医疗器械，结果不能直接用来诊断或决定治疗。

![查看画面：在磁共振中找到的两个结构](docs/viewer.png)

<sub>影像数据：Medical Segmentation Decathlon，CC BY-SA 4.0。图中的模型只练了几分钟。</sub>

## 可以做什么

- **自动设置。** 根据显卡、内存和你的影像决定所有训练参数。
- **看得出错在哪。** 专家标注和两个模型叠在同一张影像上，病例从成绩最差的排起。
- **一颗一颗算。** 除了重叠程度，还会列出找到几颗、漏掉几颗、误报几颗。
- **数据不外流。** 影像不会上传，结果里不含 DICOM 的病人姓名和原始文件名。
- **可以扩展。** 能导入自己的模型、自己写的 PyTorch 网络、插件，也能接本机的大语言模型。

## 在 Windows 上使用

需要 Windows 10 或 11、20 GB 以上的空间。训练需要 6 GB 以上的 NVIDIA 显卡，建议 8 GB 以上。

1. 把 zip 解压缩。
2. 双击 `nnDeck.exe`。第一次打开需要几分钟。
3. 在首页按“下载并安装”，取得训练引擎（3 到 5 GB）。

程序没有签名，Windows 可能会警告“未知发布者”。如果打不开，可以运行 `nnDeck.exe --details` 看详细信息。

## 从源代码运行

```bash
pip install -r requirements.txt      # Python 3.12
python -m nndeck --browser
```

训练引擎同样在首页安装，需要先装 [uv](https://docs.astral.sh/uv/)。Linux 和 macOS 的测试没有 Windows 完整。

## 更多说明

- [方案与架构](docs/plan.zh-Hant.md)（繁体中文）
- [写插件](docs/plugins.md)（英文）
- [使用自己的网络](docs/networks.md)（英文）
- [大语言模型、HTTP 与 MCP](docs/interfaces.md)（英文）
- [使用到的第三方软件](THIRD_PARTY.md)（英文）

## 0.1.0 的限制

- 真正的检测网络还在规划，目前的病灶是从分割结果换算出来的。
- 还不能在 nnDeck 里画标注或修改标注。
- DICOM 只能读影像，还不支持 DICOM SEG 和 RTSTRUCT 标注。
- 查看功能只支持立体影像，不支持 PNG 之类的单张图片。

本项目使用 Claude 协助编写。MIT 许可证，Copyright (c) 2026 Acriz Lu。
