# nnDeck

English | [繁體中文](README.zh-Hant.md) | [简体中文](README.zh-Hans.md)

**A next-generation automated medical imaging training framework with a graphical user interface.**

Train medical image segmentation models on your own computer, without a command line. Then apply them to new images and get a list of findings: where, how large, how sure.

> **For research only.** nnDeck is not a medical device. Do not base a diagnosis or treatment on its results.

![Viewer showing two structures found in an MRI](docs/viewer.png)

<sub>Image data: Medical Segmentation Decathlon, CC BY-SA 4.0. Shown with a model trained for a few minutes only.</sub>

## What it does

- **Chooses its own settings.** nnDeck looks at your graphics card, memory and images and sets up the training.
- **Shows what went wrong.** The viewer puts the expert's annotation and two models on the same image and sorts cases from worst to best.
- **Counts lesions.** Not only "how much overlap", but how many lesions were found, missed or reported by mistake.
- **Keeps data here.** Nothing is uploaded. Patient names in DICOM files and file names are left out of results.
- **Is open.** Bring your own models, your own PyTorch networks, plugins, or a local language model.

## Start on Windows

You need Windows 10 or 11, 20 GB of free space and, for training, an NVIDIA graphics card with at least 6 GB (8 GB or more is better).

1. Unpack the zip from the releases page.
2. Double-click `nnDeck.exe`. The first start takes a few minutes.
3. On the Home page, press **Download and install** to get the training engine (3 to 5 GB).

Windows may warn about an unknown publisher because the program is not signed. If something does not start, run `nnDeck.exe --details`.

## Start from source

```bash
pip install -r requirements.txt      # Python 3.12
python -m nndeck --browser
```

The engine is installed from the Home page and needs [uv](https://docs.astral.sh/uv/). Linux and macOS are not tested as well as Windows.

## Read more

- [Plan and architecture](docs/plan.zh-Hant.md) (Traditional Chinese)
- [Write a plugin](docs/plugins.md)
- [Use your own network](docs/networks.md)
- [Language models, HTTP and MCP](docs/interfaces.md)
- [Third-party software](THIRD_PARTY.md)

## Known limits of 0.1.0

- Real detection networks are planned. For now lesions are derived from the segmentation.
- Annotations cannot be drawn or corrected inside nnDeck yet.
- DICOM is read as images. DICOM SEG and RTSTRUCT annotations are not supported yet.
- The viewer shows volumes, not single 2D pictures such as PNG.

Written with the help of Claude. MIT License, Copyright (c) 2026 Acriz Lu.
