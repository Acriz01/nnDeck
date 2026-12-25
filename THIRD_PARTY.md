# Third-party software

nnDeck itself is under the MIT License. It uses the following work of others.

| Part | License | How it is used |
| --- | --- | --- |
| [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) 2.9.2 | Apache-2.0 | training engine, downloaded unchanged on first use |
| [PyTorch](https://pytorch.org) | BSD-3-Clause | downloaded on first use |
| [NiiVue](https://github.com/niivue/niivue) 0.69.0 | BSD-2-Clause | viewer, included with one change (see `tools/build_viewer.py`) |
| [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next) | OFL-1.1 | font, included |
| [uv](https://github.com/astral-sh/uv) 0.14.0 | MIT or Apache-2.0 | included in the release zip, sets up Python |
| [proxy_tools](https://pypi.org/project/proxy_tools/) 0.1.0 | MIT | included as a ready-made package |
| FastAPI, nibabel, pydicom, MCP Python SDK | MIT | downloaded on first start |
| NumPy, SciPy, Uvicorn, HTTPX, psutil, pywebview | BSD-3-Clause | downloaded on first start |
| SimpleITK | Apache-2.0 | downloaded on first start |

Please cite nnU-Net when you publish results: Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H.
(2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18(2),
203-211.

Trained models keep the license of the data and weights they were made from. Many public medical data sets do not allow
commercial use. Check this before you share or sell a model.
