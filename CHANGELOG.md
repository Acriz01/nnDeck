# Changelog

## 0.1.0 (2026-12-25)

First version. Research preview.

- Start by double-click on Windows; Python and the training engine are set up inside the folder.
- Training settings chosen from the graphics card and memory. Stop and resume at any epoch.
- Data sets from NIfTI, MHA and NRRD pairs or existing nnU-Net data sets. File names replaced by numbers.
- Analysis of NIfTI, MHA, NRRD and DICOM series without patient data in the results.
- Findings per lesion: position, volume, diameters, confidence. Scores per lesion: found, missed, false alarms, FROC.
- Viewer with annotation and two models side by side, three planes and 3D.
- Import and export of nnU-Net models; import of own PyTorch networks with a check before training.
- Read-only links to existing nnU-Net folders.
- Plugins, assistant for local language models, HTTP interface and MCP server.
- Traditional Chinese, Simplified Chinese and English.
