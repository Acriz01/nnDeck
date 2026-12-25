# Write a plugin

A plugin is a folder with two files. Copy `plugins/shape_report` and start from there.

`plugin.json`

```json
{ "id": "my_plugin", "api": 1, "version": "1.0", "author": "You",
  "name": {"en": "My plugin"}, "description": {"en": "What it does."} }
```

`id` uses small letters, digits and `_`, and is also the name of the folder. `name` and `description` may be plain text.

`plugin.py` defines any of these functions. They run once per case, after the model.

| Function | What it can do | Return |
| --- | --- | --- |
| `process(ctx)` | correct the segmentation | a new array of the same shape, or nothing |
| `measure(ctx, lesion)` | add values to one lesion | a dict such as `{"roundness": 0.8}` |
| `export(ctx, folder)` | write files for the case into `folder` | nothing |

`ctx` has `case`, `image`, `segmentation`, `confidence` (0 to 1, or `None`), `spacing` in mm, `affine`, `labels`, `lesions` and `language`. Arrays are in x, y, z order. There are no file names and no patient data in it.

Available packages: NumPy, SciPy, SimpleITK, nibabel, pydicom. An error in a plugin is written to the job's details and does not stop the analysis. When `process` changes the result, the model's own version is kept next to it as `case_001_model.nii.gz`.

Install a plugin in Settings, from a zip or a folder. It stays off until it is switched on there. A plugin is a normal program with access to the whole computer, so install only what you trust.
