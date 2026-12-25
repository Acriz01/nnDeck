# Language models, HTTP and MCP

Everything here is off until you switch it on in Settings, and only works on this computer.

## Assistant

The Assistant page talks to any server with the OpenAI chat format, for example LM Studio (`http://127.0.0.1:1234/v1`) or Ollama (`http://127.0.0.1:11434/v1`). The model must support tool calls. It can look things up but cannot start or stop anything.

## MCP

Settings shows a block for the configuration of Claude Desktop, Cursor, LM Studio and other MCP programs. nnDeck has to be open.

## HTTP

```
GET  http://127.0.0.1:47860/api/external/tools
POST http://127.0.0.1:47860/api/external/tools/get_findings
     {"analysis": "20261225-210000-ab12", "case": "case_001"}
Authorization: Bearer <key from Settings>
```

| Tool | Answer |
| --- | --- |
| `list_datasets`, `list_models`, `list_analyses`, `list_jobs` | what there is |
| `get_model_quality` | Dice, lesions found and missed, weakest cases |
| `get_findings` | every lesion with class, volume, diameters, position, confidence |
| `get_computer` | hardware and chosen settings |
| `start_training`, `stop_job` | only when actions are allowed in Settings |

## What leaves nnDeck

Case names, measurements and settings. Never images, original file names, folder paths or DICOM patient fields. Case names are numbers unless you imported a data set with its own file names or linked an existing one. If those names identify patients, do not switch this on for programs that send data to the internet.
