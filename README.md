# Kanka-AI

**Kanka-AI** is a lightweight assistant that runs in a Turkish-language command line and stores taught question-and-answer pairs in persistent JSON memory. It vectorizes text using TF-IDF and uses cosine similarity to select the closest match in its memory. Its style retains the playful “cyber shelter / buddy” persona.

## Features

- Turkish terminal interface and friendly assistant personality
- Persistent question-and-answer memory created with the `/öğret` command
- Store code snippets under keywords with the `/kod-ekle` command
- Answer similar questions using TF-IDF and cosine similarity
- Store training data only in the `ai_hafiza.json` file
- Display the date and time; optional green text in the Windows terminal

## Requirements and Installation

- Python 3
- scikit-learn

```bash
pip install scikit-learn
python yapay.py
```

## Commands

| Command | Description | Example |
|---|---|---|
| `/öğret <soru> <cevap>` | Adds a question-and-answer pair to memory. | `/öğret merhaba Merhaba kanka!` |
| `/kod-ekle <anahtar> <kod>` | Stores a code snippet under a keyword. | `/kod-ekle selam print("Merhaba")` |
| `saat` | Displays the current date and time. | `saat` |
| `kapat` | Closes the assistant. | `kapat` |

`exit` and `quit` can also be used to exit. Entries are written to the `ai_hafiza.json` file in the same directory as the script.

## Example Usage

First, teach the assistant a few facts:

```text
👤 Utku: /öğret merkez nerede Toplanma noktası okul bahçesidir.
🤖 Kanka-AI: Cyber memory updated! 'merkez' has been saved, buddy!
👤 Utku: merkez
🤖 Kanka-AI: The meeting point is the schoolyard.
```

Similar questions are also compared with the training questions in memory. If no answer is found, the assistant responds in its cyber-shelter style. You can also retrieve code stored with `/kod-ekle` later by entering its keyword.
