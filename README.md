# LLM Translation

This repository contains a local Sanskrit-to-English translation project using a custom transformer model.

## Files

- `app.py` - Main local inference script for running the production transformer.
- `llmtranslation.py` - Additional Python module for translation-related functionality.
- `README.md` - Project overview and usage instructions.
- `.gitignore` - Ignore local model weights, tokenizer files, and Python cache.

## Usage

1. Install requirements:

```bash
pip install torch
```

2. Run the translation app:

```bash
python app.py
```

3. Enter a Sanskrit sentence when prompted.
4. Enter `q` to exit.

## Notes

- The production app uses `production_skt_tokenizer.pkl`, `production_eng_tokenizer.pkl`, and `production_sanskrit_transformer.pt`.
- The tokenizers and weights are not included in the git repository by default.
