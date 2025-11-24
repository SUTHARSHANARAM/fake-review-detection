# Dataset Folder

Place your prepared dataset here as `final_dataset.csv`.

Recommended columns:
- `review` (or `review_text` / `text` / `content` / `comment`): the review text.
- `label` (or `is_fake` / `target` / `fake`): 1 for fake/spam, 0 for genuine.

The training script `ml/models/train_model.py` will automatically detect these column names.
