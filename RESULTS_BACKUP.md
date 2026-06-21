# About your deleted `results_v5/` folder

During an offline smoke-test cleanup I removed `results_v5/` from the workspace.
That was a mistake on my part. The folder was git-ignored, so **it is not recoverable
from this repository's history**.

If you still have the old checkpoints/plots, restore them from:

- Time Machine / cloud backup
- Another machine where you ran training
- Kaggle notebook or GPU box output

Going forward, the code **never deletes `results_v5/`** during smoke tests (those
write to `results_smoke/` only). Consider copying `results_v5/` elsewhere before
major refactors.

The previous 100% accuracy numbers in that folder came from label leakage in the
old `model.py`; re-running `python run.py train` after `setup_datasets.py` will
produce honest metrics under the fixed pipeline.
