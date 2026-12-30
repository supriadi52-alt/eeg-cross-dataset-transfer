"""Folders. Set the environment variables before running; every script is run from the working folder.

EEG_DATA    folder that holds the raw datasets (one sub-folder per dataset, see README)
LABRAM_DIR  clone of https://github.com/935963004/LaBraM with checkpoints/labram-base.pth
"""

import os
from pathlib import Path

DATA = Path(os.environ.get("EEG_DATA", "data/raw"))
LABRAM = Path(os.environ.get("LABRAM_DIR", "LaBraM"))
