"""Build one contact sheet per label value, for checking the labels by eye.

Fix a wrong label by editing its filename's entry in the labels JSON, then run this again.
"""
import json
import sys
from pathlib import Path

sys.path.append("src")
from contact_sheet import create_sprite_sheet
from dataset import COLORS
from dataset import DETAILS

IMAGES = Path("images/mushroom")
LABELS = Path("images/mushroom_labels.json")
SHEETS = Path("images/by_label")

CHOICES = {
    "color": COLORS,
    "detail": DETAILS,
}


def make_sheets(labels):
    SHEETS.mkdir(parents=True, exist_ok=True)

    for attribute, values in CHOICES.items():
        for value in values:
            sheet = SHEETS / f"{attribute}_{value.replace(' ', '_')}.png"
            # Remove the old sheet so a value with no images left doesn't keep a stale one
            sheet.unlink(missing_ok=True)
            # Skip images removed since they were labeled
            paths = [
                IMAGES / name
                for name, label in labels.items()
                if label.get(attribute) == value and (IMAGES / name).exists()
            ]
            if paths:
                create_sprite_sheet(paths, sheet, cols=12, show_filenames=True)


if __name__ == "__main__":
    make_sheets(json.loads(LABELS.read_text()))
