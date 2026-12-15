"""PAD-UFES-20 metadata matching: img_id with or without '.png', images in subfolders, a row without image,
lesion ids that repeat across patients (they are made patient-specific)."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tpv.data.prepare_derm import load_pad_tables

with tempfile.TemporaryDirectory() as d:
    pad = Path(d) / "pad"
    (pad / "imgs" / "part1").mkdir(parents=True)
    rows = []
    for i in range(6):
        iid = f"PAT_{i // 2}_{i % 2}_{i}"
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(pad / "imgs" / "part1" / f"{iid}.png")
        rows.append({"patient_id": f"PAT_{i // 2}", "lesion_id": i % 2, "img_id": iid + (".png" if i % 2 else ""),
                     "diagnostic": "NEV", "biopsed": "True"})
    rows.append({"patient_id": "PAT_9", "lesion_id": 1, "img_id": "PAT_9_1_99.png", "diagnostic": "MEL", "biopsed": "True"})
    pd.DataFrame(rows).to_csv(pad / "metadata.csv", index=False)
    pub, lab, paths, chk = load_pad_tables(pad, min_images=1)
    assert len(pub) == 6 and len(paths) == 6, len(pub)
    assert chk["pad_metadata_rows_without_image"] == 1
    assert chk["pad_identifiers"]["lesion_ids_used_by_several_patients"] == 2
    assert pub["lesion_id"].nunique() == 6          # patient-specific lesion ids
    assert "diagnostic" not in pub.columns and "biopsed" not in pub.columns
    try:
        load_pad_tables(pad)                         # default minimum 2,000 images must stop the run
        raise AssertionError("too few images were accepted")
    except RuntimeError:
        pass
print("PAD-UFES-20 matching checks passed")
