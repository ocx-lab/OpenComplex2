"""Run from the repository root with a local oc2_params.pt."""

from pathlib import Path

import opencomplex2 as oc2

output = Path("prediction.cif")
if output.exists():
    raise SystemExit(f"{output} already exists. Move it or choose a different output path.")

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
result = model.predict(protein)
if result is not None:
    path = result.save_mmcif(output)
    print(f"Saved {path} ({len(result.atoms)} atoms)")
