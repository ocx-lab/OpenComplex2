"""Run from the repository root with a local oc2_params.pt."""

import opencomplex2 as oc2

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
result = model.predict(protein)
result.save_mmcif("prediction.cif")
print(result.summary())
