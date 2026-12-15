"""Sample three structures and recompute the second from the repository root."""

import argparse

import opencomplex2 as oc2

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
args = parser.parse_args()

model = oc2.load_model("oc2_params.pt", device=args.device, compile=args.device == "cuda")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
for frame in model.sample(protein, num_samples=3, seed=7, spread="idp"):
    if frame is not None:
        print(frame.sample_index, frame.spread, frame.metrics.ca_rg)

second = model.predict(protein, seed=7, sample_index=1, spread="idp")
if second is not None:
    print("Recomputed", second.summary())
