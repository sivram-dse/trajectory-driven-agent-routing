"""Train the routing bundle.
  python scripts/train_router.py --source synthetic                          # mechanism demo ONLY (labelled SYNTHETIC)
  python scripts/train_router.py --source real_pilot --data D --pilot P       # exploratory, 50 pilot tasks
  python scripts/train_router.py --source real_main  --data D --main M --pilot P
Real sources require spaCy, complete trajectories with matching metadata, and record full provenance in the bundle."""
import argparse, sys
sys.path.insert(0, "src")
from router.bundle import save_bundle, train_bundle
from router.config import CFG
from router.experiments import Study
from router.features import RegexNLP, SpacyNLP
from router.integrity import IntegrityError, provenance_summary

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["synthetic", "real_pilot", "real_main"], default="synthetic")
ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--main"); ap.add_argument("--pilot")
ap.add_argument("--n", type=int, default=700)
ap.add_argument("--main-limit", type=int, help="real_main reduced scope (D-032): first N stream tasks")
a = ap.parse_args()
out = a.out or {"synthetic": "models/demo_bundle.pkl", "real_pilot": "models/real_pilot_bundle.pkl",
                "real_main": "models/real_main_bundle.pkl"}[a.source]
try:
    if a.source == "synthetic":
        from router.synthetic import synthetic_study_inputs
        try:
            nlp, kind = SpacyNLP(), "spacy"
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: spaCy unavailable ({type(e).__name__}); synthetic demo uses approximate regex features.")
            nlp, kind = RegexNLP(), "regex"
        tasks, labels, outs, pos, pilot = synthetic_study_inputs(a.n, CFG.n_pilot, CFG.seed)
        b = train_bundle(Study(tasks, labels, outs, pos, pilot, nlp), a.source, kind)
    else:
        from router.real import load_real_study, provenance_for
        if not (a.data and a.pilot) or (a.source == "real_main" and not a.main):
            sys.exit("real sources need --data and --pilot (and --main for real_main)")
        study, reports = load_real_study(a.data, a.main, a.pilot, a.source, main_limit=a.main_limit)
        b = train_bundle(study, a.source, "spacy", provenance=provenance_for(study, reports, a.source, "spacy"))
except IntegrityError as e:
    sys.exit(f"TRAINING REFUSED: {e}")
save_bundle(b, out)
print(f"saved {out}: source={b.source} nlp={b.nlp_kind} W={b.w} lambda={b.lam} mu={b.mu} train_tasks={b.n_train_tasks}")
print("provenance:", provenance_summary(b.provenance))
if b.source == "synthetic":
    print("NOTE: trained on SYNTHETIC trajectories. Routing choices demonstrate the mechanism only.")
