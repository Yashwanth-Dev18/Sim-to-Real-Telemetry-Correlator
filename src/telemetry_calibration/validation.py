"""Evaluate a frozen candidate on unseen maneuvers without invoking a fitter."""
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .alignment import read_log
from .experiments import clean_signals, generate
from .metrics import CHANNELS, compare, metrics
from .plant_adapter import CONTROL, HELD_OUT, NOMINAL, Experiment, run
from .processing import process

CASES = (("double_lane_change", 3., 401), ("braking_cornering", 6., 402))


def freeze(candidate_path, root):
    """Refuse to mix a new candidate or changed preprocessing with prior results."""
    candidate = json.loads(candidate_path.read_text(encoding="utf8"))
    package = distribution("realtime-vehicle-dynamics-simulator")
    revision = json.loads(package.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    if candidate["plant_commit"] != revision:
        raise ValueError("Simulator revision differs from calibration")
    values = candidate["parameters"]
    fitted = replace(NOMINAL, **{key: values[key] for key in ("Cf", "Cr", "mu")})
    if asdict(fitted) != values or min(fitted.Cf, fitted.Cr, fitted.mu) <= 0:
        raise ValueError("Unexpected parameter changes")
    hashes = {name: sha256(Path(__file__).with_name(name+".py").read_text(
        encoding="utf8").encode()).hexdigest() for name in
        ("alignment", "filters", "processing", "metrics", "sensors", "experiments",
         "plant_adapter", "validation")}
    protocol = json.dumps(dict(candidate=candidate, source_sha256=hashes, cases=CASES),
                          sort_keys=True, indent=2, allow_nan=False)
    root.mkdir(exist_ok=True, parents=True)
    path = root/"frozen.json"
    if path.exists():
        if path.read_text(encoding="utf8") != protocol:
            raise ValueError("Frozen protocol differs. Use a new validation directory.")
    else:
        with path.open("x", encoding="utf8") as stream:
            stream.write(protocol)
    return fitted, candidate["calibration"], revision


def score_pair(before, after):
    """Report signed changes with undefined percentages for zero denominators."""
    left, right = before.set_index("channel"), after.set_index("channel")
    if not left.samples.equals(right.samples):
        raise ValueError("Inconsistent comparison samples")
    result = pd.concat([left[["samples"]], left.drop(columns="samples").add_suffix("_baseline"),
                        right.drop(columns="samples").add_suffix("_candidate")], axis=1)
    for key in ("mae", "rmse"):
        original = left[key]
        result[key+"_improvement_pct"] = 100*(1-right[key]/original.where(original > 1e-12))
    result["rmse_regressed"] = right.rmse > left.rmse
    return result.reset_index()


def evaluate(case, seed, fitted, coefficients, revision, root):
    if case.profile not in HELD_OUT:
        raise ValueError("Expected a held-out maneuver")
    target = root/case.profile
    folder = target/"recording"
    if not folder.exists():
        generate(case, seed, target, held_out=True)
    raw = folder/"raw"
    info = json.loads((raw/"manifest.json").read_text())
    if (info["plant_commit"] != revision or info["seed"] != seed
            or info["experiment"] != json.loads(json.dumps(asdict(case)))):
        raise ValueError("Incompatible recording")
    table, curve, report = process(raw, coefficients)
    controls, gaps = read_log(raw/"controls.csv", "time_s", CONTROL, case.dt_s)
    if gaps or controls.time_s.iloc[0] != 0:
        raise ValueError("Missing control history")
    commands = controls[list(CONTROL)].to_numpy()
    table.to_csv(target/"aligned.csv", index=False)
    curve.to_csv(target/"correlation.csv", index=False)
    (target/"diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    signals, measured, errors = [], [], []
    for label, params in (("baseline", NOMINAL), ("candidate", fitted)):
        t, x, u, _ = run(case, params, commands)
        prediction = clean_signals(x, u, params)
        if not np.isfinite(np.array(list(prediction.values()))).all():
            raise ValueError("Nonfinite simulation")
        stats, residual = compare(table, t, prediction)
        signals.append(prediction)
        measured.append(stats)
        errors.append(residual)
        residual.to_csv(target/f"{label}_residuals.csv", index=False)
        pd.DataFrame(dict(time_s=t, **prediction)).to_csv(target/f"{label}.csv", index=False)
    if not errors[0].isna().equals(errors[1].isna()):
        raise ValueError("Inconsistent residual masks")
    sensor_scores = score_pair(*measured).assign(reference="sensor")

    # Open clean data only after both predictions and sensor scores are complete.
    truth = pd.read_csv(folder/"scoring"/"truth.csv").rename(columns={"r_radps": "yaw_rate_radps"})
    np.testing.assert_allclose(truth.acquisition_s, t, atol=1e-9, rtol=0)
    clean = []
    for prediction in signals:
        rows = []
        for key in CHANNELS:
            _, stats = metrics(truth[key], prediction[key])
            rows.append(dict(channel=key, **stats))
        clean.append(pd.DataFrame(rows))
    clean_scores = score_pair(*clean).assign(reference="clean")
    return pd.concat([sensor_scores, clean_scores], ignore_index=True).assign(maneuver=case.profile)


def validate(candidate_path, root):
    fitted, coefficients, revision = freeze(candidate_path, root)
    results = []
    for profile, angle, seed in CASES:
        case = Experiment(profile, angle, (0., 0., 0., 20., 0., 0.), 8., .01)
        results.append(evaluate(case, seed, fitted, coefficients, revision, root))
    scores = pd.concat(results, ignore_index=True)
    scores.to_csv(root/"scores.csv", index=False)
    return scores


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("outputs/calibration/candidate.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/validation"))
    args = parser.parse_args()
    scores = validate(args.candidate, args.output)
    print(scores[["maneuver", "reference", "channel", "samples", "rmse_baseline",
                  "rmse_candidate", "rmse_improvement_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
