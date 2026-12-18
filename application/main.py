"""Command-line entry point of the hotel booking application (CSE382, City Hotel H2).

  python main.py export --task regression|classification
        Save the frozen tuned models to models/ and check that each saved model reproduces the report exactly.
        Regression writes the ADR models; classification writes the LightGBM cancellation model (threshold,
        input schema and training fingerprints). Needed once before predicting or starting the app.

  python main.py models [--task regression|classification]
        List the saved models with their test scores.

  python main.py predict --task regression|classification --model <id> --input bookings.csv [--output out.csv]
        Predict for every booking in a CSV (the raw H2.csv format works as it is). Regression predicts ADR;
        classification predicts the probability that the booking is canceled and flags it at the saved threshold.
        If the file still has the real target column (ADR / IsCanceled), the scores against it are printed too.

  python main.py predict --task regression --model linear_regression --booking "{\\"LeadTime\\": 30, \\"Adults\\": 2}"
        Predict one booking given as JSON; fields left out take the typical (training median / most common) value.

  python main.py serve [--port 8000]
        Start the web application, then open http://127.0.0.1:8000 in a browser.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from backend.core import predictor  # noqa: E402

EXPORTERS = {"regression": "regression/export.py", "classification": "classification/src/step7_export.py",
             "clustering": ["general clustering/export_for_app.py", "clustering/export.py"]}  # K-Means/GMM, DBSCAN/agglomerative


def cmd_export(args):
    script = EXPORTERS.get(args.task)
    if not script:
        sys.exit(f"Export for '{args.task}' is not available.")
    extra = []
    if args.task == "classification":
        for flag, value in (("--variant", args.variant), ("--threshold", args.threshold),
                            ("--artifact-dir", args.artifacts), ("--data", args.data), ("--out", args.out)):
            if value is not None:
                extra += [flag, str(value)]
    import runpy
    argv = sys.argv
    for one in (script if isinstance(script, list) else [script]):
        for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
            del sys.modules[name]  # each folder has its own "src" package
        sys.argv = [str(APP_DIR.parent / one), *extra]
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        finally:
            sys.argv = argv


def cmd_models(args):
    for task in ([args.task] if args.task else predictor.TASKS):
        try:
            entries = predictor.models(task)
        except predictor.NotExportedError:
            entries = []
        print(f"{task}: {len(entries)} saved model(s)")
        for m in entries:
            t = m.get("test") or {}
            if task == "classification":
                has_test = t.get("roc_auc") is not None and t.get("status") != "pending_final_audit"
                metrics = t if has_test else (m.get("cv") or {})
                split_label = "test" if has_test else "cv"
                roc = f"{metrics['roc_auc']:.3f}" if metrics.get("roc_auc") is not None else "n/a"
                f1 = f"{metrics['f1']:.3f}" if metrics.get("f1") is not None else "n/a"
                brier = f"{metrics['brier']:.3f}" if metrics.get("brier") is not None else "n/a"
                print(f"  {m['id']:20s} {m['name']} ({m['variant']})  {split_label} ROC-AUC {roc}  "
                      f"F1 {f1}  Brier {brier}  "
                      f"threshold {m.get('threshold', 0.5):.3f}")
            else:
                print(f"  {m['id']:20s} {m['name']} ({m['variant']})  test MAE €{t.get('MAE', float('nan')):.2f}  "
                      f"RMSE €{t.get('RMSE', float('nan')):.2f}  R² {t.get('R2', float('nan')):.3f}")


def _predict_classification(args):
    info = predictor.model_info(args.task, args.model)
    thr = predictor.threshold(args.task, args.model)
    if args.booking:
        booking = json.loads(args.booking)
        prob, filled = predictor.predict_one(args.task, args.model, booking)
        label = "Canceled" if prob >= thr else "Not canceled"
        print(f"Prediction: {label}   probability {prob:.4f} (threshold {thr:.4f})   ({info['name']}, {info['variant']})")
        if filled:
            print(f"Typical values used for: {', '.join(filled)}")
        return
    if not args.input:
        sys.exit("Give --input file.csv or --booking '{...}'.")
    data = pd.read_csv(args.input, skipinitialspace=True)
    prob, X = predictor.predict(args.task, args.model, data)
    out = data.copy()
    out[f"Predicted cancellation probability ({info['name']}, {info['variant']})"] = prob.round(4)
    out[f"Predicted IsCanceled ({info['name']}, {info['variant']})"] = (prob >= thr).astype(int)
    output = Path(args.output) if args.output else Path(args.input).with_name(Path(args.input).stem + "_predictions.csv")
    out.to_csv(output, index=False)
    print(f"Predicted {len(prob):,} bookings with {args.model}: {int((prob >= thr).sum()):,} flagged as likely to "
          f"cancel ({100 * float((prob >= thr).mean()):.1f}%), mean probability {prob.mean():.4f}")
    for col, values in predictor.unknown_values(args.task, X, args.model).items():
        print(f"Note: {col} has value(s) never seen in training: {', '.join(values[:5])}")
    target = predictor.schema(args.task, args.model).get("target", "IsCanceled")
    if target in data.columns:
        s = predictor.classification_scores(pd.to_numeric(data[target], errors="coerce"), prob, thr)
        if s.get("rows"):
            roc_auc = f"{s['ROC_AUC']:.3f}" if s.get("ROC_AUC") is not None else "n/a"
            print(f"Against the file's {target} column ({s['rows']:,} rows): ROC-AUC {roc_auc}  F1 {s['F1']:.3f}  "
                  f"precision {s['Precision']:.3f}  recall {s['Recall']:.3f}  Brier {s['Brier']:.3f}")
    print(f"Written: {output}")


def cmd_predict(args):
    try:
        if args.task == "classification":
            return _predict_classification(args)
        if args.booking:
            booking = json.loads(args.booking)
            value, filled = predictor.predict_one(args.task, args.model, booking)
            info = predictor.model_info(args.task, args.model)
            print(f"Predicted ADR: €{value:.2f}   ({info['name']}, {info['variant']}; "
                  f"typically within ±€{info['test']['MAE']:.2f} on the test bookings)")
            if filled:
                print(f"Typical values used for: {', '.join(filled)}")
            return
        if not args.input:
            sys.exit("Give --input file.csv or --booking '{...}'.")
        data = pd.read_csv(args.input, skipinitialspace=True)
        pred, X = predictor.predict(args.task, args.model, data)
        out = data.copy()
        out["Predicted ADR"] = pred.round(2)
        output = Path(args.output) if args.output else Path(args.input).with_name(Path(args.input).stem + "_predictions.csv")
        out.to_csv(output, index=False)
        print(f"Predicted {len(pred):,} bookings with {args.model}: mean €{pred.mean():.2f}, "
              f"min €{pred.min():.2f}, max €{pred.max():.2f}")
        unknown = predictor.unknown_values(args.task, X, args.model)
        for col, values in unknown.items():
            print(f"Note: {col} has value(s) never seen in training: {', '.join(values[:5])}")
        if "ADR" in data.columns:
            s = predictor.scores(pd.to_numeric(data["ADR"], errors="coerce"), pred)
            print(f"Against the file's ADR column ({s['rows']:,} rows): MAE €{s['MAE']:.2f}  RMSE €{s['RMSE']:.2f}  "
                  f"R² {s['R2']:.3f}  bias {s['Bias']:+.2f}")
        print(f"Written: {output}")
    except (predictor.InputError, predictor.NotExportedError, json.JSONDecodeError) as e:
        sys.exit(str(e))


def cmd_serve(args):
    import uvicorn
    print(f"Hotel Analytics running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    uvicorn.run("backend.server:app", host=args.host, port=args.port, reload=args.reload, app_dir=str(APP_DIR))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="City Hotel booking demand: saved-model export and prediction.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export", help="save the frozen tuned models to models/")
    p.add_argument("--task", default="regression", choices=["regression", "classification", "clustering"])
    p.add_argument("--variant", help="classification: model id from the artifact manifest (default: the trained one)")
    p.add_argument("--threshold", type=float, help="classification: probability cutoff (default: from the manifest)")
    p.add_argument("--artifacts", help="classification: artifact folder written by serve.py train")
    p.add_argument("--data", help="classification: development training split (default data/processed/train.csv)")
    p.add_argument("--out", help="classification: destination folder (default models/classification)")
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("models", help="list saved models")
    p.add_argument("--task", choices=["regression", "classification", "clustering"])
    p.set_defaults(func=cmd_models)
    p = sub.add_parser("predict", help="predict with a saved model")
    p.add_argument("--task", default="regression", choices=["regression", "classification"])
    p.add_argument("--model", required=True, help="model id, e.g. random_forest or lgbm_tuned")
    p.add_argument("--input", help="CSV of bookings")
    p.add_argument("--output", help="where to write the predictions CSV")
    p.add_argument("--booking", help="one booking as JSON")
    p.set_defaults(func=cmd_predict)
    p = sub.add_parser("serve", help="start the web application")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true", help="restart automatically when code changes (development)")
    p.set_defaults(func=cmd_serve)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
