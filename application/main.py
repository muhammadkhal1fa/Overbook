"""Command-line entry point of the hotel booking application (CSE382, City Hotel H2).

  python main.py export --task regression
        Save the frozen tuned ADR models (Random Forest, Linear Regression) to models/ and check that each saved
        model reproduces its test script's predictions exactly. Needed once before predicting or starting the app.

  python main.py models [--task regression]
        List the saved models with their test scores.

  python main.py predict --task regression --model random_forest --input bookings.csv [--output predictions.csv]
        Predict ADR for every booking in a CSV (the raw H2.csv format works as it is). If the file has an ADR column,
        MAE / RMSE / R² against it are printed too.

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


def cmd_export(args):
    if args.task != "regression":
        sys.exit(f"Export for '{args.task}' is not available yet (only regression).")
    import runpy
    runpy.run_path(str(APP_DIR.parent / "regression" / "export.py"), run_name="__main__")


def cmd_models(args):
    for task in ([args.task] if args.task else predictor.TASKS):
        try:
            entries = predictor.models(task)
        except predictor.NotExportedError:
            entries = []
        print(f"{task}: {len(entries)} saved model(s)")
        for m in entries:
            t = m.get("test", {})
            print(f"  {m['id']:20s} {m['name']} ({m['variant']})  test MAE €{t.get('MAE', float('nan')):.2f}  "
                  f"RMSE €{t.get('RMSE', float('nan')):.2f}  R² {t.get('R2', float('nan')):.3f}")


def cmd_predict(args):
    try:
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
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("models", help="list saved models")
    p.add_argument("--task", choices=["regression", "classification", "clustering"])
    p.set_defaults(func=cmd_models)
    p = sub.add_parser("predict", help="predict with a saved model")
    p.add_argument("--task", default="regression", choices=["regression", "classification"])
    p.add_argument("--model", required=True, help="model id, e.g. random_forest or linear_regression")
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
