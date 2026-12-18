"""Checks for the saved models, the prediction code and the web app.  Run from the project folder:

    python -m unittest discover -s tests -v

They use the real saved models and the real data, so they confirm the app gives the same numbers as the report.
"""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]  # the repository root
sys.path.insert(0, str(PROJECT / "application"))
warnings.filterwarnings("ignore")

from fastapi.testclient import TestClient  # noqa: E402

from backend.server import app  # noqa: E402
from backend.core import predictor  # noqa: E402
from backend.tasks.regression import explain  # noqa: E402

TASK = "regression"
REPORT_TEST_MAE = {"random_forest": 20.30, "linear_regression": 18.20}  # report, test set (15,081 bookings)
RANDOM_SPLIT = ("decision_tree", "xgboost")  # teammates' models, scored on their own random 80/20 split
REPORT_RULES_MAE = {"Dummy (training mean)": 33.85, "Room type average": 30.11,
                    "Room type x month x segment average": 26.77}


class SavedModels(unittest.TestCase):
    """The saved files reproduce the test scripts' predictions."""

    def test_registry_lists_the_models(self):
        ids = [m["id"] for m in predictor.models(TASK)]
        self.assertEqual(ids, ["random_forest", "linear_regression", *RANDOM_SPLIT])

    def test_models_reproduce_report_predictions(self):
        for m in predictor.models(TASK):
            if m["id"] in RANDOM_SPLIT:
                continue
            csv = pd.read_csv(PROJECT / m["verified"]["against"])
            self.assertEqual(len(csv), 15081)
            mae = np.mean(np.abs(csv["Tuned prediction"] - csv["Actual ADR"]))
            self.assertAlmostEqual(mae, REPORT_TEST_MAE[m["id"]], places=2)
            self.assertAlmostEqual(m["test"]["MAE"], REPORT_TEST_MAE[m["id"]], places=2)
            self.assertLess(m["verified"]["max_abs_difference"], 1e-6)


class Inputs(unittest.TestCase):
    """Raw H2.csv-style input is accepted, and bad input gets a clear message."""

    def test_months_agents_and_padding(self):
        X = predictor.prepare(TASK, pd.DataFrame([{**predictor.booking_defaults(TASK), "ArrivalDateMonth": " aug ",
                                                   "Agent": "NULL", "LeadTime": " 12 "}]))
        self.assertEqual(X.ArrivalDateMonth.iloc[0], "August")
        self.assertEqual(X.Agent.iloc[0], "none")
        self.assertEqual(X.LeadTime.iloc[0], 12.0)

    def test_missing_column_and_bad_month(self):
        with self.assertRaisesRegex(predictor.InputError, "Missing column"):
            predictor.prepare(TASK, pd.DataFrame([{"Adults": 2}]))
        with self.assertRaisesRegex(predictor.InputError, "not a month"):
            predictor.prepare(TASK, pd.DataFrame([{**predictor.booking_defaults(TASK), "ArrivalDateMonth": "Augst"}]))


class Explanations(unittest.TestCase):
    """What the app draws agrees exactly with what the models compute."""

    @classmethod
    def setUpClass(cls):
        raw = pd.read_csv(PROJECT / "data" / "H2.csv", skipinitialspace=True)
        cls.rows = raw[raw.ArrivalDateYear == 2017].sample(40, random_state=3)
        cls.features = predictor.schema(TASK)["features"]

    def test_forest_votes_and_path(self):
        rf = predictor.load_model(TASK, "random_forest")
        for i, (_, r) in enumerate(self.rows.iterrows()):
            X = predictor.prepare(TASK, pd.DataFrame([r[self.features]]))
            e = explain.forest(rf, X, tree_index=i)
            self.assertAlmostEqual(e["average"], float(rf.predict(X)[0]), places=8)
            self.assertAlmostEqual(e["leaf"]["value"], e["votes"][i], places=1)
            self.assertEqual(len(e["path"]), e["leaf"]["depth"])

    def test_linear_factors_multiply_to_prediction(self):
        lin = predictor.load_model(TASK, "linear_regression")
        for _, r in self.rows.iterrows():
            X = predictor.prepare(TASK, pd.DataFrame([r[self.features]]))
            c = explain.contributions(TASK, lin, X)
            product = c["typical_price"] * np.prod([d["factor"] for d in c["items"]])
            self.assertAlmostEqual(product, float(lin.predict(X)[0]), places=8)


class WebApp(unittest.TestCase):
    """The API answers as the pages expect."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_live_prediction(self):
        for m in ("random_forest", "linear_regression"):
            r = self.client.post(f"/api/predict/{TASK}/{m}", json={"booking": {"LeadTime": 30}})
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertGreater(body["prediction"], 0)
            self.assertIsNotNone(body["explain"])

    def test_bad_booking_is_400(self):
        r = self.client.post(f"/api/predict/{TASK}/random_forest", json={"booking": {"ArrivalDateMonth": "Augst"}})
        self.assertEqual(r.status_code, 400)
        self.assertIn("not a month", r.json()["detail"])

    def test_upload_scores_match_report(self):
        body = (PROJECT / "data" / "H2.csv").read_bytes()
        d = self.client.post("/api/datasets", content=body, headers={"X-Filename": "H2.csv"}).json()
        self.assertTrue(d["regression"]["ready"])
        for m, mae in REPORT_TEST_MAE.items():
            p = self.client.post(f"/api/datasets/{d['id']}/predict/{TASK}/{m}").json()
            fair = next(s for s in p["scores"] if s["key"] == "unseen")  # never seen in training = the test set
            self.assertEqual(fair["rows"], 15081)
            self.assertAlmostEqual(fair["MAE"], mae, places=2)
            self.assertAlmostEqual(p["seen_in_training"], 62976 / 79330, places=6)  # every pre-May-2017 booking

    def test_comparison_and_tuning(self):
        c = self.client.get(f"/api/comparison/{TASK}").json()
        rules = {r["name"]: round(r["MAE"], 2) for r in c["rows"] if r["kind"] == "rule"}
        self.assertEqual(rules, REPORT_RULES_MAE)
        for m in REPORT_TEST_MAE:
            t = self.client.get(f"/api/tuning/{TASK}/{m}").json()
            self.assertEqual(sum(r["chosen"] for r in t["rows"]), 1)

    def test_what_if(self):
        w = self.client.post(f"/api/whatif/{TASK}", json={"booking": {}, "feature": "ArrivalDateMonth"}).json()
        self.assertEqual(len(w["x"]), 12)
        self.assertEqual(len(w["curves"]), 2 + len(RANDOM_SPLIT))


class RandomSplitModels(unittest.TestCase):
    """The Decision Tree and XGBoost: labelled, kept out of the ranking, and fed exactly as in their notebooks."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_labelled_and_not_ranked(self):
        for mid in RANDOM_SPLIT:
            m = predictor.model_info(TASK, mid)
            self.assertEqual(m["evaluation"]["split"], "random")
            self.assertIn("not comparable", m["evaluation"]["label"])
        c = self.client.get(f"/api/comparison/{TASK}").json()
        self.assertEqual(sorted(o["id"] for o in c["other"]), sorted(RANDOM_SPLIT))
        self.assertFalse({r.get("id") for r in c["rows"]} & set(RANDOM_SPLIT))

    def test_app_reproduces_their_test_scores(self):
        sys.path.insert(0, str(PROJECT / "regression"))
        import export_dt_xgb as ex  # their split and the H2.csv rows it uses
        X_tr, X_te, y_tr, y_te = ex.ap.prepare_adr_dataset(ex.H2)
        _, te = ex.raw_positions(X_tr, X_te, y_tr, y_te)
        app_df = ex.read_csv(ex.H2.read_bytes())
        for mid in RANDOM_SPLIT:
            pred, _ = predictor.predict(TASK, mid, app_df.loc[te])
            mae = float(np.mean(np.abs(pred - y_te.to_numpy())))
            self.assertAlmostEqual(mae, predictor.model_info(TASK, mid)["test"]["MAE"], places=6)

    def test_own_inputs_and_live_prediction(self):
        s = self.client.get(f"/api/schema/{TASK}?model=xgboost").json()
        self.assertEqual(s["format"], "dt_xgb")
        self.assertIn("Country", s["features"])
        for mid in RANDOM_SPLIT:
            r = self.client.post(f"/api/predict/{TASK}/{mid}", json={"booking": {"LeadTime": 30, "Country": "PRT"}})
            self.assertEqual(r.status_code, 200)
            self.assertGreater(r.json()["prediction"], 0)
        with self.assertRaisesRegex(predictor.InputError, "XGBoost model needs"):
            predictor.prepare(TASK, pd.DataFrame([predictor.booking_defaults(TASK)]), "xgboost")  # no Country etc.

    def test_upload_marks_their_training_rows(self):
        body = (PROJECT / "data" / "H2.csv").read_bytes()
        d = self.client.post("/api/datasets", content=body, headers={"X-Filename": "H2.csv"}).json()
        p = self.client.post(f"/api/datasets/{d['id']}/predict/{TASK}/xgboost").json()
        self.assertGreater(p["seen_in_training"], 0.8)  # their random 80% of all years


class Classification(unittest.TestCase):
    """All eight cancellation models (tuned + baseline) are registered and served by the same app."""

    CLF = "classification"
    ALL_MODELS = [
        "lgbm_tuned",
        "lgbm_baseline",
        "xgboost_tuned",
        "xgboost_baseline",
        "rf_tuned",
        "rf_baseline",
        "logreg_tuned",
        "logreg_baseline",
    ]

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_model_is_registered(self):
        resp = self.client.get(f"/api/models/{self.CLF}")
        self.assertEqual(resp.status_code, 200)
        models = resp.json()["models"]
        self.assertEqual([m["id"] for m in models], self.ALL_MODELS)
        self.assertAlmostEqual(models[0]["threshold"], 0.366686, places=6)
        self.assertTrue(models[0]["default"])
        self.assertEqual(models[0]["variant"], "Tuned")
        self.assertEqual(models[0]["test_source"], "locked_holdout")
        for m in models[1:]:
            self.assertFalse(m["default"])
            self.assertIn(m["variant"], ("Tuned", "Baseline"))
            self.assertEqual(m["test_source"], "cv_only")
            self.assertEqual(m["test"]["status"], "cv_only")
            self.assertIsNotNone(m["cv"]["roc_auc"])
        self.assertEqual(len(predictor.schema(self.CLF)["features"]), 17)

    def test_live_prediction_returns_probability_and_label(self):
        for model_id in self.ALL_MODELS:
            r = self.client.post(
                f"/api/predict/{self.CLF}/{model_id}",
                json={"booking": {"LeadTime": 30, "Adults": 2}},
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertGreaterEqual(body["probability"], 0.0)
            self.assertLessEqual(body["probability"], 1.0)
            self.assertEqual(body["label"], int(body["probability"] >= body["threshold"]))
            if model_id == "lgbm_tuned":
                self.assertAlmostEqual(body["threshold"], 0.366686, places=6)

    def test_live_prediction_explain_all_families(self):
        expected_kinds = {
            "lgbm_tuned": "boosted_trees",
            "lgbm_baseline": "boosted_trees",
            "xgboost_tuned": "boosted_trees",
            "xgboost_baseline": "boosted_trees",
            "rf_tuned": "trees",
            "rf_baseline": "trees",
            "logreg_tuned": "contributions",
            "logreg_baseline": "contributions",
        }
        booking = {"LeadTime": 140, "Adults": 2, "ADR": 125.0, "MarketSegment": "Online TA"}
        for model_id, kind in expected_kinds.items():
            r = self.client.post(f"/api/predict/{self.CLF}/{model_id}", json={"booking": booking})
            self.assertEqual(r.status_code, 200)
            body = r.json()
            ex = body["explain"]
            self.assertIsNotNone(ex)
            self.assertEqual(ex["kind"], kind)
            if kind in ("boosted_trees", "trees"):
                self.assertEqual(ex["tree"], 0)
                self.assertGreater(ex["trees"], 1)
                self.assertEqual(ex["draw_depth"], 3)
                self.assertTrue(len(ex["nodes"]) >= 1)
                self.assertTrue(any(n["on_path"] and n["depth"] == 0 for n in ex["nodes"]))
                self.assertEqual(len(ex["path"]), ex["leaf"]["depth"])
                if kind == "boosted_trees":
                    self.assertIn("most_influential_tree", ex)
                    self.assertTrue(1 <= len(ex["contributions"]) <= 12)
                    self.assertAlmostEqual(ex["prob"], body["probability"], places=5)
                else:
                    self.assertEqual(len(ex["votes"]), ex["trees"])
                    self.assertAlmostEqual(ex["average"], body["probability"], places=5)
            else:
                self.assertAlmostEqual(ex["prob"], body["probability"], places=5)
                self.assertGreater(len(ex["items"]), 0)
                first = ex["items"][0]
                self.assertAlmostEqual(first["odds_factor"], float(np.exp(first["log_odds"])), places=6)

        for model_id in ("lgbm_tuned", "xgboost_tuned", "rf_tuned"):
            r = self.client.post(f"/api/predict/{self.CLF}/{model_id}", json={"booking": booking, "tree": 1})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["explain"]["tree"], 1)

    def test_company_column_derives_iscompany(self):
        rows = [{**predictor.booking_defaults(self.CLF), "Company": "NULL"},
                {**predictor.booking_defaults(self.CLF), "Company": "ACME"}]
        del rows[0]["IsCompany"], rows[1]["IsCompany"]
        X = predictor.prepare(self.CLF, pd.DataFrame(rows))
        self.assertEqual(X.IsCompany.tolist(), [0.0, 1.0])

    def test_raw_h2_sample_upload_is_scored(self):
        lines = (PROJECT / "data" / "H2.csv").read_text(encoding="utf-8", errors="replace").splitlines()[:201]
        d = self.client.post("/api/datasets", content="\n".join(lines).encode("utf-8"),
                             headers={"X-Filename": "H2_sample.csv"}).json()
        self.assertTrue(d["classification"]["ready"])
        p = self.client.post(f"/api/datasets/{d['id']}/predict/{self.CLF}/lgbm_tuned").json()
        self.assertEqual(p["rows"], 200)
        self.assertAlmostEqual(p["threshold"], 0.366686, places=6)
        self.assertEqual({s["key"] for s in p["scores"]}, {"all", "seen", "unseen"})
        self.assertIn("ROC_AUC", p["scores"][0])
        self.assertIn("PredictedLabel", p["preview"]["rows"][0])
        dl = self.client.get(p["download"])
        self.assertEqual(dl.status_code, 200)
        self.assertIn("Predicted cancellation probability", dl.text.splitlines()[0])


class Clustering(unittest.TestCase):
    """The re-saved K-Means and GMM give the report's groups and scores, and the clustering API answers as the pages expect."""
    CLU = "clustering"
    REPORT = {"kmeans": (0.14533, 1.99959), "gmm": (0.15155, 2.01420),  # test silhouette, Davies-Bouldin
              "dbscan": (0.14925, 1.95076), "agglomerative": (0.15145, 2.02293)}  # clustering/outputs/clustering_results.csv
    H2_GROUPS = {"kmeans": {"short": 23722, "advance": 28540, "requests": 26410},
                 "gmm": {"advance": 38649, "short": 18624, "requests": 21399},
                 "dbscan": {"two": 55334, "solo": 13053, "three": 3485, "noise": 6800},
                 "agglomerative": {"two": 64224, "solo": 14448}}
    SEEN = {"kmeans": 55111, "gmm": 55111, "dbscan": 12140, "agglomerative": 12140}  # bookings each model was fitted on

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_registry_matches_report(self):
        models = {m["id"]: m for m in predictor.models(self.CLU)}
        self.assertEqual(list(models), ["kmeans", "gmm", "dbscan", "agglomerative"])
        for mid, (sil, db) in self.REPORT.items():
            m = models[mid]
            self.assertAlmostEqual(m["test"]["Silhouette"], sil, places=5)
            self.assertAlmostEqual(m["test"]["DaviesBouldin"], db, places=5)
            self.assertGreaterEqual(m["verified"]["same_share"], 0.995 if mid == "agglomerative" else 1.0)
        for mid in ("kmeans", "gmm"):
            self.assertEqual(models[mid]["training_rows"], 55111)
            self.assertEqual({g["key"] for g in models[mid]["groups"]}, {"advance", "short", "requests"})
        self.assertEqual([g["key"] for g in models["dbscan"]["groups"]], ["two", "solo", "three", "noise"])
        self.assertEqual([g["key"] for g in models["agglomerative"]["groups"]], ["two", "solo"])

    def test_whole_h2_file(self):
        body = (PROJECT / "data" / "H2.csv").read_bytes()
        d = self.client.post("/api/datasets", content=body, headers={"X-Filename": "H2.csv"}).json()
        for mid, sizes in self.H2_GROUPS.items():
            f = self.client.post(f"/api/{self.CLU}/{mid}/file/{d['id']}").json()
            self.assertEqual((f["rows"], f["grouped"]), (79330, 78672))
            self.assertEqual({g["key"]: g["bookings"] for g in f["groups"]}, sizes)
            self.assertAlmostEqual(f["seen_in_training"], self.SEEN[mid] / 78672, places=6)
            self.assertEqual(len(f["by_month"]), 12)
            dl = self.client.get(f["download"])
            self.assertEqual(dl.status_code, 200)
            header = dl.text.splitlines()[0].split(",")
            self.assertIn(f"Group ({f['model']['name']})", header)

    def test_live_booking_and_what_if(self):
        g = self.client.post(f"/api/{self.CLU}/gmm/predict", json={"booking": {}}).json()
        self.assertEqual(g["key"], "advance")
        self.assertAlmostEqual(sum(p["p"] for p in g["probabilities"]), 1.0, places=6)
        k = self.client.post(f"/api/{self.CLU}/kmeans/predict", json={"booking": {"TotalOfSpecialRequests": 2}}).json()
        self.assertEqual(k["key"], "requests")
        self.assertEqual(k["key"], min(k["distances"], key=lambda x: x["d"])["key"])
        none = self.client.post(f"/api/{self.CLU}/gmm/predict",
                                json={"booking": {"StaysInWeekNights": 0, "StaysInWeekendNights": 0}}).json()
        self.assertFalse(none["grouped"])
        w = self.client.post(f"/api/{self.CLU}/kmeans/whatif", json={"booking": {}, "feature": "LeadTime"}).json()
        self.assertEqual(len(w["x"]), len(w["groups"]))
        self.assertEqual(len(g["others"]), 3)

    def test_dbscan_and_agglomerative_new_bookings(self):
        """Neither algorithm can place a new booking; the app's rules do, and the page gets what it draws."""
        d = self.client.post(f"/api/{self.CLU}/dbscan/predict", json={"booking": {}}).json()
        self.assertEqual(d["key"], "two")
        self.assertLessEqual(d["nearest"], d["radius"])
        far = self.client.post(f"/api/{self.CLU}/dbscan/predict", json={"booking": {"Adults": 4, "LeadTime": 600}}).json()
        self.assertEqual(far["key"], "noise")
        self.assertGreater(far["nearest"], far["radius"])
        a = self.client.post(f"/api/{self.CLU}/agglomerative/predict", json={"booking": {"Adults": 1}}).json()
        self.assertEqual(a["key"], "solo")
        self.assertAlmostEqual(sum(p["p"] for p in a["probabilities"]), 1.0, places=6)
        w = self.client.post(f"/api/{self.CLU}/dbscan/whatif", json={"booking": {}, "feature": "Adults"}).json()
        self.assertEqual(w["groups"][:4], [None, "solo", "two", "three"])


if __name__ == "__main__":
    unittest.main()
