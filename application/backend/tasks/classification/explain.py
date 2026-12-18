"""Explain one cancellation prediction of a saved classification model in plain words.

Supports all four model families served by the app:
- Random Forest (rf_tuned, rf_baseline): per-tree cancel probability votes, chosen tree drawing + full path.
- LightGBM (lgbm_tuned, lgbm_baseline): chosen boosted tree drawing + full path, most influential tree, and exact SHAP
  feature contributions in log-odds.
- XGBoost (xgboost_tuned, xgboost_baseline): chosen boosted tree drawing + full path, most influential tree, and exact
  SHAP feature contributions in log-odds.
- Logistic Regression (logreg_tuned, logreg_baseline): exact per-feature log-odds shift and odds multiplier relative to
  a typical booking.
"""
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from backend.core import predictor

DRAW_DEPTH = 3

LABELS = {
    "LeadTime": "Lead time",
    "ArrivalDateYear": "Arrival year",
    "ArrivalDateMonth": "Arrival month",
    "ArrivalDateDayOfMonth": "Arrival day",
    "ArrivalDayOfWeek": "Arrival day of week",
    "StaysInWeekendNights": "Weekend nights",
    "StaysInWeekNights": "Week nights",
    "Adults": "Adults",
    "Children": "Children",
    "Babies": "Babies",
    "Meal": "Meal plan",
    "MarketSegment": "Market segment",
    "DistributionChannel": "Channel",
    "ReservedRoomType": "Room type",
    "Agent": "Agent",
    "CustomerType": "Customer type",
    "ADR": "Average daily rate",
    "IsCompany": "Company booking",
    "TotalNights": "Total nights",
    "TotalStayCost": "Total stay cost",
    "ArrivalMonthSin": "Arrival season (sin)",
    "ArrivalMonthCos": "Arrival season (cos)",
    "Agent_MarketSegment": "Agent & segment",
}

SHORT_LABELS = {
    "LeadTime": "Lead time",
    "ArrivalDateMonth": "Month",
    "ArrivalDateDayOfMonth": "Day",
    "ArrivalDayOfWeek": "Weekday",
    "StaysInWeekendNights": "Wknd nights",
    "StaysInWeekNights": "Week nights",
    "Adults": "Adults",
    "Children": "Children",
    "Babies": "Babies",
    "Meal": "Meal",
    "MarketSegment": "Segment",
    "DistributionChannel": "Channel",
    "ReservedRoomType": "Room",
    "Agent": "Agent",
    "CustomerType": "Customer",
    "ADR": "ADR",
    "IsCompany": "Company",
    "TotalNights": "Total nights",
    "TotalStayCost": "Stay cost",
    "ArrivalMonthSin": "Season sin",
    "ArrivalMonthCos": "Season cos",
    "Agent_MarketSegment": "Agent & seg",
}

UNITS = {
    "LeadTime": " days",
    "TotalNights": " nights",
    "StaysInWeekNights": " nights",
    "StaysInWeekendNights": " nights",
}
CURRENCY = {"ADR", "TotalStayCost"}
_PCA_RE = re.compile(r"^pca(\d+)$")


def _feature_label(col):
    if col in LABELS:
        return LABELS[col]
    if col == "lineardiscriminantanalysis0":
        return "LDA Discriminant Axis"
    m = _PCA_RE.match(col)
    if m:
        return f"PCA Component {int(m.group(1)) + 1}"
    return col


def _short_feature_label(col):
    if col in SHORT_LABELS:
        return SHORT_LABELS[col]
    if col == "lineardiscriminantanalysis0":
        return "LDA Axis"
    m = _PCA_RE.match(col)
    if m:
        return f"PC{int(m.group(1)) + 1}"
    return _feature_label(col)


def _sigmoid(z):
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0))))


def _num(v):
    fv = float(v)
    if abs(fv) >= 100 and fv.is_integer():
        return f"{int(fv):,}"
    if fv.is_integer():
        return f"{int(fv)}"
    if abs(fv) < 10:
        return f"{fv:.2f}".rstrip("0").rstrip(".")
    return f"{fv:.1f}"


def _fmt_num(col, v):
    s = _num(v)
    if col in CURRENCY:
        return f"€{s}"
    return f"{s}{UNITS.get(col, '')}"


def _fmt_cat(col, val):
    s = str(val)
    if s == "Missing" and col == "Agent":
        return "no agent"
    if s == "__OTHER__":
        return "a rare value"
    if col == "Agent_MarketSegment" and "_" in s:
        a, seg = s.split("_", 1)
        return f"{'no agent' if a == 'Missing' else a} · {seg}"
    return s


def _shown(v):
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float):
        if np.isnan(v):
            return "missing"
        return int(v) if v.is_integer() else round(v, 3)
    return v


def _cat_question(col, cats):
    short = SHORT_LABELS.get(col, LABELS.get(col, col))
    if len(cats) == 1:
        return f"{short} is {_fmt_cat(col, cats[0])}?"
    if len(cats) == 2:
        return f"{short} in {_fmt_cat(col, cats[0])}, {_fmt_cat(col, cats[1])}?"
    return f"{short} in {len(cats)} vals?"


def _cat_split_text(col, cats, took_yes, booking_val=None):
    label = LABELS.get(col, col)
    if len(cats) == 1:
        return f"{label} {'is' if took_yes else 'is not'} {_fmt_cat(col, cats[0])}"
    if len(cats) <= 4:
        joined = ", ".join(_fmt_cat(col, c) for c in cats)
        return f"{label} {'is in' if took_yes else 'is not in'} {{{joined}}}"
    shown = _fmt_cat(col, booking_val) if booking_val is not None and not pd.isna(booking_val) else "missing"
    relation = "in" if took_yes else "outside"
    return f"{label} is {shown} ({relation} group of {len(cats)})"


def _num_question(col, op, thr):
    short = _short_feature_label(col)
    return f"{short} {op} {_fmt_num(col, thr)}?"


def _num_split_text(col, thr, took_left, op_left="≤", op_right=">"):
    label = _feature_label(col)
    if col == "IsCompany":
        return f"{label} is {'No' if took_left else 'Yes'}"
    op = op_left if took_left else op_right
    return f"{label} {op} {_fmt_num(col, thr)}"


def _engineered_frame(prep, X):
    """Output of the feature-engineering step (used for human-readable feature values)."""
    return prep.steps[0][1].transform(X)


# ---------------------------------------------------------------------------
# Random Forest + Logistic Regression ColumnTransformer mapping
# ---------------------------------------------------------------------------

def _rf_logreg_columns(prep):
    """Map every transformed column back to (feature_name, kind, detail)."""
    ct = prep.steps[-1][1]
    out = []
    for name, tr, cols in ct.transformers_:
        if name == "remainder" or isinstance(tr, str):
            continue
        if name == "num_skew":
            scaler = tr.steps[-1][1]
            for i, col in enumerate(cols):
                out.append((col, "skew", (float(scaler.center_[i]), float(scaler.scale_[i]))))
        elif name == "num_rest":
            scaler = tr.steps[-1][1]
            fnames = list(tr.get_feature_names_out(cols))
            for i, fname in enumerate(fnames):
                if fname.startswith("missingindicator_"):
                    base = fname[len("missingindicator_"):]
                    out.append((base, "missing_ind", None))
                else:
                    out.append((fname, "std", (float(scaler.mean_[i]), float(scaler.scale_[i]))))
        elif name == "cat_ohe":
            ohe = tr.steps[-1][1]
            for col, cats in zip(cols, ohe.categories_):
                for cat in cats:
                    out.append((col, "onehot", str(cat)))
        else:
            for fname in tr.get_feature_names_out(cols):
                out.append((str(fname), "raw", None))
    n = len(ct.get_feature_names_out())
    if len(out) != n:
        raise RuntimeError(f"Could not map the {n} encoded columns back to input features (got {len(out)}).")
    return out


def _rf_raw_threshold(kind, detail, thr):
    if kind == "skew":
        center, scale = detail
        return float(np.expm1(min(20.0, float(thr) * scale + center)))
    if kind == "std":
        mean, scale = detail
        return float(thr) * scale + mean
    return float(thr)


def _rf_question(col, kind, detail, thr):
    short = SHORT_LABELS.get(col, LABELS.get(col, col))
    if kind == "onehot":
        if detail == "Missing" and col == "Agent":
            return f"{short} provided?"
        return f"{short} not {_fmt_cat(col, detail)}?"
    if kind == "missing_ind":
        return f"{short} provided?"
    return _num_question(col, "≤", _rf_raw_threshold(kind, detail, thr))


def _rf_split_text(col, kind, detail, thr, left):
    label = LABELS.get(col, col)
    if kind == "onehot":
        if detail == "Missing" and col == "Agent":
            return "Has an agent" if left else "No agent"
        return f"{label} {'is not' if left else 'is'} {_fmt_cat(col, detail)}"
    if kind == "missing_ind":
        return f"{label} is {'provided' if left else 'missing'}"
    return _num_split_text(col, _rf_raw_threshold(kind, detail, thr), left)


@lru_cache(maxsize=None)
def _cached_rf_cols(task, model_id):
    model = predictor.load_model(task, model_id)
    return tuple(_rf_logreg_columns(model.steps[0][1]))


def _explain_forest(task, model_id, model, X, tree_index=0):
    prep, rf = model.steps[0][1], model.steps[-1][1]
    x = np.asarray(prep.transform(X), dtype=np.float32)
    cols = _cached_rf_cols(task, model_id)
    votes = np.array([t.tree_.predict(x)[0, 1] for t in rf.estimators_], dtype=float)
    tree_index = int(np.clip(tree_index, 0, len(rf.estimators_) - 1))
    t = rf.estimators_[tree_index].tree_

    path, node = [], 0
    while t.children_left[node] != -1:
        f, thr = int(t.feature[node]), float(t.threshold[node])
        left = bool(x[0, f] <= thr)
        col, kind, detail = cols[f]
        path.append({
            "node": int(node),
            "feature": col,
            "text": _rf_split_text(col, kind, detail, thr, left),
            "value": float(t.value[node][0][1]),
            "went": "left" if left else "right",
        })
        node = int(t.children_left[node] if left else t.children_right[node])
    on_path = {p["node"] for p in path} | {int(node)}

    nodes, stack = [], [(0, 0, 0)]
    while stack:
        n, depth, slot = stack.pop()
        is_leaf = t.children_left[n] == -1
        col, kind, detail = cols[int(t.feature[n])] if not is_leaf else (None, None, None)
        question = None if is_leaf else _rf_question(col, kind, detail, float(t.threshold[n]))
        nodes.append({
            "id": int(n),
            "depth": depth,
            "slot": slot,
            "label": question,
            "leaf": bool(is_leaf),
            "value": float(t.value[n][0][1]),
            "bookings": int(t.n_node_samples[n]),
            "on_path": int(n) in on_path,
        })
        if not is_leaf and depth < DRAW_DEPTH:
            stack.append((int(t.children_left[n]), depth + 1, slot * 2))
            stack.append((int(t.children_right[n]), depth + 1, slot * 2 + 1))

    avg = float(votes.mean())
    typical_tree = int(np.argmin(np.abs(votes - avg)))
    return {
        "kind": "trees",
        "trees": len(rf.estimators_),
        "tree": tree_index,
        "typical_tree": typical_tree,
        "draw_depth": DRAW_DEPTH,
        "votes": np.round(votes, 4).tolist(),
        "average": avg,
        "nodes": sorted(nodes, key=lambda d: (d["depth"], d["slot"])),
        "path": path,
        "leaf": {
            "node": int(node),
            "value": float(t.value[node][0][1]),
            "bookings": int(t.n_node_samples[node]),
            "depth": len(path),
        },
    }


# ---------------------------------------------------------------------------
# Unified boosted-tree representation & caching for LightGBM and XGBoost
# ---------------------------------------------------------------------------

def _normalize_lgbm_tree(tree_structure, feature_names):
    """Convert LightGBM tree_structure into compact normalized nodes with unique integer IDs."""
    counter = [0]

    def build(raw):
        nid = counter[0]
        counter[0] += 1
        if "leaf_value" in raw:
            return {
                "id": nid,
                "leaf": True,
                "value": float(raw["leaf_value"]),
                "bookings": int(raw.get("leaf_count", 0)),
            }
        fname = feature_names[int(raw["split_feature"])]
        is_cat = raw.get("decision_type") == "=="
        if is_cat:
            cats = frozenset(int(c) for c in str(raw["threshold"]).split("||") if c != "")
            thr = sorted(cats)
        else:
            cats = None
            thr = float(raw["threshold"])
        return {
            "id": nid,
            "leaf": False,
            "feature": fname,
            "is_cat": is_cat,
            "cats": cats,
            "thr": thr,
            "op_left": "≤",
            "op_right": ">",
            "default_left": bool(raw.get("default_left", not is_cat)),
            "use_f32": False,
            "value": float(raw.get("internal_value", 0.0)),
            "bookings": int(raw.get("internal_count", 0)),
            "left": build(raw["left_child"]),
            "right": build(raw["right_child"]),
        }

    return build(tree_structure)


def _normalize_xgb_tree(raw_tree):
    """Convert XGBoost JSON tree into compact normalized nodes where left=yes and right=no."""
    counter = [0]

    def build(raw):
        nid = counter[0]
        counter[0] += 1
        if "leaf" in raw:
            val = float(raw["leaf"])
            cover = float(raw.get("cover", 0.0))
            return {
                "id": nid,
                "leaf": True,
                "value": val,
                "bookings": int(round(cover)),
                "_cover": cover,
            }
        children = {c["nodeid"]: c for c in raw["children"]}
        yes_node = build(children[raw["yes"]])
        no_node = build(children[raw["no"]])
        cover = float(raw.get("cover", 0.0))
        c_yes, c_no = yes_node["_cover"], no_node["_cover"]
        val = (c_yes * yes_node["value"] + c_no * no_node["value"]) / (c_yes + c_no) if (c_yes + c_no) > 0 else 0.5 * (yes_node["value"] + no_node["value"])
        cond = raw["split_condition"]
        is_cat = isinstance(cond, list)
        cats = frozenset(int(c) for c in cond) if is_cat else None
        thr = sorted(cats) if is_cat else float(cond)
        return {
            "id": nid,
            "leaf": False,
            "feature": str(raw["split"]),
            "is_cat": is_cat,
            "cats": cats,
            "thr": thr,
            "op_left": "<",
            "op_right": "≥",
            "default_left": raw["missing"] == raw["yes"],
            "use_f32": True,
            "value": float(val),
            "bookings": int(round(cover)),
            "_cover": cover,
            "left": yes_node,
            "right": no_node,
        }

    return build(raw_tree)


@lru_cache(maxsize=None)
def _cached_lgbm_trees(model_id):
    model = predictor.load_model("classification", model_id)
    booster = model.steps[-1][1].booster_
    dumped = booster.dump_model()
    fnames = dumped.get("feature_names") or booster.feature_name()
    return tuple(_normalize_lgbm_tree(ti["tree_structure"], fnames) for ti in dumped["tree_info"])


@lru_cache(maxsize=None)
def _cached_xgb_trees(model_id):
    model = predictor.load_model("classification", model_id)
    booster = model.steps[-1][1].get_booster()
    raw_trees = booster.get_dump(dump_format="json", with_stats=True)
    return tuple(_normalize_xgb_tree(json.loads(s)) for s in raw_trees)


def _cat_lookup(xt_df):
    """Precompute category -> code dict for every categorical column in xt_df."""
    return {
        col: {cat: idx for idx, cat in enumerate(xt_df[col].cat.categories)}
        for col in xt_df.select_dtypes("category").columns
    }


def _go_left(node, row_dict, cat_maps, cat_lists):
    fname = node["feature"]
    val = row_dict[fname]
    if pd.isna(val):
        return node["default_left"]
    if node["is_cat"]:
        code = cat_maps[fname].get(val, -1)
        return code in node["cats"]
    if node["use_f32"]:
        return bool(np.float32(val) < np.float32(node["thr"]))
    return bool(float(val) <= float(node["thr"]))


def _leaf_value(root, row_dict, cat_maps, cat_lists):
    n = root
    while not n["leaf"]:
        n = n["left"] if _go_left(n, row_dict, cat_maps, cat_lists) else n["right"]
    return n["value"]


def _boosted_tree_view(root, row_dict, cat_maps, cat_lists):
    """Walk one boosted tree for the booking and extract DRAW_DEPTH nodes + full path + leaf."""
    path, n = [], root
    while not n["leaf"]:
        left = _go_left(n, row_dict, cat_maps, cat_lists)
        fname = n["feature"]
        if n["is_cat"]:
            cats = [cat_lists[fname][c] for c in n["thr"] if 0 <= c < len(cat_lists[fname])]
            text = _cat_split_text(fname, cats, left, row_dict[fname])
        else:
            text = _num_split_text(fname, n["thr"], left, n["op_left"], n["op_right"])
        path.append({
            "node": n["id"],
            "feature": fname,
            "text": text,
            "value": float(n["value"]),
            "went": "left" if left else "right",
        })
        n = n["left"] if left else n["right"]
    on_path = {p["node"] for p in path} | {n["id"]}

    nodes, stack = [], [(root, 0, 0)]
    while stack:
        cur, depth, slot = stack.pop()
        is_leaf = cur["leaf"]
        if is_leaf:
            question = None
        elif cur["is_cat"]:
            cats = [cat_lists[cur["feature"]][c] for c in cur["thr"] if 0 <= c < len(cat_lists[cur["feature"]])]
            question = _cat_question(cur["feature"], cats)
        else:
            question = _num_question(cur["feature"], cur["op_left"], cur["thr"])
        nodes.append({
            "id": cur["id"],
            "depth": depth,
            "slot": slot,
            "label": question,
            "leaf": is_leaf,
            "value": float(cur["value"]),
            "bookings": int(cur["bookings"]),
            "on_path": cur["id"] in on_path,
        })
        if not is_leaf and depth < DRAW_DEPTH:
            stack.append((cur["left"], depth + 1, slot * 2))
            stack.append((cur["right"], depth + 1, slot * 2 + 1))

    return (
        sorted(nodes, key=lambda d: (d["depth"], d["slot"])),
        path,
        {"node": n["id"], "value": float(n["value"]), "bookings": int(n["bookings"]), "depth": len(path)},
    )


def _format_shap(shap_vec, xt_df):
    """Group native SHAP log-odds contributions by feature and return top 12 sorted by |log_odds|."""
    cols = list(xt_df.columns)
    row = xt_df.iloc[0]
    grouped = {}
    for i, col in enumerate(cols):
        base = col[len("missingindicator_"):] if col.startswith("missingindicator_") else col
        grouped[base] = grouped.get(base, 0.0) + float(shap_vec[i])
    base_log_odds = float(shap_vec[-1])
    total_log_odds = float(np.sum(shap_vec))
    items = []
    for feat, val_log in grouped.items():
        items.append({
            "feature": feat,
            "label": _feature_label(feat),
            "value": _shown(row[feat]) if feat in row else "–",
            "log_odds": float(val_log),
            "direction": "up" if val_log >= 0 else "down",
        })
    items.sort(key=lambda d: -abs(d["log_odds"]))
    return items[:12], base_log_odds, total_log_odds


def _explain_boosted(model_id, model, X, tree_index, family):
    clf = model.steps[-1][1]
    xt = model[:-1].transform(X) if len(model.steps) > 1 else X
    trees = _cached_lgbm_trees(model_id) if family == "lgbm" else _cached_xgb_trees(model_id)

    row_dict = xt.iloc[0].to_dict()
    cat_maps = _cat_lookup(xt)
    cat_lists = {col: list(xt[col].cat.categories) for col in xt.select_dtypes("category").columns}

    leaf_vals = np.array([_leaf_value(tr, row_dict, cat_maps, cat_lists) for tr in trees], dtype=float)
    most_influential = int(np.argmax(np.abs(leaf_vals)))
    tree_index = int(np.clip(tree_index, 0, len(trees) - 1))
    nodes, path, leaf = _boosted_tree_view(trees[tree_index], row_dict, cat_maps, cat_lists)

    if family == "lgbm":
        shap_vec = clf.booster_.predict(xt, pred_contrib=True)[0]
    else:
        import xgboost as xgb
        dm = xgb.DMatrix(xt, enable_categorical=True)
        shap_vec = clf.get_booster().predict(dm, pred_contribs=True)[0]

    contributions, base_log_odds, total_log_odds = _format_shap(shap_vec, xt)
    return {
        "kind": "boosted_trees",
        "trees": len(trees),
        "tree": tree_index,
        "most_influential_tree": most_influential,
        "draw_depth": DRAW_DEPTH,
        "nodes": nodes,
        "path": path,
        "leaf": leaf,
        "contributions": contributions,
        "base_log_odds": base_log_odds,
        "total_log_odds": total_log_odds,
        "base_prob": _sigmoid(base_log_odds),
        "prob": _sigmoid(total_log_odds),
    }


# ---------------------------------------------------------------------------
# Logistic Regression log-odds contributions vs. a typical booking
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _logreg_ref(task, model_id):
    model = predictor.load_model(task, model_id)
    prep, lr = model.steps[0][1], model.steps[-1][1]
    typical = predictor.prepare(task, pd.DataFrame([predictor.booking_defaults(task, model_id)]), model_id)
    x0 = np.asarray(prep.transform(typical), dtype=float)[0]
    eng_0 = _engineered_frame(prep, typical)
    coef = np.asarray(lr.coef_, dtype=float).ravel()
    intercept = float(np.asarray(lr.intercept_, dtype=float).ravel()[0])
    log_base = float(intercept + coef @ x0)
    cols = _cached_rf_cols(task, model_id)
    return x0, eng_0, coef, log_base, cols


def _explain_logreg(task, model_id, model, X):
    prep = model.steps[0][1]
    x0, eng_0, coef, log_base, cols = _logreg_ref(task, model_id)
    x = np.asarray(prep.transform(X), dtype=float)[0]

    effects = {}
    for i, (col, _, _) in enumerate(cols):
        effects[col] = effects.get(col, 0.0) + float(coef[i] * (x[i] - x0[i]))

    eng_x = _engineered_frame(prep, X)
    log_pred = float(log_base + sum(effects.values()))

    items = [
        {
            "feature": c,
            "label": LABELS.get(c, c),
            "value": _shown(eng_x[c].iloc[0]) if c in eng_x.columns else "–",
            "typical": _shown(eng_0[c].iloc[0]) if c in eng_0.columns else "–",
            "log_odds": float(d),
            "odds_factor": float(np.exp(d)),
        }
        for c, d in effects.items()
    ]
    items.sort(key=lambda d: -abs(d["log_odds"]))
    return {
        "kind": "contributions",
        "typical_prob": _sigmoid(log_base),
        "prob": _sigmoid(log_pred),
        "typical_log_odds": log_base,
        "log_odds": log_pred,
        "items": items,
    }


def explain(task, model_id, X, tree_index=0):
    """Single-booking explanation matching the saved classification model family."""
    model = predictor.load_model(task, model_id)
    if not hasattr(model, "steps"):
        return None
    final = model.steps[-1][1]
    cls_name = type(final).__name__
    if cls_name == "LGBMClassifier" or hasattr(final, "booster_"):
        return _explain_boosted(model_id, model, X, tree_index, "lgbm")
    if cls_name == "XGBClassifier" or hasattr(final, "get_booster"):
        return _explain_boosted(model_id, model, X, tree_index, "xgb")
    if hasattr(final, "estimators_") and hasattr(final.estimators_[0], "tree_"):
        return _explain_forest(task, model_id, model, X, tree_index)
    if hasattr(final, "coef_") and hasattr(final, "intercept_"):
        return _explain_logreg(task, model_id, model, X)
    return None
