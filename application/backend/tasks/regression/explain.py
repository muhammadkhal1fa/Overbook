"""Explain one prediction of a saved model in words a reader can follow (used by the web app's Single booking tab).

Random Forest: every tree's own prediction (the forest's answer is their average) and, for a chosen tree, the path the
booking takes from the root to a leaf, with each split translated back to the original column ("Lead time ≤ 44.5
days", "Market segment is Online TA", "Arrival month is Jan–May").

Linear Regression (log target): how each input column moves the price compared with a typical booking. The model
predicts log(ADR) = intercept + coef · x, so price = typical price × exp(coef · (x − x_typical)); the effect of each
column is a factor (×1.12 means +12 %), and the factors multiply exactly to the prediction.
"""
import numpy as np
import pandas as pd

from backend.core import predictor

LABELS = {
    "ReservedRoomType": "Room type", "Adults": "Adults", "Children": "Children", "MarketSegment": "Market segment",
    "DistributionChannel": "Channel", "ArrivalDateYear": "Arrival year", "ArrivalDateMonth": "Arrival month",
    "ArrivalDateWeekNumber": "Arrival week", "LeadTime": "Lead time", "Agent": "Agent", "Meal": "Meal",
    "StaysInWeekNights": "Week nights", "StaysInWeekendNights": "Weekend nights",
    "PreviousBookingsNotCanceled": "Previous bookings kept",
}
UNITS = {"LeadTime": " days"}
DRAW_DEPTH = 3  # levels below the root sent for drawing (1 + 2 + 4 + 8 = 15 nodes); the rest of the path is listed


def _onehot_names(enc):
    """Encoded columns of a OneHotEncoder per input column, in output order (frequent categories, then 'infrequent')."""
    result = []
    infrequent = getattr(enc, "infrequent_categories_", None) or [None] * len(enc.categories_)
    for cats, rare in zip(enc.categories_, infrequent):
        rare = set() if rare is None else set(rare)
        names = [("onehot", c) for c in cats if c not in rare]
        if rare:
            names.append(("infrequent", len(rare)))
        result.append(names)
    return result


def _encoded_columns(prep):
    """For each encoded column: (original column, kind, detail); kind is onehot, infrequent, ordinal or number."""
    out = []
    for name, tr, cols in prep.transformers_:
        if name == "remainder" or isinstance(tr, str):
            continue
        if hasattr(tr, "categories_") and hasattr(tr, "drop_idx_"):  # OneHotEncoder
            for col, names in zip(cols, _onehot_names(tr)):
                out += [(col, kind, value) for kind, value in names]
        elif hasattr(tr, "categories_"):  # OrdinalEncoder: one column of codes 0..k-1
            out += [(col, "ordinal", list(cats)) for col, cats in zip(cols, tr.categories_)]
        else:
            out += [(col, "number", None) for col in cols]
    n = len(prep.get_feature_names_out())
    if len(out) != n:
        raise RuntimeError(f"Could not map the {n} encoded columns back to the input columns.")
    return out


def _num(v):
    return f"{v:g}" if float(v).is_integer() else f"{v:.1f}"


def _split_text(col, kind, detail, threshold, left):
    """Plain-language condition for one side of a split (left = the '≤ threshold' side)."""
    label = LABELS.get(col, col)
    if kind == "onehot":
        return f"{label} {'is not' if left else 'is'} {detail}"
    if kind == "infrequent":
        return f"{label} {'is not' if left else 'is'} a rare agent (one of {detail} with under 20 bookings)"
    if kind == "ordinal":
        cut = int(np.floor(threshold))
        lo, hi = (0, cut) if left else (cut + 1, len(detail) - 1)
        span = detail[lo] if lo == hi else f"{detail[lo][:3]}–{detail[hi][:3]}"
        return f"{label} is {span}"
    return f"{label} {'≤' if left else '>'} {_num(threshold)}{UNITS.get(col, '')}"


def _question(col, kind, detail, threshold):
    """Short node label for the drawing: the question asked at the node."""
    label = LABELS.get(col, col)
    # Worded so that "yes" is always the left branch (sklearn sends "column <= threshold" left; a one-hot column is
    # <= 0.5 when the booking does NOT have that value).
    if kind == "onehot":
        return f"{label} not {detail}?"
    if kind == "infrequent":
        return f"{label} not rare?"
    if kind == "ordinal":
        return f"{label} ≤ {detail[int(np.floor(threshold))][:3]}?"
    return f"{label} ≤ {_num(threshold)}?"


def forest(model, X, tree_index=0):
    """Per-tree predictions, plus the drawing and the full path of one tree, for a single booking (X has one row)."""
    prep, rf = model.steps[0][1], model.steps[-1][1]
    x = np.asarray(prep.transform(X), dtype=np.float32)
    cols = _encoded_columns(prep)
    votes = np.array([t.tree_.predict(x)[0, 0] for t in rf.estimators_], dtype=float)
    tree_index = int(np.clip(tree_index, 0, len(rf.estimators_) - 1))
    t = rf.estimators_[tree_index].tree_

    path, node = [], 0
    while t.children_left[node] != -1:
        f, thr = t.feature[node], t.threshold[node]
        left = bool(x[0, f] <= thr)
        col, kind, detail = cols[f]
        path.append({"node": int(node), "feature": col, "text": _split_text(col, kind, detail, thr, left),
                     "value": float(t.value[node][0][0]), "went": "left" if left else "right"})
        node = t.children_left[node] if left else t.children_right[node]
    on_path = {p["node"] for p in path} | {int(node)}

    nodes, stack = [], [(0, 0, 0)]  # top levels of the tree: slot = position in a full binary tree at that depth
    while stack:
        n, depth, slot = stack.pop()
        is_leaf = t.children_left[n] == -1
        question = None if is_leaf else _question(*cols[t.feature[n]], t.threshold[n])
        nodes.append({"id": int(n), "depth": depth, "slot": slot, "label": question, "leaf": bool(is_leaf),
                      "value": float(t.value[n][0][0]), "bookings": int(t.n_node_samples[n]), "on_path": int(n) in on_path})
        if not is_leaf and depth < DRAW_DEPTH:
            stack += [(int(t.children_left[n]), depth + 1, slot * 2), (int(t.children_right[n]), depth + 1, slot * 2 + 1)]
    return {
        "kind": "trees", "trees": len(rf.estimators_), "tree": tree_index, "draw_depth": DRAW_DEPTH,
        "votes": votes.round(2).tolist(), "average": float(votes.mean()),
        "nodes": sorted(nodes, key=lambda d: (d["depth"], d["slot"])), "path": path,
        "leaf": {"node": int(node), "value": float(t.value[node][0][0]), "bookings": int(t.n_node_samples[node]),
                 "depth": len(path)},
    }


def _shown(v):
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    return int(v) if isinstance(v, float) and v.is_integer() else v


def contributions(task, model, X):
    """Effect of each input column on the price of a log-target linear model, against a typical booking."""
    prep, ttr = model.steps[0][1], model.steps[-1][1]
    reg = ttr.regressor_
    coef = np.asarray(reg.coef_, dtype=float).ravel()
    ref = predictor.booking_defaults(task)
    if {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber"} <= set(ref):
        # The defaults are taken column by column (most common month: April; median week: 27, which is July), so the
        # reference week is set to the middle of the reference month to keep the typical booking a real date.
        mid = pd.Timestamp(f"{int(ref['ArrivalDateYear'])}-{ref['ArrivalDateMonth']}-15")
        ref["ArrivalDateWeekNumber"] = float(mid.isocalendar().week)
    typical = predictor.prepare(task, pd.DataFrame([ref]))
    x = np.asarray(prep.transform(X), dtype=float)[0]
    x0 = np.asarray(prep.transform(typical), dtype=float)[0]
    effects = {}
    for i, (col, _, _) in enumerate(_encoded_columns(prep)):
        effects[col] = effects.get(col, 0.0) + coef[i] * (x[i] - x0[i])
    log_base = float(reg.intercept_ + coef @ x0)
    items = [{"feature": c, "label": LABELS.get(c, c), "value": _shown(X[c].iloc[0]),
              "typical": _shown(typical[c].iloc[0]), "log": float(d), "factor": float(np.exp(d))}
             for c, d in effects.items()]
    items.sort(key=lambda d: -abs(d["log"]))
    return {"kind": "contributions", "typical_price": float(np.exp(log_base)),
            "price": float(np.exp(log_base + sum(effects.values()))), "items": items}


def explain(task, model_id, X, tree_index=0):
    """The explanation that fits the model: trees for a forest, contributions for a log-linear model, else None."""
    model = predictor.load_model(task, model_id)
    if not hasattr(model, "steps"):
        return None
    final = model.steps[-1][1]
    if hasattr(final, "estimators_") and hasattr(final.estimators_[0], "tree_"):
        return forest(model, X, tree_index)
    if hasattr(final, "regressor_") and hasattr(final.regressor_, "coef_") and getattr(final, "func", None) is np.log:
        return contributions(task, model, X)
    return None
