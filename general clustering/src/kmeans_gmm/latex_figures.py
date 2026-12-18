"""Rebuild the report plots with python -m src.kmeans_gmm.latex_figures."""

import joblib
import nbformat
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_samples
from sklearn import config_context
from threadpoolctl import threadpool_limits
from .cleaning import clean_booking_inputs
from .kmeans import booking_split
from .booking_io import ROOT
from .run_gmm import DATA, MODEL

# root is the project folder. dest holds figure PDFs. folder holds the local trained pipelines.
root = ROOT
dest = root / "reports" / "Clustering_Task" / "figures"
dest.mkdir(parents=True, exist_ok=True)
folder = MODEL.parent
navy = "#15334B"
green = "#008071"
orange = "#BC552A"
blue = "#3B6DA5"
colors = [green, orange, blue]
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": navy,
        "axes.titlecolor": navy,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": "#DEE7EC",
        "pdf.fonttype": 42,
    }
)


# main requests n plots of height h in inches. Return the axes so each plot can be drawn
# separately.
def panels(n=2, h=2.45):
    fig, axs = plt.subplots(1, n, figsize=(7.15, h), layout="constrained", squeeze=False)
    for ax in axs[0]:
        ax.grid(axis="y", lw=0.65)
    return axs[0]


# main passes a figure name here. Write the current chart to the report folder and close it to
# free memory.
def save(name):
    plt.savefig(dest / (name + ".pdf"), dpi=220)
    plt.close()


# Read the first printed table in a saved notebook cell.
# main supplies a notebook filename and a zero-based cell number. Return the saved silhouette
# table as rows of text for the tuning charts.
def table_rows(notebook, cell_number):
    path = root / "notebooks" / notebook
    cell = nbformat.read(path, as_version=4).cells[cell_number]
    for output in cell.outputs:
        text = output.get("data", {}).get("text/plain", "")
        if "Silhouette" in text:
            # Skip the column labels and index name. Pandas wraps wide tables.
            first_block = text.split("\n\n")[0]
            return [line.split() for line in first_block.splitlines()[2:]]
    raise ValueError(f"Run {notebook} before plotting the scores.")


# Running this file starts here. Read the bookings, saved models and experiment results. Use
# panels, table_rows and save to rebuild nine report figures.
def main():
    raw = pd.read_csv(DATA, dtype="string", keep_default_na=False)
    # b contains the 14 cleaned fields. valid and test use the same split as the trained models.
    b = clean_booking_inputs(raw)
    split = booking_split(b)
    valid = b[split == "validation"]
    test = b[split == "test"]
    # Show how common each range of lead times and stay lengths is.
    # a is the left plotting area and c is the right one.
    a, c = panels(h=2.22)
    for ax, x, bins, names, title in [
        (
            a,
            b.LeadTime,
            [-1, 0, 7, 30, 90, 180, 365, np.inf],
            ["0", "1-7", "8-30", "31-90", "91-180", "181-365", "366+"],
            "Days booked ahead",
        ),
        (
            c,
            b.TotalNights,
            [0, 1, 2, 3, 4, 5, 7, 14, np.inf],
            ["1", "2", "3", "4", "5", "6-7", "8-14", "15+"],
            "Nights booked",
        ),
    ]:
        rates = pd.cut(x, bins).value_counts(sort=False, normalize=True) * 100
        bars = ax.bar(names, rates, color=green if ax == a else blue, width=0.78)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
        ax.set(title=title, ylim=(0, max(rates) * 1.18))
        ax.tick_params(axis="x", labelsize=7, rotation=24)
    a.set_ylabel("Bookings (%)")
    save("distributions")
    # Notebook 06 lists K, mean silhouette, its deviation, DB and ARI.
    rows = table_rows("06_kmeans_tuning.ipynb", 4)
    # Each row holds the scores for one K. Column 0 stores K itself.
    arr = np.array(rows, dtype=float)
    for ax, j, title in zip(
        panels(3, 2.25), [1, 3, 4], ["Silhouette (higher)", "DB (lower)", "Seed ARI (higher)"]
    ):
        ax.plot(arr[:, 0], arr[:, j], "o-", color=green, lw=1.5, ms=4)
        ax.scatter(3, arr[1, j], color=orange, s=44, zorder=3)
        ax.set(title=title, xticks=[2, 3, 5, 7, 9, 11], xlabel="K")
        ax.tick_params(labelsize=8)
    save("ksearch")
    # Notebook 14 prints four words describing each model before the mean silhouette.
    shape_rows = table_rows("14_gmm_tuning.ipynb", 5)
    count_rows = table_rows("14_gmm_tuning.ipynb", 9)
    shape_scores = [float(row[4]) for row in shape_rows]
    count_scores = [float(row[4]) for row in count_rows]
    a, c = panels(h=2.26)
    for ax, x, values, title in [
        (a, ["Full", "Diag.", "Tied", "Sphere"], shape_scores, "Shape at regularization 0.01"),
        (c, ["2", "3", "4", "5", "6"], count_scores, "Spherical components at 0.1"),
    ]:
        bars = ax.bar(
            x, values, color=[orange if v == max(values) else green for v in values], width=0.72
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.set(title=title, ylim=(0, 0.18))
    a.set_ylabel("Mean Silhouette")
    save("gmmsearch")
    # The same two PCA axes show the validation labels from both full models.
    models = [joblib.load(folder / f"{name}.joblib") for name in ("kmeans", "gmm")]
    prep = joblib.load(folder / "pca_display.joblib")
    valid_features = prep["preprocess"].transform(valid)
    xy = prep["pca"].transform(valid_features)[:, :2]
    variance = prep["pca"].explained_variance_ratio_
    for ax, m, name in zip(panels(h=2.75), models, ["K-Means", "GMM"]):
        ax.grid(False)
        ax.set_facecolor("#F3F6F8")
        labels = m.predict(valid)
        # Mix drawing order so no group always covers another in dense areas.
        order = np.random.default_rng(42).permutation(len(labels))
        ax.scatter(
            *xy[order].T,
            c=np.asarray(colors)[labels[order]],
            s=3,
            alpha=0.42,
            rasterized=True,
            linewidths=0,
        )
        for i in range(3):
            ax.scatter([], [], c=colors[i], s=3, label=str(i + 1))
        ax.legend(
            loc="upper right",
            ncol=3,
            markerscale=3,
            columnspacing=0.45,
            handlelength=0.7,
            frameon=False,
        )
        ax.set(
            title=name,
            xlabel=f"PC1 ({variance[0]:.2%})",
            ylabel=f"PC2 ({variance[1]:.2%})",
            ylim=(xy[:, 1].min() - 0.2, xy[:, 1].max() + 1.45),
        )
        ax.set_aspect("equal", adjustable="box")
    save("pca")
    # km and gm store the test group IDs in the same booking order.
    km, gm = [m.predict(test) for m in models]
    # Calculate silhouette in all 32 dimensions, including the variation hidden by PCA.
    X = models[0]["preprocess"].transform(test)
    a, c = panels(h=2.4)
    with threadpool_limits(limits=1), config_context(working_memory=96):
        for ax, labels, name, col in [(a, km, "K-Means", blue), (c, gm, "GMM", green)]:
            v = silhouette_samples(X, labels)
            ax.hist(
                v,
                bins=np.arange(-0.5, 0.76, 0.025),
                weights=np.full(len(v), 100 / len(v)),
                color=col,
            )
            ax.axvline(0, c=orange, lw=1.5)
            ax.set(title=name, xlabel="Booking Silhouette", xlim=(-0.35, 0.6))
    a.set_ylabel("Test bookings (%)")
    a.set_ylim(0, max(a.get_ylim()[1], c.get_ylim()[1]))
    c.set_ylim(a.get_ylim())
    save("silhouette")
    a, c = panels(h=2.55)
    # Reorder the GMM columns so similar profiles line up on the diagonal.
    overlap = pd.crosstab(km, gm).to_numpy()[:, [1, 0, 2]]
    a.grid(False)
    a.imshow(overlap, cmap="GnBu", aspect="auto")
    for (i, j), v in np.ndenumerate(overlap):
        a.text(
            j,
            i,
            f"{v:,}",
            ha="center",
            va="center",
            color="white" if v > 2500 else navy,
            fontweight="bold",
        )
    a.set(
        xticks=[0, 1, 2],
        xticklabels=["GMM 2", "GMM 1", "GMM 3"],
        yticks=[0, 1, 2],
        yticklabels=["KM 1", "KM 2", "KM 3"],
        title="Shared test bookings",
    )
    # p is each booking's highest probability. v counts bookings in each probability range.
    p = models[1].predict_proba(test).max(axis=1)
    v = np.histogram(p, [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])[0]
    bars = c.bar(
        ["<50", "50-60", "60-70", "70-80", "80-90", "90+"], v, color=[orange] * 4 + [green] * 2
    )
    c.bar_label(bars, fontsize=8, padding=2)
    c.tick_params(axis="x", labelsize=7)
    c.set(title="Highest GMM probability", xlabel="Probability band (%)", ylim=(0, v.max() * 1.16))
    save("agreement")
    # Show each Optuna trial and the highest score reached so far.
    a, c = panels(h=2.5)
    for ax, name in zip((a, c), ("kmeans", "gmm")):
        df = pd.read_csv(root / "reports" / "optuna" / (name + "_trials.csv"))
        ax.plot(
            df.trial, df.silhouette.cummax().ffill(), color=orange, lw=1.6, drawstyle="steps-post"
        )
        ax.scatter(df.trial, df.silhouette, s=18, color=green)
        ax.set(
            title="K-Means" if name == "kmeans" else "GMM",
            xlabel="Trial number",
            xticks=[0, 5, 10, 15, 20, 25, 29],
        )
    a.set_ylabel("Validation Silhouette")
    save("optuna")
    # Compare separation on the selected columns and on the common 32 columns.
    df = pd.read_csv(folder / "compact_scores.csv")
    a, c = panels(h=2.3)
    for ax, name in [(a, "K-Means"), (c, "GMM")]:
        sub = df[df.Model == name]
        for off, y, color, lab in [
            (-0.18, sub.OwnSil, blue, "Own inputs"),
            (0.18, sub.CommonSil, green, "All 32"),
        ]:
            bars = ax.bar(np.arange(3) + off, y, 0.34, color=color, label=lab)
            ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
        ax.set(
            xticks=range(3),
            xticklabels=["Original", "Requests", "Children"],
            ylim=(0, 0.425),
            title=name,
        )
        ax.legend(ncol=2, loc="upper center", frameon=False, fontsize=8)
    a.set_ylabel("Validation Silhouette")
    save("compact")
    # Use the exact ten-shuffle output in notebook 16.
    cell = nbformat.read(next((root / "notebooks").glob("16_*.ipynb")), 4).cells[5]
    # Collect the two feature sensitivity tables saved in notebook 16, one for each model.
    frames = []
    for o in cell.outputs:
        s = o.get("data", {}).get("text/plain", "")
        if "LeadTime" in s:
            frames.append(
                {
                    line.split()[0]: float(line.split()[1])
                    for line in s.splitlines()
                    if len(line.split()) == 5
                }
            )
    ax = panels(1, 3.3)[0]
    keys = sorted(frames[0], key=frames[0].get)
    ax.grid(False)
    ax.grid(axis="x")
    for offset, values, color, lab in [
        (0.18, frames[0], blue, "K-Means"),
        (-0.18, frames[1], green, "GMM"),
    ]:
        ax.barh(
            np.arange(len(keys)) + offset,
            [values[i] for i in keys],
            height=0.34,
            color=color,
            label=lab,
        )
    ax.set(
        yticks=range(len(keys)), yticklabels=keys, xlabel="Validation bookings changing group (%)"
    )
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, loc="lower right")
    save("sensitivity")


if __name__ == "__main__":
    main()
