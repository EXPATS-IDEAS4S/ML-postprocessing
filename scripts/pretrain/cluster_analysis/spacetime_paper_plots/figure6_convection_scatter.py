"""Create convection-gradient plots, fit tables, and bootstrap intervals.

Input:
    The CSV at ``output_files.training_video_summary_temporal`` in
    ``configs/process_run_GRL.yaml``. It must contain per-video class labels
    (``label``) and the gradient columns used by the scatter panels. The data
    is cleaned with ``clean_variable_df`` before analysis.

Processing:
    For each panel, calculate the 5th, 25th, 50th, 75th, and 95th percentiles
    within each class, then average those points equally across the classes in
    each regime. Fit a polynomial of degree ``FIT_DEGREE`` (linear by default)
    to each regime's five points and report the coefficients and R-squared.
    Calculate 95% percentile-bootstrap intervals for the coefficients by
    resampling paired video rows within each class (1,000 replicates, seed 42).
    Lightning panels include only videos with positive mean lightning counts.
    Cloud-cover fit coefficients are reported per percentage point per hour;
    the scatter plots retain the input fraction-per-hour scale.

Outputs:
    Files are saved in the configured ``output_files.figures_dir``:
    - ``figure5_gradient_scatter_plots.png``: four primary gradient panels.
    - ``figure5_additional_scatter_plots.png``: three additional panels.
    - ``figure6_convective_asymmetry.png``: developing-versus-weakening slope
      comparison across the four primary panels when ``FIT_DEGREE`` is 1.
    - ``figure6_convection_fits.xlsx``: fit tables on the ``Figure 6`` and
      ``Additional`` sheets, with analysis settings and input path on ``Methods``.


author: Claudia Acquistapace
Date: 2026-12-17, reviewed by Claudia Acquistapace on 27 December 2026
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from utils.configs import load_config
from utils.plotting.class_colors import colors_per_class_codes_grl
from utils.plotting.plot_class_analysis import style_axis
from convection_plot_common import (
    AXIS_LABEL_FONTSIZE,
    CLASS_TO_PLOT,
    LEGEND_FONTSIZE,
    TICK_LABEL_FONTSIZE,
    TITLE_FONTSIZE,
    add_class_legend,
    add_panel_label,
    clean_variable_df,
)

CONFIG_PATH = REPO_ROOT / "configs" / "process_run_GRL.yaml"
config = load_config(str(CONFIG_PATH))

# create output directory if it doesn't exist
OUTPUT_DIR = Path(config["output_files"]["figures_dir"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MARKER_SIZE = 300
MARKER_EDGE_COLOR = "grey"
SECTION_TITLE_OFFSET = 0.045
SCATTER_LABEL_FONTSIZE = 19
SCATTER_TICK_FONTSIZE = 18
GRADIENT_PERCENTILE_MARKERS = {0.05: "^", 0.25: "o", 0.5: "s", 0.75: "X", 0.95: "D"}
# (x column, y column, x label, y label, title); gradients are per hour in the summary CSV
GRADIENT_SCATTER_PANELS = [
    ("cma_gradient", "cth_gradient", "Cloud cover gradient \n (fraction/h)", "CTH gradient (m/h)", "Cloud cover vs \n CTH"),
    ("cot30plus_gradient", "cth10plus_gradient", "COT30+ gradient\n(fraction/h)", "CTH10+ gradient\n(fraction/h)", "COT30+ vs \n CTH10+"),
    ("cma_gradient", "prec_fraction_gradient", "Cloud cover gradient \n (fraction/h)", "Precip. extent gradient \n (fraction/h)", "Cloud cover vs \n precip. extent"),
    ("euclid_msg_grid_gradient", "precipitation_gradient", "Lightning gradient \n (counts/h)", "Precipitation gradient \n (mm/h)", "Lightning vs \n precipitation"),
]
EXTRA_GRADIENT_SCATTER_PANELS = [    ("cth10plus_gradient", "cot30plus_gradient", "CTH10+ gradient\n(fraction/h)", "COT30+ gradient\n(fraction/h)", "CTH10+ vs COT30+"),
    ("cth_gradient", "cot_gradient", "CTH gradient (m/h)", "COT gradient (COT/h)", "CTH vs COT"),
    ("euclid_msg_grid_gradient", "precipitation_p95_gradient", "Lightning gradient \n (counts/h)", "Precipitation p95 gradient (mm/h)", "Lightning vs precipitation p95"),
]
SCATTER_ROW_HEIGHT_INCHES = 5.5
# (name, classes, color) for the fit through the group-mean P5/P25/P50/P75/P95 points
FIT_GROUPS = [
    ("Growing (5, 6)", [5, 6], "#F16913"),
    ("Decaying (9, 2, 3)", [9, 2, 3], "#54278F"),
]
FIT_DEGREE = 1  # 1 = linear, 2 = quadratic


BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42


def bootstrap_fit(panel_df, labels, x_column, y_column):
    """Resample paired video rows within classes and refit the class-average percentiles."""
    quantiles = list(GRADIENT_PERCENTILE_MARKERS)
    points = np.zeros((BOOTSTRAP_SAMPLES, len(quantiles), 2))
    for label in labels:
        values = panel_df.loc[panel_df["label"] == label, [x_column, y_column]].to_numpy()
        if not len(values):
            return {"Valid fits": 0, "Status": f"Missing class {label}"}
        # Use the same draws across panels with the same class and video selection.
        rng = np.random.default_rng([BOOTSTRAP_SEED, label])
        for sample in points:
            rows = values[rng.integers(len(values), size=len(values))]
            sample += np.nanquantile(rows, quantiles, axis=0) / len(labels)

    # Fit a polynomial to each bootstrap sample of the quantile points.
    fits = [
        np.polyfit(x, y, FIT_DEGREE)
        for x, y in points.transpose(0, 2, 1)
        if np.isfinite(x).all() and np.isfinite(y).all() and len(np.unique(x)) > FIT_DEGREE
    ]

    # Compute the percentile bounds for each polynomial coefficient.
    result = {"Valid fits": len(fits)}

    # If there are too few valid fits, return early.
    if len(fits) < 2:
        return {**result, "Status": "Too few valid bootstrap fits"}
    names = ["Slope", "Intercept"] if FIT_DEGREE == 1 else ["Quadratic", "Linear", "Intercept"]

    # Compute the 2.5th and 97.5th percentiles for each coefficient.
    for name, bounds in zip(names, np.percentile(fits, [2.5, 97.5], axis=0).T):
        result[f"{name} 2.5%"], result[f"{name} 97.5%"] = bounds
    return result


def plot_gradient_percentile_scatter_panels(fig, grid, video_stats_plot_df, panels=None, label_prefix="a"):
    """Scatter of class gradient percentiles (5, 25, 50, 75, 95) for each pair in panels."""
    # Create scatter plots for each panel, showing gradient percentiles for each class.
    panels = GRADIENT_SCATTER_PANELS if panels is None else panels
    class_labels = [label for labels in CLASS_TO_PLOT.values() for label in labels]
    class_df = video_stats_plot_df[video_stats_plot_df["label"].isin(class_labels)]

    # Initialize a list to store the results of polynomial fits for each panel and group.
    fit_rows = []
    for panel_index, (x_column, y_column, x_label, y_label, title) in enumerate(panels):
        ax = fig.add_subplot(grid[panel_index // grid.ncols, panel_index % grid.ncols])
        panel_df = class_df
        if x_column == "euclid_msg_grid_gradient":
            panel_df = class_df[class_df["euclid_msg_grid_mean"] > 0]
        percentile_frames = {}
        for percentile, marker in GRADIENT_PERCENTILE_MARKERS.items():
            percentile_values = panel_df.groupby("label")[[x_column, y_column]].quantile(percentile)
            percentile_frames[percentile] = percentile_values
            for class_label, row in percentile_values.iterrows():
                ax.scatter(
                    row[x_column],
                    row[y_column],
                    color=colors_per_class_codes_grl[str(int(class_label))],
                    marker=marker,
                    edgecolor="black",
                    s=MARKER_SIZE,
                    linewidth=1.2,
                    zorder=3,
                )
        for group_name, group_labels, group_color in FIT_GROUPS:
            mean_points = np.array([
                [
                    frame.reindex(group_labels)[x_column].mean(),
                    frame.reindex(group_labels)[y_column].mean(),
                ]
                for frame in percentile_frames.values()
            ])
            result = {
                "Panel": f"{label_prefix}{panel_index + 1}",
                "X vs Y": " ".join(title.split()),
                "Regime": group_name,
            }
            fit_rows.append(result)
            if not np.isfinite(mean_points).all() or len(np.unique(mean_points[:, 0])) <= FIT_DEGREE:
                result["Status"] = "Insufficient finite or distinct points"
                continue
            # Compute the polynomial coefficients for the mean points.
            coefficients = np.polyfit(mean_points[:, 0], mean_points[:, 1], FIT_DEGREE)
            x_fit = np.linspace(mean_points[:, 0].min(), mean_points[:, 0].max(), 200)
            # Plot the fitted polynomial curve for the mean points.
            ax.plot(
                x_fit, np.polyval(coefficients, x_fit), color=group_color, linewidth=3,
                zorder=2,
            )
            # Annotate the plot with the group name at the mean point of the last frame.
            if FIT_DEGREE == 2:
                result["Quadratic"] = coefficients[0]
            result["Slope" if FIT_DEGREE == 1 else "Linear"] = coefficients[-2]
            result["Intercept"] = coefficients[-1]
            y = mean_points[:, 1]
            residuals = y - np.polyval(coefficients, mean_points[:, 0])
            total = np.sum((y - y.mean()) ** 2)
            result["R²"] = 1 - np.sum(residuals ** 2) / total if total else np.nan
            result.update(bootstrap_fit(panel_df, group_labels, x_column, y_column))
            # Only the reported coefficients use percentage points. Keep plotted X in fractions.
            if x_column == "cma_gradient":
                result["X vs Y"] = result["X vs Y"].replace("Cloud cover", "Cloud cover (pp/h)")
                for key in result:
                    if key.startswith(("Slope", "Linear")):
                        result[key] /= 100
                    elif key.startswith("Quadratic"):
                        result[key] /= 100**2
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_box_aspect(1)
        if x_column == "euclid_msg_grid_gradient":
            # symlog because lightning gradients can be negative
            ax.set_xscale("symlog", linthresh=1)
            # keep only 0 and sparse powers of ten so the labels do not overlap
            x_min, x_max = ax.get_xlim()
            n_decades = int(np.ceil(np.log10(max(abs(x_min), abs(x_max), 10))))
            step = 1 if n_decades <= 3 else 2
            powers = [10.0 ** k for k in range(0, n_decades + 1, step)]
            candidate_ticks = [0.0] + powers + [-p for p in powers]
            ax.set_xticks([t for t in candidate_ticks if x_min <= t <= x_max])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel(x_label, fontsize=SCATTER_LABEL_FONTSIZE)
        ax.set_ylabel(y_label, fontsize=SCATTER_LABEL_FONTSIZE)
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")
        ax.grid(alpha=0.2)
        style_axis(ax)
        ax.tick_params(axis="both", labelsize=SCATTER_TICK_FONTSIZE)
        add_panel_label(ax, f"{label_prefix}{panel_index + 1}")

    print("\nFits to regime means of class percentiles (P5, P25, P50, P75, P95)")
    table = pd.DataFrame(fit_rows).fillna({"Status": "OK"})
    print(table.to_string(
        index=False, float_format=lambda value: f"{value:.6g}", na_rep="N/A"
    ))
    return table


def add_gradient_percentile_legend(fig, top=0.95, left=0.865):
    handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="None",
            markerfacecolor="0.5",
            markeredgecolor="black",
            markersize=14,
            label=f"{int(percentile * 100)}th",
        )
        for percentile, marker in GRADIENT_PERCENTILE_MARKERS.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(left, top),
        ncol=1,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        handletextpad=0.6,
    )
    fit_handles = [
        Line2D([0], [0], color=group_color, linewidth=3, label=group_name)
        for group_name, _, group_color in FIT_GROUPS
    ]
    # each legend entry takes roughly 0.4 in
    fit_top = top - (len(handles) * 0.4 + 0.3) / fig.get_figheight()
    fig.legend(
        handles=fit_handles,
        loc="upper left",
        bbox_to_anchor=(left, fit_top),
        ncol=1,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        handletextpad=0.6,
    )


def create_extra_scatter_figure(video_stats_plot_df, output_filename):
    print(f"Plotting {output_filename}...")
    fig = plt.figure(figsize=(25, SCATTER_ROW_HEIGHT_INCHES + 2.0))
    grid = fig.add_gridspec(
        1, len(EXTRA_GRADIENT_SCATTER_PANELS), left=0.08, right=0.84,
        top=0.88, bottom=0.18, wspace=0.55,
    )
    table = plot_gradient_percentile_scatter_panels(
        fig, grid, video_stats_plot_df, panels=EXTRA_GRADIENT_SCATTER_PANELS, label_prefix=""
    )
    add_gradient_percentile_legend(fig)
    add_class_legend(fig)
    plt.savefig(OUTPUT_DIR / output_filename, dpi=300)
    plt.close(fig)
    return table


def create_gradient_scatter_figure(video_stats_plot_df, output_filename):
    print(f"Plotting {output_filename}...")
    fig = plt.figure(figsize=(17, 14))
    grid = fig.add_gridspec(
        2, 2, left=0.08, right=0.74,
        top=0.9, bottom=0.1, hspace=0.6, wspace=0.15,
    )
    table = plot_gradient_percentile_scatter_panels(
        fig, grid, video_stats_plot_df, label_prefix="a"
    )
    add_gradient_percentile_legend(fig, left=0.76)
    add_class_legend(fig, left=0.76)
    plt.savefig(OUTPUT_DIR / output_filename, dpi=300)
    plt.close(fig)
    return table


def plot_scatter_row(fig, axes, video_stats_plot_df, class_2_plot):
    """
    code inspired by test_2d-scatter to plot the scatter plots of 
    - CTH mean vs Cloud Cover
    - Precipitation mean vs EUCLID MSG grid mean
    For each column, the subplot should be organized in 2 scatter plots, one for each pair of variables. Each column
    corresponds to a different convective class (growing, decaying day, decaying night). Each scatter plot should have
    the median of the entire distribution of the class plotted with a larger marker.

    """
    first_group_name = next(iter(class_2_plot))
    shared_top_ax = None
    shared_bottom_ax = None
    selected_labels = [label for class_labels in class_2_plot.values() for label in class_labels]
    selected_df = video_stats_plot_df[video_stats_plot_df["label"].isin(selected_labels)]
    top_values = selected_df["cth_mean"].dropna()
    bottom_values = selected_df.loc[selected_df["euclid_msg_grid_mean"] > 0, "euclid_msg_grid_mean"].dropna()

    for column_index, (parent_ax, (group_name, class_labels)) in enumerate(zip(axes, class_2_plot.items())):
        parent_spec = parent_ax.get_subplotspec()
        parent_ax.remove()
        subgrid = parent_spec.subgridspec(2, 1, hspace=0.45)
        ax_top = fig.add_subplot(subgrid[0, 0], sharey=shared_top_ax)
        ax_bottom = fig.add_subplot(subgrid[1, 0], sharey=shared_bottom_ax)
        add_panel_label(ax_top, f"a{column_index + 1}")
        add_panel_label(ax_bottom, f"a{len(CLASS_TO_PLOT) + column_index + 1}")
        if shared_top_ax is None:
            shared_top_ax = ax_top
        if shared_bottom_ax is None:
            shared_bottom_ax = ax_bottom

        if group_name == first_group_name:
            bbox = ax_top.get_position()
            fig.text(
                bbox.x0,
                bbox.y1 + SECTION_TITLE_OFFSET,
                "a) Convective life cycle",
                fontsize=TITLE_FONTSIZE,
                fontweight="bold",
                ha="left",
                va="bottom",
            )

        for class_label in class_labels:
            class_df = video_stats_plot_df[video_stats_plot_df["label"] == class_label]
            if class_df.empty:
                continue
            positive_lightning_df = class_df[class_df["euclid_msg_grid_mean"] > 0]

            ax_top.scatter(
                class_df["cma_mean"] * 100,
                class_df["cth_mean"],
                color=colors_per_class_codes_grl[str(class_label)],
                label=f"Class {class_label}",
                edgecolor=MARKER_EDGE_COLOR,
                s=MARKER_SIZE,
                alpha=0.5,
            )

            if not positive_lightning_df.empty:
                ax_bottom.scatter(
                    positive_lightning_df["precipitation_mean"],
                    positive_lightning_df["euclid_msg_grid_mean"],
                    color=colors_per_class_codes_grl[str(class_label)],
                    label=f"Class {class_label}",
                    edgecolor=MARKER_EDGE_COLOR,
                    s=MARKER_SIZE,
                    alpha=0.5,
                )

        # loop to plot median of the entire distribution of the class for both scatter plots
        for class_label in class_labels:
            median_row = video_stats_plot_df[video_stats_plot_df["label"] == class_label][
                ["cma_mean", "cth_mean"]
            ].median(numeric_only=True)
            ax_top.scatter(
                median_row["cma_mean"] * 100,
                median_row["cth_mean"],
                color=colors_per_class_codes_grl[str(class_label)],
                edgecolor="white",
                marker="X",
                s=MARKER_SIZE * 10,
                linewidth=2.5,
            )

            positive_bottom_df = video_stats_plot_df[
                (video_stats_plot_df["label"] == class_label)
                & (video_stats_plot_df["euclid_msg_grid_mean"] > 0)
            ]
            if not positive_bottom_df.empty:
                bottom_median_row = positive_bottom_df[
                    ["precipitation_mean", "euclid_msg_grid_mean"]
                ].median(numeric_only=True)
                ax_bottom.scatter(
                    bottom_median_row["precipitation_mean"],
                    bottom_median_row["euclid_msg_grid_mean"],
                    color=colors_per_class_codes_grl[str(class_label)],
                    edgecolor="white",
                    marker="X",
                    s=MARKER_SIZE * 10,
                    linewidth=2.5,
                )
        ax_top.set_title(group_name.replace("_", " ").title(), fontsize=TITLE_FONTSIZE, fontweight="bold", loc="center")
        if column_index == 0:
            ax_top.set_ylabel("Mean cloud \n top height (m)", fontsize=AXIS_LABEL_FONTSIZE)
        else:
            ax_top.set_ylabel("")
            ax_top.tick_params(axis="y", labelleft=False)
        ax_top.set_xlabel("Cloud Cover (%)", fontsize=AXIS_LABEL_FONTSIZE, labelpad=14)
        ax_top.set_xlim(0., 100.)
        ax_top.grid(axis="y", alpha=0.2)
        style_axis(ax_top)
        ax_top.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)

        if column_index == 0:
            ax_bottom.set_ylabel("Lightning counts", fontsize=AXIS_LABEL_FONTSIZE)
        else:
            ax_bottom.set_ylabel("")
            ax_bottom.tick_params(axis="y", labelleft=False)
        ax_bottom.set_xlabel("Mean cumulative Precipitation (mm)", fontsize=AXIS_LABEL_FONTSIZE)
        ax_bottom.set_xlim(0.,6000.)
        ax_bottom.set_yscale("log")
        ax_bottom.grid(axis="y", alpha=0.2)
        style_axis(ax_bottom)
        ax_bottom.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)

    if shared_top_ax is not None and not top_values.empty:
        top_min = top_values.min()
        top_max = top_values.max()
        top_padding = max((top_max - top_min) * 0.05, 1)
        shared_top_ax.set_ylim(top_min - top_padding, top_max + top_padding)

    if shared_bottom_ax is not None and not bottom_values.empty:
        bottom_min = bottom_values.min()
        bottom_max = bottom_values.max()
        shared_bottom_ax.set_ylim(bottom_min * 0.8, bottom_max * 1.2)




def create_asymmetry_figure(table, output_dir):
    """Compare linear slopes for the four main panels in matched units."""
    labels = {
        "a1": "CC – CTH",
        "a2": "COT30+ – CTH10+",
        "a3": "CC – precipitation extent",
        "a4": "Lightning – precipitation intensity",
    }
    growing, decaying = [group[0] for group in FIT_GROUPS]
    slopes = table.pivot(index="Panel", columns="Regime", values="Slope")
    slopes = slopes.reindex(index=list(labels), columns=[growing, decaying])
    valid = np.isfinite(slopes).all(axis=1) & (slopes > 0).all(axis=1)
    ratios = np.log2(slopes.loc[valid, growing] / slopes.loc[valid, decaying])
    limit = max(1.4, ratios.abs().max() + 0.3)
    orange, purple = [group[2] for group in FIT_GROUPS]
    text_color = "#222222"
    fig, ax = plt.subplots(figsize=(11, 9.6), facecolor="white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=.055, right=.945, bottom=.16, top=.8)
    fig.text(.055, .975, "Asymmetry of convective evolution", color=text_color,
             fontsize=19, weight="bold", va="top")
    ax.set(xlim=(-limit, limit), ylim=(-.55, 3.55), yticks=[])
    for side, title, color in [
        (-1, "Weakening", purple),
        (1, "Developing", orange),
    ]:
        for y, text, size, weight in [(1.125, title, 23, "bold"), (1.055, "Larger slope", 17, "normal")]:
            ax.text(.5 + side * .25, y, text, transform=ax.transAxes,
                    ha="center", color=color, fontsize=size, weight=weight)
    ax.spines[:].set_visible(False)
    ax.set_xticks([-1, -.5, 0, .5, 1], ["−1", "−0.5", "0", "0.5", "1"])
    ax.tick_params(colors=text_color, labelsize=16, length=0, pad=13)
    ax.set_axisbelow(True)
    ax.grid(axis="x", linestyle=(0, (4, 4)), color="#dedede", alpha=1, linewidth=1.5)
    ax.axvline(0, color="#888888", linewidth=1.6, zorder=.8)
    ax.set_xlabel("Log₂ (developing slope / weakening slope)", color=text_color,
                  fontsize=18, labelpad=19)
    for i, (panel, label) in enumerate(labels.items()):
        y = 2.92 - i
        ax.text(-.96 * limit, y + .38, f"{panel} · {label}", color=text_color,
                fontsize=17, weight="bold", va="center")
        if panel not in ratios:
            ax.text(.04, y, "Undefined slope ratio", va="center", color=text_color)
            continue
        value = ratios[panel]
        negative = value < 0
        ax.barh(y, value, height=.32, color=purple if negative else orange)
        ax.annotate(f"{value:.2f}", (value, y), xytext=(-9 if negative else 9, 0),
                    textcoords="offset points", ha="right" if negative else "left",
                    va="center", color=text_color, fontsize=17)
    path = output_dir / "figure6_convective_asymmetry.png"
    fig.savefig(path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {path}")


def main():

    # Load the summary statistics for the training videos and clean the data.
    summary_path = config["output_files"]["training_video_summary_temporal"]
    # Read the CSV file containing the summary statistics.
    video_stats_plot_df = clean_variable_df(pd.read_csv(summary_path))
    # Create the main and extra scatter figures using the cleaned data.
    main_table = create_gradient_scatter_figure(video_stats_plot_df, "figure5_gradient_scatter_plots.png")
    if FIT_DEGREE == 1:
        create_asymmetry_figure(main_table, OUTPUT_DIR)
    extra_table = create_extra_scatter_figure(video_stats_plot_df, "figure5_additional_scatter_plots.png")

    # Define the path for saving the Excel file with the convection fits and notes.
    path = OUTPUT_DIR / "figure6_convection_fits.xlsx"
    notes = [
        ("Input", str(summary_path)),
        ("Model", f"Polynomial degree {FIT_DEGREE}, Y regressed on X"),
        ("Cloud cover gradient", "A1 and A3 tables use percentage points per hour (pp/h). Plots use fraction/h."),
        ("A1 slope", "Metres per percentage point of cloud cover"),
        ("A3 slope", "Precipitation extent fraction per percentage point of cloud cover"),
        ("Points", "P5, P25, P50, P75, P95 calculated within class, then averaged equally across classes"),
        ("Lightning panels", "Only videos with positive mean lightning counts"),
        ("R²", "Calculated on the five averaged percentile points"),
        ("95% intervals", "Percentile bootstrap of paired video rows within each class, assuming independent videos"),
        ("Replicates", BOOTSTRAP_SAMPLES),
        ("Seed", BOOTSTRAP_SEED),
        ("Valid fits", "Replicates with finite points and enough distinct X values"),
    ]

    # Write the convection fits and notes to an Excel file.
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in [("Figure 6", main_table), ("Additional", extra_table),
                            ("Methods", pd.DataFrame(notes, columns=["Setting", "Details"]))]:
            table.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
            sheet = writer.sheets[name]
            for column in sheet.columns:
                width = max(len(str(cell.value)) for cell in column)
                sheet.column_dimensions[column[0].column_letter].width = width + 4
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
