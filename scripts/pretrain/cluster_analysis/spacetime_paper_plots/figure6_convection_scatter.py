"""Plot convection gradient percentiles from the training video summary."""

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
    ("cot30plus_gradient", "cth10plus_gradient", "COT30+ gradient", "CTH10+ gradient", "COT30+ vs \n CTH10+"),
    ("cma_gradient", "prec_fraction_gradient", "Cloud cover gradient \n (fraction/h)", "Precip. extent gradient \n (fraction/h)", "Cloud cover vs \n precip. extent"),
    ("euclid_msg_grid_gradient", "precipitation_gradient", "Lightning gradient \n (counts/h)", "Precipitation gradient \n (mm/h)", "Lightning vs \n precipitation"),
]
EXTRA_GRADIENT_SCATTER_PANELS = [    ("cth10plus_gradient", "cot30plus_gradient", "CTH10+ gradient", "COT30+ gradient", "CTH10+ vs COT30+"),
    ("cth_gradient", "cot_gradient", "CTH gradient (m/h)", "COT gradient (COT/h)", "CTH vs COT"),
    ("euclid_msg_grid_gradient", "precipitation_p95_gradient", "Lightning gradient \n (counts/h)", "Precipitation p95 gradient (mm/h)", "Lightning vs precipitation p95"),
]
SCATTER_ROW_HEIGHT_INCHES = 5.5
# (name, classes, color) for the fit through the group-mean P25/P50/P75/P95 points
FIT_GROUPS = [
    ("Growing (5, 6)", [5, 6], "#F16913"),
    ("Decaying (9, 2, 3)", [9, 2, 3], "#54278F"),
]
FIT_DEGREE = 1  # 1 = linear, 2 = quadratic


def plot_gradient_percentile_scatter_panels(fig, grid, video_stats_plot_df, panels=None, label_prefix="a"):
    """Scatter of class gradient percentiles (25, 50, 75, 95) for each pair in panels."""
    panels = GRADIENT_SCATTER_PANELS if panels is None else panels
    class_labels = [label for labels in CLASS_TO_PLOT.values() for label in labels]
    class_df = video_stats_plot_df[video_stats_plot_df["label"].isin(class_labels)]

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
            if not np.isfinite(mean_points).all():
                continue
            coefficients = np.polyfit(mean_points[:, 0], mean_points[:, 1], FIT_DEGREE)
            x_fit = np.linspace(mean_points[:, 0].min(), mean_points[:, 0].max(), 200)
            ax.plot(
                x_fit, np.polyval(coefficients, x_fit), color=group_color, linewidth=3,
                zorder=2,
            )
            print(f"{title} | {group_name}: degree-{FIT_DEGREE} coefficients (highest first) = {coefficients}")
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
    plot_gradient_percentile_scatter_panels(
        fig, grid, video_stats_plot_df, panels=EXTRA_GRADIENT_SCATTER_PANELS, label_prefix=""
    )
    add_gradient_percentile_legend(fig)
    add_class_legend(fig)
    plt.savefig(OUTPUT_DIR / output_filename, dpi=300)
    plt.close(fig)


def create_gradient_scatter_figure(video_stats_plot_df, output_filename):
    print(f"Plotting {output_filename}...")
    fig = plt.figure(figsize=(17, 14))
    grid = fig.add_gridspec(
        2, 2, left=0.08, right=0.74,
        top=0.9, bottom=0.1, hspace=0.6, wspace=0.15,
    )
    plot_gradient_percentile_scatter_panels(
        fig, grid, video_stats_plot_df, label_prefix="a"
    )
    add_gradient_percentile_legend(fig, left=0.76)
    add_class_legend(fig, left=0.76)
    plt.savefig(OUTPUT_DIR / output_filename, dpi=300)
    plt.close(fig)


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




def main():
    summary_path = config["output_files"]["training_video_summary_temporal"]
    video_stats_plot_df = clean_variable_df(pd.read_csv(summary_path))
    create_gradient_scatter_figure(video_stats_plot_df, "figure5_gradient_scatter_plots.png")
    create_extra_scatter_figure(video_stats_plot_df, "figure5_additional_scatter_plots.png")


if __name__ == "__main__":
    main()
