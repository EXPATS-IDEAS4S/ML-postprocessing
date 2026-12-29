"""Plot class-wise convection time series and changes across training videos.

Input:
    Seven training time-series CSVs configured in
    ``configs/process_run_GRL.yaml``: cloud-top height (CTH), cloud optical
    thickness (COT), lightning counts, CTH10+ and COT30+ area fractions, cloud
    cover (CMA), and precipitation. Rows are cleaned with
    ``clean_variable_df`` and are expected to include crop, class label, time,
    and the configured variable-value columns.

Processing:
    Keep the first eight time-ordered frames for each crop, using only complete
    eight-frame crops and excluding unclassified rows (label -100). For each
    class and frame, calculate the 25th, 50th, and 75th percentiles of the
    configured summary/value column. Plot changes relative to frame 0 and
    annotate the fitted linear slope across frames for each class. Lightning
    data is restricted to crops with a positive total count.

Outputs:
    Both images are saved in the configured ``output_files.figures_dir``:
    - ``figure4_convection_characterization.png``: four selected variables
      (CTH, cloud cover, precipitation, and CTH10+ area fraction).
    - ``figure5_additional_finite_differences.png``: all seven variables.
    In both figures, lines show class-wise changes from frame 0 across the
    configured convective groups; slope annotations use each class's central
    (50th-percentile) time series.

author: Claudia Acquistapace
Date: 2026-12-17, reviewed by Claudia Acquistapace on 27 December 2026

"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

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

TIME_SERIES_LINEWIDTH = 4
TIME_SERIES_PERCENTILE_LINEWIDTH = 2.2
TIME_SERIES_MARKER_SIZE = 10
TIME_SERIES_PERCENTILES_TO_PLOT = ["25", "50", "75"]
MAIN_ROW_HSPACE = 0.35
LOWER_TIME_SERIES_ROW_SHIFT = 0.04
TIME_SERIES_ROW_HEIGHT_INCHES = 5.0
CSV_FILES = {
    "training_csv_cth": config["output_files"]["training_csv_cth"],
    "training_csv_cot": config["output_files"]["training_csv_cot"],
    "training_csv_euclid_msg_grid": config["output_files"]["training_csv_euclid_msg_grid"],
    "training_csv_cth10plus": config["output_files"]["training_csv_cth10plus"],
    "training_csv_cot30plus": config["output_files"]["training_csv_cot30plus"],
    "training_csv_cma": config["output_files"]["training_csv_cma"],
    "training_csv_precipitation": config["output_files"]["training_csv_precipitation"],
}
N_FRAMES = 8
PERCENTILE_COLUMNS = ["25", "50", "75", "95"]
SLOPE_DECIMALS = 2
PLOT_SPECS = {
    "cth": {
        "csv_key": "training_csv_cth",
        "mode": "percentiles",
        "summary_column": "50",
        "ylabel_abs": "Cloud-top height (m)",
        "ylabel_delta": "$\\Delta$Cloud-top\nheight (m)",
        "slope_unit": "m/frame",
    },
    "cot": {
        "csv_key": "training_csv_cot",
        "mode": "percentiles",
        "ylabel_abs": "Cloud optical thickness",
        "ylabel_delta": r"$\Delta$COT",
        "slope_unit": "COT/frame",
    },
    "euclid_msg_grid": {
        "csv_key": "training_csv_euclid_msg_grid",
        "mode": "single_column",
        "value_column": "None",
        "scale": 1,
        "ylabel_abs": "Lightning counts",
        "ylabel_delta": r"$\Delta$Lightning counts",
        "slope_unit": "counts/frame",
    },
    "cth10plus": {
        "csv_key": "training_csv_cth10plus",
        "mode": "single_column",
        "value_column": "fraction",
        "scale": 100,
        "ylabel_abs": "CTH10+ area fraction (%)",
        "ylabel_delta": r"$\Delta$CTH10+ area fraction (%)",
        "slope_unit": "%/frame",
    },
    "cot30plus": {
        "csv_key": "training_csv_cot30plus",
        "mode": "single_column",
        "value_column": "fraction",
        "scale": 100,
        "ylabel_abs": "COT30+ area fraction (%)",
        "ylabel_delta": r"$\Delta$COT30+ area fraction (%)",
        "slope_unit": "%/frame",
    },
    "cma": {
        "csv_key": "training_csv_cma",
        "mode": "single_column",
        "value_column": "None",
        "scale": 100,
        "ylabel_abs": "Cloud cover (%)",
        "ylabel_delta": r"$\Delta$Cloud cover (%)",
        "slope_unit": "%/frame",
    },
    "precipitation": {
        "csv_key": "training_csv_precipitation",
        "mode": "percentiles",
        "summary_column": "sum[mm]",
        "ylabel_abs": "Cumulative Precipitation (mm)",
    "ylabel_delta": "$\\Delta$Cumulative\nPrecipitation (mm)",
        "slope_unit": "mm/frame",
    },
}

PLOTS_SPEC_SELECTED = {
    "cth": PLOT_SPECS["cth"],
    "cma": PLOT_SPECS["cma"],
    "precipitation": PLOT_SPECS["precipitation"],
    "cth10plus": PLOT_SPECS["cth10plus"],
}


def load_variable_dataframe(csv_path):
    return pd.read_csv(csv_path)


def load_all_datasets():
    """Load the time-series CSVs for the plotted variables using all samples (no distance selection)."""
    variable_dfs = {}
    for variable_name, plot_spec in PLOT_SPECS.items():
        variable_df = load_variable_dataframe(CSV_FILES[plot_spec["csv_key"]])
        variable_df = clean_variable_df(variable_df)
        if variable_name == "euclid_msg_grid":
            lightning_per_crop = pd.to_numeric(variable_df[plot_spec["value_column"]], errors="coerce").groupby(variable_df["crop"]).transform("sum")
            variable_df = variable_df[lightning_per_crop > 0]
        variable_dfs[variable_name] = variable_df

    return variable_dfs


def create_finite_difference_figure(variable_dfs, output_filename):
    """Time-series rows (delta from frame 0, slope annotations) for all variables."""
    print(f"Plotting {output_filename}...")
    n_rows = len(PLOT_SPECS)
    n_columns = len(CLASS_TO_PLOT)
    fig = plt.figure(figsize=(25, TIME_SERIES_ROW_HEIGHT_INCHES * n_rows + 1.5))
    grid = fig.add_gridspec(
        n_rows, n_columns, left=0.08, right=0.84, top=0.96, bottom=0.05,
        hspace=MAIN_ROW_HSPACE, wspace=0.12,
    )
    axes = np.empty((n_rows, n_columns), dtype=object)
    for row in range(n_rows):
        for column in range(n_columns):
            axes[row, column] = fig.add_subplot(
                grid[row, column], sharey=axes[row, 0] if column else None
            )

    for i, (variable_name, plot_spec) in enumerate(PLOT_SPECS.items()):
        plot_time_series_row(
            axes[i, :],
            variable_dfs[variable_name],
            class_2_plot=CLASS_TO_PLOT,
            variable_name=variable_name,
            plot_spec=plot_spec,
            show_xlabel=i == n_rows - 1,
            row_index=i,
        )
        for ax in axes[i, 1:]:
            ax.tick_params(axis="y", labelleft=False)

    add_class_legend(fig)
    add_percentile_legend(fig, frameon=False)
    plt.savefig(OUTPUT_DIR / output_filename, dpi=300)
    plt.close(fig)


def create_time_series_figure(variable_dfs, output_filename):
    print(f"Plotting {output_filename}...")
    n_rows = len(PLOTS_SPEC_SELECTED)
    n_columns = len(CLASS_TO_PLOT)
    fig = plt.figure(figsize=(25, TIME_SERIES_ROW_HEIGHT_INCHES * n_rows + 1.5))
    grid = fig.add_gridspec(
        n_rows, n_columns, left=0.08, right=0.84,
        top=0.96, bottom=0.05,
        hspace=MAIN_ROW_HSPACE, wspace=0.12,
    )

    axes = np.empty((n_rows, n_columns), dtype=object)
    for row in range(n_rows):
        for column in range(n_columns):
            axes[row, column] = fig.add_subplot(
                grid[row, column], sharey=axes[row, 0] if column else None
            )

    for i, (variable_name, plot_spec) in enumerate(PLOTS_SPEC_SELECTED.items()):
        plot_time_series_row(axes[i, :],
                            variable_dfs[variable_name],
                            class_2_plot=CLASS_TO_PLOT,
                            variable_name=variable_name,
                            plot_spec=plot_spec,
                            show_xlabel=i == len(PLOTS_SPEC_SELECTED) - 1,
                            row_index=i)
        for ax in axes[i, 1:]:
            ax.tick_params(axis="y", labelleft=False)

    add_class_legend(fig)
    add_percentile_legend(fig, frameon=False)
    plt.savefig(OUTPUT_DIR / output_filename, dpi=300)
    plt.close(fig)


def get_time_series_value_column(plot_spec):
    if plot_spec["mode"] == "percentiles":
        return plot_spec.get("summary_column", "50")
    return plot_spec["value_column"]


def get_available_time_series_percentiles(df):
    return [column for column in TIME_SERIES_PERCENTILES_TO_PLOT if column in df.columns]


def compute_frame_index_percentiles(class_df, value_column, scale):
    percentiles = [int(column) / 100 for column in TIME_SERIES_PERCENTILES_TO_PLOT]
    class_time_series = (
        class_df.groupby("frame_index")[value_column]
        .quantile(percentiles)
        .unstack()
        .reset_index()
    )
    class_time_series = class_time_series.rename(
        columns={percentile: str(int(percentile * 100)) for percentile in percentiles}
    )
    percentile_columns = get_available_time_series_percentiles(class_time_series)
    class_time_series[percentile_columns] = class_time_series[percentile_columns] * scale
    return class_time_series


def prepare_class_time_series(variable_df, plot_spec):
    variable_df = variable_df.copy()
    variable_df["time"] = pd.to_datetime(variable_df["time"], errors="coerce")
    required_columns = ["crop", "label", "time"]
    value_column = get_time_series_value_column(plot_spec)

    if plot_spec["mode"] == "percentiles":
        for column in PERCENTILE_COLUMNS:
            variable_df[column] = pd.to_numeric(variable_df[column], errors="coerce")
        if value_column not in PERCENTILE_COLUMNS:
            variable_df[value_column] = pd.to_numeric(variable_df[value_column], errors="coerce")
        required_columns.append(value_column)
    else:
        variable_df[value_column] = pd.to_numeric(variable_df[value_column], errors="coerce")
        required_columns.append(value_column)

    variable_df = variable_df.dropna(subset=required_columns)
    variable_df = variable_df[variable_df["label"] != -100]

    class_time_series_by_label = {}
    for class_label in sorted(variable_df["label"].dropna().astype(int).unique()):
        class_df = variable_df[variable_df["label"] == class_label].copy()
        class_df = class_df.sort_values(["crop", "time"])
        class_df["frame_index"] = class_df.groupby("crop").cumcount()
        class_df = class_df[class_df["frame_index"] < N_FRAMES]

        complete_crops = class_df.groupby("crop")["frame_index"].nunique()
        complete_crops = complete_crops[complete_crops == N_FRAMES].index
        class_df = class_df[class_df["crop"].isin(complete_crops)]
        if class_df.empty:
            continue

        scale = plot_spec.get("scale", 1)
        class_time_series = compute_frame_index_percentiles(class_df, value_column, scale)

        class_time_series_by_label[class_label] = class_time_series

    return class_time_series_by_label


def plot_variable_time_series_on_axes(
    axes,
    variable_name,
    plot_spec,
    class_time_series_by_label,
    show_xlabel=False,
    row_index=0,
):
    frames = np.arange(N_FRAMES)

    for column_index, (ax, (group_name, class_labels)) in enumerate(zip(axes, CLASS_TO_PLOT.items())):
        add_panel_label(ax, f"{chr(ord('a') + row_index)}{column_index + 1}")
        if row_index == 0:
            ax.set_title(group_name, fontsize=TITLE_FONTSIZE, fontweight="bold")
        plotted_classes = [
            class_label for class_label in class_labels if class_label in class_time_series_by_label
        ]

        if not plotted_classes:
            ax.text(
                0.5,
                0.5,
                f"No classes available for {group_name}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(group_name.title(), fontsize=TITLE_FONTSIZE)
            style_axis(ax)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
            continue

        annotation_entries = []

        for class_label in plotted_classes:
            series_df = class_time_series_by_label[class_label]
            percentile_columns = get_available_time_series_percentiles(series_df)
            if percentile_columns:
                for percentile_column in percentile_columns:
                    percentile_values = series_df[percentile_column].to_numpy()
                    percentile_delta = percentile_values - percentile_values[0]
                    if percentile_column == "50":
                        linestyle = "-"
                    elif percentile_column == "25":
                        linestyle = ":"
                    else:
                        linestyle = "--"
                    marker = "o" if percentile_column == "50" else None
                    ax.plot(
                        frames,
                        percentile_delta,
                        color=colors_per_class_codes_grl[str(class_label)],
                        linestyle=linestyle,
                        marker=marker,
                        linewidth=TIME_SERIES_LINEWIDTH if percentile_column == "50" else TIME_SERIES_PERCENTILE_LINEWIDTH,
                        markersize=TIME_SERIES_MARKER_SIZE,
                        alpha=1.0 if percentile_column == "50" else 0.75,
                        label=f"Class {class_label}",
                    )
                central_series = series_df["50"].to_numpy()
            else:
                mean = series_df["mean"].to_numpy()
                delta = mean - mean[0]
                ax.plot(
                    frames,
                    delta,
                    color=colors_per_class_codes_grl[str(class_label)],
                    marker="o",
                    linewidth=TIME_SERIES_LINEWIDTH,
                    markersize=TIME_SERIES_MARKER_SIZE,
                    label=f"Class {class_label}",
                )
                central_series = mean

            slope = np.polyfit(frames, central_series, 1)[0]
            annotation_entries.append(
                {
                    "text": f"{slope:+.{SLOPE_DECIMALS}f}",
                    "color": colors_per_class_codes_grl[str(class_label)],
                }
            )

        ax.axhline(0, color="0.35", linewidth=1)
        if annotation_entries:
            bbox_style = {"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 2.0}
            x_positions = np.linspace(0.2, 0.8, num=len(annotation_entries))
            for x_position, entry in zip(x_positions, annotation_entries):
                ax.text(
                    x_position,
                    0.06,
                    entry["text"],
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=21,
                    color=entry["color"],
                    fontweight="bold",
                    bbox=bbox_style,
                )
        if column_index == 0:
            ax.set_ylabel(plot_spec["ylabel_delta"], fontsize=AXIS_LABEL_FONTSIZE)
        else:
            ax.set_ylabel("")
        if show_xlabel:
            ax.set_xlabel("Frame index", fontsize=AXIS_LABEL_FONTSIZE)
        else:
            ax.set_xlabel("")
        if column_index == len(CLASS_TO_PLOT) - 1:
            ax.text(
                0.98,
                0.98,
                f"gradient units: \n {plot_spec['slope_unit']}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=18,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 2.0},
            )
        ax.grid(axis="y", alpha=0.2)
        style_axis(ax)
        ax.set_xticks(frames)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)

def add_percentile_legend(fig, frameon=False):
    handles = [
        Line2D(
            [0],
            [0],
            color="0.25",
            linestyle=":",
            linewidth=TIME_SERIES_PERCENTILE_LINEWIDTH,
            label="25th percentile",
        ),
        Line2D(
            [0],
            [0],
            color="0.25",
            linestyle="-",
            marker="o",
            linewidth=TIME_SERIES_LINEWIDTH,
            markersize=TIME_SERIES_MARKER_SIZE,
            label="50th percentile",
        ),
        Line2D(
            [0],
            [0],
            color="0.25",
            linestyle="--",
            linewidth=TIME_SERIES_PERCENTILE_LINEWIDTH,
            label="75th percentile",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.865, 0.33),
        ncol=1,
        frameon=frameon,
        fontsize=LEGEND_FONTSIZE,
        handletextpad=0.6,
        columnspacing=0.8,
    )


def tighten_lower_time_series_spacing(axes, shift=LOWER_TIME_SERIES_ROW_SHIFT):
    for row_index in range(2, axes.shape[0]):
        row_shift = shift * (row_index - 1)
        for ax in axes[row_index, :]:
            position = ax.get_position()
            ax.set_position([
                position.x0,
                position.y0 + row_shift,
                position.width,
                position.height,
            ])
    
def plot_time_series_row(
    axes,
    variable_df,
    class_2_plot,
    variable_name,
    plot_spec,
    show_xlabel=False,
    row_index=0,
):
    """Plot the temporal delta series for one variable across the class axes."""
    class_time_series_by_label = prepare_class_time_series(variable_df, plot_spec)
    plot_variable_time_series_on_axes(
        axes,
        variable_name,
        plot_spec,
        class_time_series_by_label,
        show_xlabel=show_xlabel,
        row_index=row_index,
    )


def main():
    variable_dfs = load_all_datasets()
    create_time_series_figure(variable_dfs, "figure4_convection_characterization.png")
    create_finite_difference_figure(variable_dfs, "figure5_additional_finite_differences.png")


if __name__ == "__main__":
    main()
