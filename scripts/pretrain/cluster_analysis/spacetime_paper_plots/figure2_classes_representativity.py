r"""
This code produces the structural layout for Figure 2, with 2 main rows:
- 1st row: a subgrid of 10 rows and 9 columns. Each row starts with a colored
    class box containing the class number, followed by 8 placeholder boxes for
    centroid-video frames ordered in time from left to right.
- 2nd row: a row with 3 plots for class representativity summaries:
        - bar plot for the number of videos per class
        - whisker plot for centroid-distance distributions per class
            Outliers are shown using the default boxplot definition, i.e. points beyond
            $1.5 \times \mathrm{IQR}$ from the first and third quartiles. IQR is the
            interquartile range, i.e. the difference between the third and first quartiles,
            that are 75th and 25th percentiles of the distribution, respectively.
        - plot the distributions of the classes in the northern and southern parts of the domain

Available variants:
- --animate: eight distinct crops per class, smallest stored score first (farthest from the centroid).
- --animate --farthest: centroid representative first, then its seven nearest alternatives.
  The stored score is d′ = 1 − d, so descending scores give ascending distances.
- Figure 2: class box plus the 8 frames of the centroid video for each class.
- Figure 2bis: class box plus the first frame of the centroid video and the
    first frame of the 8 next-largest-distance videos for each class.

Run from this directory:
python figure2_classes_representativity.py --animate --output figure2_animated.apng
python figure2_classes_representativity.py --animate --crop-dir /path/to/1 --output figure2_animated.mp4

MP4 requires ffmpeg on PATH or the imageio-ffmpeg package. Use --template
with the original full-resolution Figure 2 PNG to retain its exact background.


Instructions on how to run to obtain what;
python figure2_classes_representativity.py \
    --animate \
    --farthest \
    --crop-dir /tmp/far2/1 \
    --output figure2_farthest.mp4
It will:
- Select the eight largest \(d'=1-d\) values per class.
- Label columns Centroid, Near 1, …, Near 7.
- Animate all 80 crops synchronously.
- Preserve panels 2b–2d.
The --farthest flag refers to the largest stored values of \(d'\), corresponding to the nearest crops in feature space.
"""

from __future__ import annotations
import pandas as pd

import argparse
import shutil
import subprocess
import tarfile
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import colors as mcolors
from matplotlib.colors import PowerNorm
from matplotlib.gridspec import GridSpec
import numpy as np
try:
    import cmcrameri.cm as cmc
except ImportError:  # pragma: no cover - optional dependency
    cmc = None
BT108_COLORMAP = cmc.romaO_r if cmc is not None else plt.get_cmap("RdBu_r")


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from utils.configs import load_config  # noqa: E402
from utils.plotting.class_colors import colors_per_class_codes_grl  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "process_run_GRL.yaml"
OUTPUT_FILENAME = "figure2_classes_representativity_structure.png"
OUTPUT_FILENAME_BIS = "figure2bis_classes_representativity_structure.png"
N_CLASSES = 10
N_FRAMES = 8
N_ANIMATED_CROPS = 8
N_CLOSEST_VIDEOS = 8
OUTPUT_DPI = 220
TRANSITION_GAMMA = 0.5
FONT_SIZE_TEXT = 23 
# Value range mapped to the greyscale PNG frames (assumed 220-320 K, as in figure 1).
FRAME_BT_MIN = 220.0
FRAME_BT_MAX = 320.0

# load video summary csv file path from config
config = load_config(str(CONFIG_PATH))
CSV_FILES = {
    "training_video_summary": config["output_files"]["training_video_summary"],
    "training_distances": config["output_files"]["training_features_distances_centroid"],
}


def prepare_input_data(*, figure2bis: bool = False):
    """
    prepare input data for the figure scaffold. This function reads the csv of the features and provides
    a dataframe with:
    - filename of the video crop
    - label of the video crop
    - distance from centroid of the video crop
    - datetime span by the video crop

    it also creates a separate dataframe with the same columns but containing the info only for the centroids videos, 
    which will be used to plot the frames in the figure scaffold.
    input:
    - feature csv file
    output:
    - dataframe with the columns: crop, label, distance, time_start, time_end
    """
    features_df = pd.read_csv(CSV_FILES["training_distances"])
    video_summary_df = pd.read_csv(CSV_FILES["training_video_summary"])

    features_required_columns = {"path", "label", "distance"}
    video_summary_required_columns = {"crop", "label", "time_start", "time_end", "lat_mid", "lon_mid"}

    missing_feature_columns = features_required_columns.difference(features_df.columns)
    if missing_feature_columns:
        raise KeyError(
            f"Missing columns in training features distances: {sorted(missing_feature_columns)}. "
            f"Available columns: {list(features_df.columns)}"
        )
    missing_summary_columns = video_summary_required_columns.difference(
        video_summary_df.columns
    )
    if missing_summary_columns:
        raise KeyError(
            f"Missing columns in training video summary: {sorted(missing_summary_columns)}. "
            f"Available columns: {list(video_summary_df.columns)}"
        )

    video_summary_df = video_summary_df.drop_duplicates(
        subset=["crop", "label", "time_start", "time_end"]
    ).copy()

    features_df = features_df.copy()
    features_df["crop"] = features_df["path"].map(lambda value: Path(value).name)
    merged_df = features_df.merge(
        video_summary_df[
            ["crop", "label", "time_start", "time_end", "lat_mid", "lon_mid"]
        ],
        on=["crop", "label"],
        how="inner",
        validate="many_to_one",
    )
    if merged_df.empty:
        raise ValueError(
            "The merged training features and training video summary dataframe is empty. "
            "Check that features 'path' filenames match the video summary 'crop' values."
        )

    merged_df["distance"] = pd.to_numeric(merged_df["distance"], errors="coerce")
    merged_df = merged_df.dropna(subset=["distance"]).copy()

    if figure2bis:
        centroid_indices = merged_df.groupby("label")["distance"].idxmax()
    else:
        # Select the true class centroid representative, i.e. the video with the
        # minimum distance to the class centroid.
        centroid_indices = merged_df.groupby("label")["distance"].idxmin()
    centroid_videos_df = merged_df.loc[centroid_indices].sort_values("label")
    if centroid_videos_df.empty:
        raise ValueError("No centroid videos found in training features distances.")

    return merged_df, centroid_videos_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the layout scaffold for Figure 2 classes representativity."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path. Defaults to the configured figures directory.",
    )
    parser.add_argument(
        "--figure2bis",
        action="store_true",
        help="Plot the Figure 2bis variant with the centroid first frame and the 8 largest-distance videos per class.",
    )
    parser.add_argument(
        "--animate", action="store_true",
        help="Play eight distinct crops per class in sync (APNG or MP4).",
    )
    parser.add_argument(
        "--farthest", action="store_true",
        help="With --animate, select the largest stored scores (d′ = 1 − d), nearest to the centroid first.",
    )
    parser.add_argument("--template", type=Path, help="Original 3960 × 4400 Figure 2 PNG to preserve outside panel 2a.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--archive", type=Path, help="Read selected NetCDF crops from a tar.gz archive.")
    sources.add_argument("--crop-dir", type=Path, help="Directory of extracted NetCDF crops for --animate, in place of PNGs.")
    parser.add_argument("--distances-csv", type=Path, help="Override the training distances CSV.")
    parser.add_argument("--summary-csv", type=Path, help="Override the training video summary CSV.")
    args = parser.parse_args()
    if args.farthest and not args.animate:
        parser.error("--farthest requires --animate")
    if (args.crop_dir or args.archive or args.template) and not args.animate:
        parser.error("--crop-dir, --archive and --template require --animate")
    if args.animate and args.figure2bis:
        parser.error("--animate requires the Figure 2 time series, not Figure 2bis")
    if args.animate and args.output and Path(args.output).suffix.lower() not in {".apng", ".mp4"}:
        parser.error("Use an .apng or .mp4 output path for --animate")
    return args


def resolve_output_path(output_argument: str | None, *, figure2bis: bool = False) -> Path:
    if output_argument:
        output_path = Path(output_argument).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    config = load_config(str(CONFIG_PATH))
    output_dir = Path(config["output_files"]["figures_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = OUTPUT_FILENAME_BIS if figure2bis else OUTPUT_FILENAME
    return output_dir / output_name

def style_axis(ax):
    ax.grid(color="lightgray", linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(width=1.5, length=7)


def style_placeholder_axis(ax: plt.Axes, *, facecolor: str = "#f4f4f4") -> None:
    ax.set_facecolor(facecolor)
    ax.set_xticks([])
    ax.set_yticks([])
    # apply a light gray border
    style_axis(ax)



def style_square_axis(ax: plt.Axes, *, facecolor: str = "#f4f4f4") -> None:
    style_placeholder_axis(ax, facecolor=facecolor)
    ax.spines["right"].set_linewidth(1.5)
    ax.spines["top"].set_linewidth(1.5)
    ax.set_box_aspect(1)


def get_preview_frame_path(row: pd.Series, frame_index: int = 0) -> str | None:
    frame_path = row.get(f"t{frame_index}")
    if isinstance(frame_path, str) and Path(frame_path).exists():
        return frame_path
    return None


def select_animation_crops(features_df: pd.DataFrame, *, farthest: bool = False) -> pd.DataFrame:
    """Rank by the stored score d′ = 1 − d. The legacy farthest flag selects the largest scores."""
    ranked = (
        features_df.loc[features_df["label"].isin(range(N_CLASSES))]
        .sort_values(["label", "distance"], ascending=[True, not farthest], kind="stable")
        .drop_duplicates(["label", "crop"])
        .groupby("label", sort=False)
        .head(N_ANIMATED_CROPS)
        .copy()
    )
    counts = ranked.groupby("label").size().reindex(range(N_CLASSES), fill_value=0)
    if (counts < N_ANIMATED_CROPS).any():
        raise ValueError(f"Too few distinct crops for classes {counts[counts < N_ANIMATED_CROPS].index.tolist()}")
    ranked["rank"] = ranked.groupby("label").cumcount()
    return ranked


def read_netcdf_video(crop: str, folder: Path | None = None, content=None) -> np.ndarray:
    from netCDF4 import Dataset

    with Dataset(str(folder / crop) if folder else crop, memory=content) as dataset:
        temperatures = dataset["IR_108_cm"][:]
    if temperatures.shape[0] != N_FRAMES:
        raise ValueError(f"Expected {N_FRAMES} time steps for {crop}")
    # Reproduce ML_data_generator/plotting/make_img_from_nc.py's gray_r PNGs.
    return plt.get_cmap("gray_r")(mcolors.Normalize(240, 320, clip=True)(temperatures), bytes=True)


def load_animation_videos(ranked, crop_dir=None, archive=None):
    """Read each unique crop once. Scan a compressed archive only once."""
    keys = {row.crop: (row.label, row.rank) for row in ranked.itertuples()}
    if crop_dir:
        return {key: read_netcdf_video(crop, crop_dir) for crop, key in keys.items()}
    if archive is None and not Path(ranked.iloc[0]["t0"]).is_file():
        candidate = Path("/expats-sfs/crops/grl_2026/crops.tar.gz")
        if candidate.is_file():
            archive = candidate
    if archive is None:
        return {
            keys[row["crop"]]: np.stack([plt.imread(row[f"t{i}"]) for i in range(N_FRAMES)])
            for _, row in ranked.iterrows()
        }

    print(f"Reading {len(keys)} selected videos from {archive} ...", flush=True)
    videos = {}
    with tarfile.open(archive, "r|*", bufsize=1024 * 1024) as stream:
        for member in stream:
            crop = Path(member.name).name
            if member.isfile() and crop in keys:
                with stream.extractfile(member) as source:
                    videos[keys.pop(crop)] = read_netcdf_video(crop, content=source.read())
                if not keys:
                    break
    if keys:
        raise FileNotFoundError(f"Missing crops in {archive}: {sorted(keys)}")
    return videos


def draw_class_and_frames(parent_spec, centroid_videos_df, fig: plt.Figure, *, videos=None, artists=None, farthest=False):
    n_columns = N_FRAMES if videos is None else N_ANIMATED_CROPS
    subgrid = parent_spec.subgridspec(
        N_CLASSES,
        n_columns + 1,
        wspace=0.005,
        hspace=0.04,
        width_ratios=[1.0] * (n_columns + 1),
    )
    anchor_ax = None

    # Draw the class boxes in the color of the class
    for class_index in range(N_CLASSES):
        color = colors_per_class_codes_grl.get(str(class_index), "lightgray")

        class_ax = fig.add_subplot(subgrid[class_index, 0])
        if anchor_ax is None:
            anchor_ax = class_ax
        style_square_axis(class_ax, facecolor=color)
        class_ax.spines["right"].set_linewidth(1.5)
        class_ax.spines["top"].set_linewidth(1.5)
        class_ax.text(
            0.5,
            0.5,
            str(class_index),
            ha="center",
            va="center",
            fontsize=FONT_SIZE_TEXT,
            fontweight="bold",
            color="white" if np.mean(mcolors.to_rgb(color)) < 0.45 else "black",
        )

        if class_index == 0:
            class_ax.set_title("Class", fontsize=FONT_SIZE_TEXT, pad=8)

        # draw the frames from the centroids
        centroid_videos_class = centroid_videos_df[
            centroid_videos_df["label"] == class_index
        ]
        for frame_index in range(n_columns):
            frame_ax = fig.add_subplot(subgrid[class_index, frame_index + 1])
            style_square_axis(frame_ax)
            if class_index == 0:
                title = f"T{frame_index + 1}"
                if videos is not None:
                    if farthest:
                        title = "Centroid" if frame_index == 0 else f"Near {frame_index}"
                    else:
                        title = f"Far {frame_index + 1}"
                frame_ax.set_title(title, fontsize=FONT_SIZE_TEXT, pad=8)

            if videos is not None:
                video = videos[class_index, frame_index]
                artists.append((frame_ax.imshow(video[0], aspect="equal"), video))
                continue

            if centroid_videos_class.empty:
                frame_ax.text(
                    0.5,
                    0.5,
                    "missing\ncentroid",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#666666",
                )
                continue

            frame_path_column = f"t{frame_index}"
            frame_path = centroid_videos_class.iloc[0].get(frame_path_column)
            if isinstance(frame_path, str) and Path(frame_path).exists():
                frame_ax.imshow(plt.imread(frame_path), aspect="equal")
            else:
                frame_ax.text(
                    0.5,
                    0.5,
                    f"missing\n{frame_path_column}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#666666",
                )

    return anchor_ax


def select_figure2bis_videos(
    features_df: pd.DataFrame, centroid_videos_df: pd.DataFrame
) -> pd.DataFrame:
    selected_videos_df = (
        features_df.drop(index=centroid_videos_df.index)
        .sort_values(["label", "distance"], ascending=[True, False])
        .groupby("label", group_keys=False)
        .head(N_CLOSEST_VIDEOS)
        .copy()
    )
    return selected_videos_df


def draw_class_centroid_and_figure2bis_videos(
    parent_spec,
    centroid_videos_df: pd.DataFrame,
    figure2bis_videos_df: pd.DataFrame,
    fig: plt.Figure,
):
    subgrid = parent_spec.subgridspec(
        N_CLASSES,
        N_CLOSEST_VIDEOS + 2,
        wspace=0.005,
        hspace=0.04,
        width_ratios=[1.0] * (N_CLOSEST_VIDEOS + 2),
    )
    anchor_ax = None

    for class_index in range(N_CLASSES):
        color = colors_per_class_codes_grl.get(str(class_index), "lightgray")

        class_ax = fig.add_subplot(subgrid[class_index, 0])
        if anchor_ax is None:
            anchor_ax = class_ax
        style_square_axis(class_ax, facecolor=color)
        class_ax.spines["right"].set_linewidth(1.5)
        class_ax.spines["top"].set_linewidth(1.5)
        class_ax.text(
            0.5,
            0.5,
            str(class_index),
            ha="center",
            va="center",
            fontsize=FONT_SIZE_TEXT,
            fontweight="bold",
            color="white" if np.mean(mcolors.to_rgb(color)) < 0.45 else "black",
        )
        if class_index == 0:
            class_ax.set_title("Class", fontsize=FONT_SIZE_TEXT, pad=8)

        centroid_row = centroid_videos_df[centroid_videos_df["label"] == class_index]
        centroid_ax = fig.add_subplot(subgrid[class_index, 1])
        style_square_axis(centroid_ax)
        if class_index == 0:
            centroid_ax.set_title("Centroid", fontsize=FONT_SIZE_TEXT, pad=8)
        if centroid_row.empty:
            centroid_ax.text(
                0.5,
                0.5,
                "missing\ncentroid",
                ha="center",
                va="center",
                fontsize=9,
                color="#666666",
            )
        else:
            frame_path = get_preview_frame_path(centroid_row.iloc[0], frame_index=0)
            if frame_path is not None:
                centroid_ax.imshow(plt.imread(frame_path), aspect="equal")
            else:
                centroid_ax.text(
                    0.5,
                    0.5,
                    "missing\nt0",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#666666",
                )

        closest_rows = figure2bis_videos_df[figure2bis_videos_df["label"] == class_index].reset_index(drop=True)
        for video_index in range(N_CLOSEST_VIDEOS):
            frame_ax = fig.add_subplot(subgrid[class_index, video_index + 2])
            style_square_axis(frame_ax)
            if class_index == 0:
                frame_ax.set_title(f"Far {video_index + 1}", fontsize=FONT_SIZE_TEXT - 2, pad=8)

            if video_index >= len(closest_rows):
                frame_ax.text(
                    0.5,
                    0.5,
                    "missing\nvideo",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#666666",
                )
                continue

            frame_path = get_preview_frame_path(closest_rows.iloc[video_index], frame_index=0)
            if frame_path is not None:
                frame_ax.imshow(plt.imread(frame_path), aspect="equal")
            else:
                frame_ax.text(
                    0.5,
                    0.5,
                    "missing\nt0",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#666666",
                )

    return anchor_ax


def draw_count_placeholder(ax: plt.Axes, features_df: pd.DataFrame) -> None:
    """Plot normalized class population as percent of the total sample count."""
    class_counts = (
        features_df["label"]
        .value_counts()
        .reindex(range(N_CLASSES), fill_value=0)
        .sort_index()
    )
    total_videos = class_counts.sum()
    normalized_counts = class_counts / total_videos
    bar_colors = [
        colors_per_class_codes_grl.get(str(class_label), "lightgray")
        for class_label in normalized_counts.index
    ]

    ax.bar(
        normalized_counts.index,
        normalized_counts.values * 100,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.8,
    )
    ax.set_title(
        "b) Class population",
        fontsize=FONT_SIZE_TEXT,
        pad=8,
        loc="left",
        fontweight="bold",
    )
    ax.set_xlabel("Class", fontsize=FONT_SIZE_TEXT)
    ax.set_ylabel("Percent of total (%)", fontsize=FONT_SIZE_TEXT)
    ax.set_xticks(np.arange(N_CLASSES))
    ax.set_xlim(-0.6, N_CLASSES - 0.4)
    ax.set_ylim(0, 25)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TEXT)
    style_axis(ax)


def draw_distance_placeholder(ax: plt.Axes, features_df: pd.DataFrame) -> None:
    r"""Plot the raw distance distribution per class as boxplots.
    The boxplots are drawn with the default matplotlib definition, i.e. points beyond
    $1.5 \times \mathrm{IQR}$ from the first and third quartiles are 
    considered outliers and plotted as individual points.
    IQR is the interquartile range, i.e. the difference between the third and first quartiles, 
    that are 75th and 25th percentiles of the distribution, respectively.    

    """
    distance_distributions = []
    positions = []
    for class_index in range(N_CLASSES):
        class_distances = features_df.loc[
            features_df["label"] == class_index, "distance"
        ].dropna()
        if class_distances.empty:
            continue
        distance_distributions.append(class_distances.values)
        positions.append(class_index)

    boxplot = ax.boxplot(
        distance_distributions,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        boxprops=dict(facecolor="lightgray", color="black"),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
        medianprops=dict(color="red"),
    )
    for patch, class_index in zip(boxplot["boxes"], positions):
        patch.set_facecolor(
            colors_per_class_codes_grl.get(str(class_index), "lightgray")
        )
    ax.set_title("c) Class compactness", fontsize=FONT_SIZE_TEXT, pad=8, loc="left", fontweight="bold")
    ax.set_xlabel("Class", fontsize=FONT_SIZE_TEXT)
    ax.set_ylabel("Distance distribution", fontsize=FONT_SIZE_TEXT)
    ax.set_xticks(np.arange(N_CLASSES))
    ax.set_xlim(-0.6, N_CLASSES - 0.4)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    style_axis(ax)
    # set font size of x and y tick labels
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TEXT)


def draw_distance_legend(ax: plt.Axes) -> None:
    ax.axis("off")

    y_center = 0.5
    x_low_whisker = 0.08
    x_q1 = 0.24
    x_median = 0.42
    x_q3 = 0.6
    x_high_whisker = 0.76
    box_bottom = y_center - 0.12
    box_top = y_center + 0.12

    ax.plot(
        [x_low_whisker, x_high_whisker],
        [y_center, y_center],
        color="black",
        lw=1.5,
        transform=ax.transAxes,
    )
    ax.plot(
        [x_low_whisker, x_low_whisker],
        [box_bottom, box_top],
        color="black",
        lw=1.5,
        transform=ax.transAxes,
    )
    ax.plot(
        [x_high_whisker, x_high_whisker],
        [box_bottom, box_top],
        color="black",
        lw=1.5,
        transform=ax.transAxes,
    )
    ax.add_patch(
        plt.Rectangle(
            (x_q1, box_bottom),
            x_q3 - x_q1,
            box_top - box_bottom,
            facecolor="lightgray",
            edgecolor="black",
            transform=ax.transAxes,
        )
    )
    ax.plot([x_median, x_median], [box_bottom, box_top], color="red", lw=1.8, transform=ax.transAxes)
    ax.plot(
        [0.02, 0.84],
        [y_center, y_center],
        marker="o",
        linestyle="None",
        color="black",
        markersize=4,
        transform=ax.transAxes,
    )

    legend_lines = [
        (x_low_whisker, "lower\nwhisker"),
        (x_q1, "25th"),
        (x_median, "50th"),
        (x_q3, "75th"),
        (x_high_whisker, "upper\nwhisker"),
    ]

    for x_value, label in legend_lines:
        ax.text(x_value, box_top + 0.08, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=13)

    ax.text(
        x_median,
        box_bottom - 0.12,
        "red line = median",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=13,
    )
    ax.text(0.87, y_center, "outlier", transform=ax.transAxes, ha="left", va="center", fontsize=13)

def draw_spatial_placeholder(ax: plt.Axes, fig: plt.Figure, features_df) -> None:
    """"
    code to plot the distributions of the classes in the northern and southern parts of the domain
    plot the amount of videos for each class occurring in the lower part od the domain as barplot. 
    Add to the same barplot but hatched the amount of videos for each class occurring in the upper part of the domain.

    """
    # calculate median lat of the domain
    lat_mid_domain_split = 42+(52-42)/2

    # select all videos with lat_mid above the latitude that splits the domain in two equal parts, and count the amount of videos for each class
    lower_domain_df = features_df[features_df["lat_mid"] < lat_mid_domain_split]
    upper_domain_df = features_df[features_df["lat_mid"] >= lat_mid_domain_split]

    # plot barplot for the lower domain
    lower_class_counts = (
        lower_domain_df["label"]
        .value_counts()
        .reindex(range(N_CLASSES), fill_value=0)
        .sort_index()
    )
    upper_class_counts = (
        upper_domain_df["label"]
        .value_counts()
        .reindex(range(N_CLASSES), fill_value=0)
        .sort_index()
    )
    class_positions = np.arange(N_CLASSES)
    bar_width = 0.38
    bar_colors = [
        colors_per_class_codes_grl.get(str(class_label), "lightgray")
        for class_label in class_positions
    ]

    ax.bar(
        class_positions - bar_width / 2,
        lower_class_counts.values,
        width=bar_width,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.8,
        label="Southern",
    )
    ax.bar(
        class_positions + bar_width / 2,
        upper_class_counts.values,
        width=bar_width,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.8,
        hatch="//",
        label="Northern",
    )
    ax.set_title(
        "d) Class spatial \n distribution over \n the domain",
        fontsize=FONT_SIZE_TEXT,
        pad=8,
        loc="left",
        fontweight="bold",
    )
    ax.set_xlabel("Class", fontsize=FONT_SIZE_TEXT)
    ax.set_ylabel("Number of videos", fontsize=FONT_SIZE_TEXT)
    ax.set_xticks(np.arange(N_CLASSES))
    ax.set_xlim(-0.6, N_CLASSES - 0.4)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TEXT)
    legend_handles = [
        Patch(facecolor="white", edgecolor="black", label="Southern"),
        Patch(
            facecolor="white",
            edgecolor="black",
            hatch="//",
            label="Northern",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        fontsize=FONT_SIZE_TEXT - 2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
    )
    style_axis(ax)

def build_figure(*, figure2bis: bool = False, artists=None, crop_dir=None, archive=None, farthest=False) -> plt.Figure:

    # call function to create input dataset
    features_df, centroid_videos_df = prepare_input_data(figure2bis=figure2bis)
    figure2bis_videos_df = (
        select_figure2bis_videos(features_df, centroid_videos_df)
        if figure2bis
        else None
    )

    # Create the main figure and the outer grid for the two main rows
    fig = plt.figure(figsize=(18, 20), constrained_layout=False)
    outer = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[3.0, 1.1],
        hspace=0.18,
    )

    if figure2bis:
        top_row_anchor_ax = draw_class_centroid_and_figure2bis_videos(
            outer[0],
            centroid_videos_df,
            figure2bis_videos_df,
            fig,
        )
    else:
        videos = None
        if artists is not None:
            ranked = select_animation_crops(features_df, farthest=farthest)
            videos = load_animation_videos(ranked, crop_dir, archive)
        top_row_anchor_ax = draw_class_and_frames(
            outer[0], centroid_videos_df, fig, videos=videos, artists=artists, farthest=farthest
        )

    bottom = outer[1].subgridspec(
        2,
        3,
        height_ratios=[1.0, 0.18],
        hspace=0.45,
        wspace=0.5,
    )

    # Create the three summary plots in the bottom row
    count_ax = fig.add_subplot(bottom[0, 0])
    distance_ax = fig.add_subplot(bottom[0, 1])
    spatial_ax = fig.add_subplot(bottom[0, 2])

    # Draw placeholders for the three summary plots
    draw_count_placeholder(count_ax, features_df)
    draw_distance_placeholder(distance_ax, features_df)
    draw_spatial_placeholder(spatial_ax, fig, features_df)

    # Create empty axes for the two empty helper slots
    empty_cbar_left = fig.add_subplot(bottom[1, 0])
    empty_cbar_middle = fig.add_subplot(bottom[1, 1])
    empty_cbar_left.axis("off")
    empty_cbar_middle.axis("off")

    # set font globally
    plt.rcParams.update({"font.size": 20, "font.family": "sans-serif"})

    # tight layout and save figure
    #fig.tight_layout()
    fig.subplots_adjust(left=0.08, right=0.91, top=0.94, bottom=0.08)

    frames_bbox = outer[0].get_position(fig)
    frames_cbar_ax = fig.add_axes(
        [frames_bbox.x1 + 0.01, frames_bbox.y0 + 0.2 * frames_bbox.height, 0.012, 0.6 * frames_bbox.height]
    )
    frames_colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=mcolors.Normalize(vmin=FRAME_BT_MIN, vmax=FRAME_BT_MAX), cmap="gray"),
        cax=frames_cbar_ax,
    )
    frames_colorbar.set_label("Brightness temperature 10.8 µm (K)", fontsize=FONT_SIZE_TEXT - 4)
    frames_colorbar.ax.tick_params(labelsize=FONT_SIZE_TEXT - 6)

    distance_bbox = distance_ax.get_position()
    legend_height = 0.05
    legend_bottom = max(0.02, distance_bbox.y0 - 0.09)
    distance_legend_ax = fig.add_axes(
        [distance_bbox.x0, legend_bottom, distance_bbox.width, legend_height]
    )
    draw_distance_legend(distance_legend_ax)

    if top_row_anchor_ax is not None:
        anchor_bbox = top_row_anchor_ax.get_position()
        count_bbox = count_ax.get_position()
        fig.text(
            count_bbox.x0,
            anchor_bbox.y1 + 0.03,
            "a) Class representation" if not figure2bis else "a) Class representation: centroid and largest-distance videos",
            fontsize=FONT_SIZE_TEXT,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    return fig


def save_animation(fig, artists, output_path: Path, template=None) -> None:
    """Play all selected crops at the same relative time step."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image

    fig.set_dpi(OUTPUT_DPI)
    canvas = FigureCanvasAgg(fig)
    background = None
    if template:
        with Image.open(template) as original:
            background = original.convert("RGBA")
        if background.size != (3960, 4400):
            raise ValueError("--template requires the original 3960 × 4400 Figure 2 layout")
        # Pixel bounds of the headings and framed cells in the published layout.
        regions = [(690, 183, 3590, 255)]
        regions.extend(
            (x, y, x + 248, y + 248)
            for y in range(264, 2560, 255)
            for x in (739, 1105, 1470, 1836, 2201, 2566, 2932, 3297)
        )
    frames = []
    for step in range(N_FRAMES):
        for image, video in artists:
            image.set_data(video[step])
        canvas.draw()
        rendered = Image.fromarray(np.asarray(canvas.buffer_rgba()))
        if background is None:
            frames.append(rendered.copy())
        else:
            frame = background.copy()
            for box in regions:
                frame.paste(rendered.crop(box), box)
            frames.append(frame)

    if output_path.suffix.lower() == ".mp4":
        # Preserve the full-resolution first frame before FFmpeg scales the video.
        snapshot = output_path.with_name(f"{output_path.stem}_first_frame.png")
        frames[0].save(snapshot, dpi=(OUTPUT_DPI, OUTPUT_DPI))
        print(f"Saved first frame to {snapshot}")

        encoder = shutil.which("ffmpeg")
        if not encoder:
            from imageio_ffmpeg import get_ffmpeg_exe
            encoder = get_ffmpeg_exe()
        width, height = frames[0].size
        command = [
            encoder, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{width}x{height}", "-framerate", "2", "-i", "pipe:0",
            "-vf", "scale=1944:2160:flags=lanczos,fps=24", "-c:v", "libx264",
            "-crf", "13", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            with process.stdin:
                for frame in frames:
                    process.stdin.write(frame.tobytes())
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        return

    frames[0].save(
        output_path, format="PNG", save_all=True, append_images=frames[1:],
        duration=500, loop=0, dpi=(OUTPUT_DPI, OUTPUT_DPI),
    )


def main() -> None:
    args = parse_args()
    if args.animate:
        # The mounted paper dataset stores the two training tables together.
        summary = Path(config["output_files"]["training_video_summary_temporal"])
        for key, path in CSV_FILES.items():
            fallback = summary if key == "training_video_summary" else summary.with_name(Path(path).name)
            if not Path(path).is_file() and fallback.is_file():
                CSV_FILES[key] = fallback
    if args.distances_csv:
        CSV_FILES["training_distances"] = args.distances_csv
    if args.summary_csv:
        CSV_FILES["training_video_summary"] = args.summary_csv
    output_path = resolve_output_path(args.output, figure2bis=args.figure2bis)
    if args.figure2bis:
        print("Generating Figure 2bis with centroid previews and largest-distance videos per class.")
    if args.animate:
        artists = []
        fig = build_figure(
            artists=artists, crop_dir=args.crop_dir, archive=args.archive, farthest=args.farthest
        )
        if not args.output:
            suffix = "_farthest" if args.farthest else ""
            output_path = output_path.with_name(f"{output_path.stem}{suffix}.apng")
        try:
            save_animation(fig, artists, output_path, args.template)
        finally:
            plt.close(fig)
        print(f"Saved animated Figure 2 to {output_path}")
        return
    fig = build_figure(figure2bis=args.figure2bis)
    fig.savefig(output_path, dpi=OUTPUT_DPI)
    plt.close(fig)
    if args.figure2bis:
        print(f"Saved Figure 2bis to {output_path}")
        return
    print(f"Saved figure scaffold to {output_path}")


if __name__ == "__main__":
    main()


