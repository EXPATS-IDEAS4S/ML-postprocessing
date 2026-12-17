"""Shared class styling and label filtering for convection figures."""

import pandas as pd
from matplotlib.lines import Line2D

from utils.plotting.class_colors import colors_per_class_codes_grl

AXIS_LABEL_FONTSIZE = 23
TITLE_FONTSIZE = 23
TICK_LABEL_FONTSIZE = 23
PANEL_LABEL_FONTSIZE = 23
LEGEND_FONTSIZE = 18
CLASS_TO_PLOT = {
    "Class 6": [6],
    "Class 5": [5],
    "Class 9": [9],
    "Class 2": [2],
    "Class 3": [3],
}
CLASSES_IN_LEGEND = [6, 5, 9, 2, 3]


def clean_variable_df(df):
    """
    Clean the variable dataframe by removing rows with label -100 and converting the label column to numeric.
    """
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    return df[df["label"] != -100]


def add_panel_label(ax, label):
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_LABEL_FONTSIZE,
        fontweight="bold",
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.5},
    )


def add_class_legend(fig, left=0.865):
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=colors_per_class_codes_grl[str(label)],
            markeredgecolor=colors_per_class_codes_grl[str(label)],
            markersize=16,
            label=f"Class {label}",
        )
        for label in CLASSES_IN_LEGEND
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(left, 0.5),
        ncol=1,
        frameon=False,
        fontsize=23,
        handletextpad=0.4,
        columnspacing=0.8,
    )
