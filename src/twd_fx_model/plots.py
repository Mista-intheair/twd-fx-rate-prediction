from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_rate_spread_plot(frame: pd.DataFrame, output_path: str | Path) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    frame[["spread"]].plot(ax=axis, color="#1f5f8b", linewidth=1.2)
    axis.set_title("Interest Differential")
    axis.set_ylabel("Percentage points")
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
