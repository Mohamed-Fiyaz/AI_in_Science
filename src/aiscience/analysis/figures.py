"""Shared look of the report figures (matplotlib): colours, markers and axis style.

The categorical colours are a fixed, colour-blind-checked order (CVD ΔE ≥ 12 between
neighbours). Two of them have less than 3:1 contrast on white, so every figure also
names its series in a legend, gives models distinct marker shapes, and has a table
with the same numbers in its report.
"""

from __future__ import annotations

INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"

#: Fixed categorical order: assigned to series by position, never cycled or by rank.
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#7b61c9")
DOMAIN_COLORS = {"cs": CATEGORICAL[0], "biomed": CATEGORICAL[1]}
#: Second encoding for models, so identity never depends on colour alone.
MARKERS = ("o", "s", "D", "^")


def model_styles(models: list[str]) -> dict[str, dict]:
    """Colour and marker per model, by its position in the sorted model list."""
    if len(models) > len(CATEGORICAL):
        raise ValueError(f"at most {len(CATEGORICAL)} models per figure, got {len(models)}")
    return {
        m: {"color": CATEGORICAL[i], "marker": MARKERS[i]} for i, m in enumerate(sorted(models))
    }


def clean_axes(ax) -> None:
    """Recessive axes: no top/right spine, grey ticks, light horizontal grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
