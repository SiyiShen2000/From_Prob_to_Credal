import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from scipy.optimize import brentq, linprog, minimize
from scipy.spatial import ConvexHull
from scipy.special import xlogy
import torch

from credal_gaussian_experiment import minimum_kl_target_in_credal_set

"""
Illustrate CE/KL target selection on a synthetic three-class credal polygon.

Uses the experiment's KL solver and independently checks it against SciPy.
These are geometric examples, not fitted models or experimental observations.
Run: py plot_loss_geometry.py --output-dir loss_geometry_figures
"""


ROOT = Path(__file__).resolve().parent
HEIGHT = np.sqrt(3) / 2
# Probability components are ordered (y_1, y_2, y_3): top, left, right.
SIMPLEX = np.array([[.5, HEIGHT], [0., 0.], [1., 0.]])
VERTICES = np.array([
    [.60, .15, .25], [.40, .45, .15], [.10, .60, .30],
    [.15, .30, .55], [.45, .10, .45],
])
PREDICTIONS = {"inside": np.array([.30, .40, .30]),
               "outside": np.array([.25, .65, .10])}
CE_COLOR, KL_COLOR = "#D55E00", "#0072B2"
MODEL_MARKER_SIZE = 14.5  # Diameter in points, shared by both cases and legends.


def xy(q):
    return np.asarray(q) @ SIMPLEX


def kl(q, p):
    return np.sum(xlogy(q, q) - q * np.log(p), axis=-1)


def solve_and_check(p, case):
    hull = ConvexHull(VERTICES[:, :2])
    A = np.column_stack([hull.equations[:, :2], np.zeros(len(hull.equations))])
    b = -hull.equations[:, 2]
    ce_values = -VERTICES @ np.log(p)
    q_ce = VERTICES[np.argmin(ce_values)]
    as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float64)
    q_kl = minimum_kl_target_in_credal_set(
        as_tensor(np.log(p)[None, :]), as_tensor(VERTICES[None, :, :]),
        torch.ones((1, len(VERTICES)), dtype=torch.bool),
        as_tensor(A[None, :, :]), as_tensor(b[None, :]),
        torch.ones((1, len(b)), dtype=torch.bool),
        feasibility_tol=1e-10,
    )[0].numpy()
    reference_ce = linprog(-np.log(p), A_ub=A, b_ub=b,
                           A_eq=np.ones((1, 3)), b_eq=[1.],
                           bounds=[(0., 1.)] * 3, method="highs")
    reference_kl = minimize(
        lambda q: kl(q, p), VERTICES.mean(axis=0),
        jac=lambda q: np.log(np.maximum(q, 1e-15) / p) + 1.,
        method="SLSQP", bounds=[(1e-12, 1.)] * 3,
        constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1.,
                      "jac": lambda q: np.ones(3)},
                     {"type": "ineq", "fun": lambda q: b - A @ q,
                      "jac": lambda q: -A}],
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    assert reference_ce.success and reference_kl.success
    np.testing.assert_allclose(q_ce, reference_ce.x, atol=1e-8)
    np.testing.assert_allclose(q_kl, reference_kl.x, atol=2e-6)
    assert np.all(A @ q_kl <= b + 1e-9)
    assert np.all(q_kl >= 0) and abs(q_kl.sum() - 1.) < 1e-10
    assert kl(q_kl, p) <= kl(VERTICES, p).min() + 1e-10
    if case == "inside":
        assert np.all(A @ p < b - 1e-3)
        np.testing.assert_allclose(q_kl, p, atol=1e-12)
    else:
        assert np.any(A @ p > b + 1e-3)
        assert np.min(np.abs(A @ q_kl - b)) < 1e-8
        assert np.min(np.linalg.norm(VERTICES - q_kl, axis=1)) > .01
    return q_ce, q_kl, {
        "prediction": p.tolist(), "q_star_ce": q_ce.tolist(),
        "q_star_kl": q_kl.tolist(), "minimum_ce": float(-q_ce @ np.log(p)),
        "minimum_kl": float(kl(q_kl, p)),
        "scipy_kl_target": reference_kl.x.tolist(),
        "scipy_kl_max_abs_difference": float(np.max(np.abs(q_kl - reference_kl.x))),
    }


def outside_kl_contours(p, q_kl):
    """Sample exact KL levels along rays, including the first-contact direction.

    The rays only parameterize contours; they are not optimization trajectories.
    Both levels lie strictly inside the simplex for this illustrative example.
    """
    contact = xy(q_kl) - xy(p)
    contact_angle = np.arctan2(contact[1], contact[0]) % (2 * np.pi)
    angles = np.unique(np.r_[np.linspace(0, 2 * np.pi, 256, endpoint=False), contact_angle])
    minimum = float(kl(q_kl, p))
    contours = []
    for level in (.4 * minimum, minimum):
        points = []
        for theta in angles:
            dx, dy = np.cos(theta), np.sin(theta)
            d1 = dy / HEIGHT
            d3 = dx - .5 * d1
            direction = np.array([d1, -d1 - d3, d3])
            negative = direction < 0
            radius_max = np.min(-p[negative] / direction[negative]) * (1 - 1e-12)
            assert kl(p + radius_max * direction, p) > level
            radius = brentq(lambda r: kl(p + r * direction, p) - level,
                            0., radius_max, xtol=1e-14)
            points.append(p + radius * direction)
        points = np.array(points)
        np.testing.assert_allclose(kl(points, p), level, atol=1e-11, rtol=0)
        assert np.all(points > 0)
        contours.append({"level": level, "xy": xy(points)})
    outer = contours[1]["xy"]
    assert np.min(np.linalg.norm(outer - xy(q_kl), axis=1)) < 1e-9
    # The contacted polygon edge is x=.35; lower-level points stay to its left.
    assert contours[0]["xy"][:, 0].max() < .35 - 1e-3
    assert outer[:, 0].max() <= .35 + 1e-9
    return contours


def export_tikz_contours(contours, output):
    """Export numerical drawing data, shared by the TikZ and Python versions."""
    lines = ["% Generated by plot_loss_geometry.py; KL(q || s_theta(x_i)).",
             "% Coordinates are sampled by root solving, not fitted ellipses."]
    for name, contour in zip(("CredalKLInnerCoordinates", "CredalKLContactCoordinates"), contours):
        lines.append(f"% KL level = {contour['level']:.12g}")
        coordinates = "\n".join(f"({x:.10f},{y:.10f})" for x, y in contour["xy"])
        lines.append("\\def\\" + name + "{%\n" + coordinates + "\n}")
    (output / "kl_level_sets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(case, p, q_ce, q_kl, output, contours=None):
    fig = plt.figure(figsize=(5., 5.5))
    ax = fig.add_axes([.06, .22, .88, .74])
    ax.set_aspect("equal")
    ax.set_xlim(-.075, 1.075)
    ax.set_ylim(-.065, HEIGHT + .075)
    ax.axis("off")
    # The full probability simplex has a different boundary from the inner polygon.
    ax.add_patch(Polygon(SIMPLEX, facecolor="#FAFBFC", edgecolor="#59636E", lw=1.4))
    polygon = xy(VERTICES)
    ax.add_patch(Polygon(polygon, facecolor="#E0E5EA", edgecolor="#586573",
                         lw=1.6, zorder=1))
    if case == "outside":
        for contour, style, alpha in zip(contours, ("--", "-"), (.5, .9)):
            closed = np.vstack([contour["xy"], contour["xy"][0]])
            ax.plot(*closed.T, color=KL_COLOR, linestyle=style, alpha=alpha,
                    linewidth=1.25, zorder=2)
    ax.scatter(*polygon.T, s=18, color="#586573", zorder=4)
    ax.text(.55, .435, r"$M_i$", ha="center", va="center",
            fontsize=19, color="#586573", zorder=4)
    ax.scatter(*xy(q_ce), marker="D", s=85, color=CE_COLOR,
               edgecolors="white", linewidths=.9, zorder=6)
    ax.scatter(*xy(q_kl), marker="*", s=190, color=KL_COLOR,
               edgecolors="white", linewidths=.65, zorder=7)
    ax.scatter(*xy(p), marker="o", s=MODEL_MARKER_SIZE ** 2,
               facecolors="none", edgecolors="#202830", linewidths=1.6, zorder=8)
    ax.annotate(r"$q^\star_{\mathrm{CE}}$", xy(q_ce), xytext=(23, -14),
                textcoords="offset points", ha="center", fontsize=13, color=CE_COLOR)
    if case == "inside":
        ax.annotate(r"$s_\theta(x_i)=q^\star_{\mathrm{KL}}$", xy(p), xytext=(.50, .325),
                    textcoords="data", ha="center", va="center", fontsize=11, color=KL_COLOR)
    else:
        ax.annotate(r"$s_\theta(x_i)$", xy(p), xytext=(.055, .32),
                    textcoords="data", ha="center", va="center", fontsize=10, color="#202830",
                    arrowprops={"arrowstyle": "-", "color": "#59636E", "lw": .7,
                                "shrinkA": 4, "shrinkB": MODEL_MARKER_SIZE / 2 + 2})
        ax.annotate("First contact:\n" + r"$q^\star_{\mathrm{KL}}$", xy(q_kl), xytext=(.51, .29),
                    textcoords="data", ha="center", va="center", fontsize=10, color=KL_COLOR)
    for point, label, offset in zip(SIMPLEX,
            (r"$y_1$", r"$y_2$", r"$y_3$"),
            ((0, 10), (0, -18), (0, -18))):
        ax.annotate(label, point, xytext=offset, textcoords="offset points",
                    ha="center", fontsize=13, color="#374151")
    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor="#202830", markeredgewidth=1.6, markersize=MODEL_MARKER_SIZE,
               label=r"$s_\theta(x_i)$: Model prediction"),
        Line2D([], [], marker="*", linestyle="none", color=KL_COLOR, markersize=12,
               label=r"$q^\star_{\mathrm{KL}}$: KL-optimal target"),
        Line2D([], [], marker="D", linestyle="none", color=CE_COLOR, markersize=7,
               label=r"$q^\star_{\mathrm{CE}}$: CE-optimal target"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025),
               frameon=False, fontsize=10, labelspacing=.65, handletextpad=.7)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_boxes = [(label.get_text(), label.get_window_extent(renderer)) for label in ax.texts]
    for i, (name, box) in enumerate(text_boxes):
        for other_name, other_box in text_boxes[i + 1:]:
            if box.expanded(1.03, 1.03).overlaps(other_box):
                raise RuntimeError(f"Overlapping labels in {case}: {name}, {other_name}")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"ce_kl_prediction_{case}.{extension}", dpi=350, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "loss_geometry_figures")
    parser.add_argument("--case", choices=("all", "inside", "outside"), default="all",
                        help="Regenerate only the requested figure, or both (default).")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    # Validate both examples before writing any output.
    solved = {case: solve_and_check(p, case) for case, p in PREDICTIONS.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    contours = outside_kl_contours(PREDICTIONS["outside"], solved["outside"][1])
    export_tikz_contours(contours, args.output_dir)
    records = {"illustrative_only": True, "vertices": VERTICES.tolist(),
               "component_order": ["y_1 (top)", "y_2 (bottom left)", "y_3 (bottom right)"],
               "prediction_notation": "s_theta(x_i)",
               "credal_set_notation": "M_i",
               "kl_direction": "KL(q || model_prediction)",
               "ce_note": "A vertex minimizer exists; tied optima can include an entire face.",
               "cases": {case: item[2] for case, item in solved.items()},
               "outside_kl_contour_levels": [c["level"] for c in contours]}
    for case, (q_ce, q_kl, _) in solved.items():
        if args.case not in ("all", case):
            continue
        make_figure(case, PREDICTIONS[case], q_ce, q_kl, args.output_dir, contours=contours)
        print(f"{case}: CE target={q_ce}, KL target={q_kl}")
    (args.output_dir / "geometry_data.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8")
    print(f"PASS: feasibility, CE linear program, independent KL SLSQP, inside/edge cases.\n"
          f"Saved requested figures as PNG/PDF/SVG, verified KL contours, and numerical data to {args.output_dir}")


if __name__ == "__main__":
    main()
