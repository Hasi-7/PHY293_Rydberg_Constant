"""Plot the PHY293 Hartmann calibration from the source workbook (read-only).

Requires NumPy, Matplotlib, SciPy, and openpyxl.
Use --lambda0 with the instrument's marked value in nm, optionally with its
stated uncertainty (--lambda0-uncertainty), or use --estimate-lambda0 for
a provisional fit when the mark is unavailable. See --help for examples.
"""

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "figures" / "calibration.png"


def read_calibration(path):
    """Read wavelengths, vernier readings, and their recorded uncertainties."""
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book["Sheet1"]
        helium = np.array(list(sheet.iter_rows(
            min_row=2, max_row=4, min_col=2, max_col=7, values_only=True,
        )), dtype=float)
        hydrogen = np.array(list(sheet.iter_rows(
            min_row=8, max_row=10, min_col=2, max_col=5, values_only=True,
        )), dtype=float)
    finally:
        book.close()

    wavelength, reading, uncertainty = np.concatenate((helium, hydrogen), axis=1)
    if not np.isfinite([wavelength, reading, uncertainty]).all():
        raise ValueError("Calibration cells must contain numeric values or cached formulas.")
    if (uncertainty <= 0).any() or np.ptp(uncertainty) != 0:
        raise ValueError("This fit requires a common, positive reading uncertainty.")
    return wavelength, reading, uncertainty[0], helium.shape[1]


def fit_line(wavelength, reading, lambda0):
    x = 1.0 / (wavelength - lambda0)
    design = np.column_stack((x, np.ones_like(x)))
    parameters = np.linalg.lstsq(design, reading, rcond=None)[0]
    residuals = reading - design @ parameters
    return x, design, parameters, residuals


def format_estimate(value, uncertainty):
    """Round the uncertainty to two significant digits and match its place value."""
    places = 1 - math.floor(math.log10(uncertainty))
    decimals = max(0, places)
    return (rf"{round(value, places):.{decimals}f} \pm "
            rf"{round(uncertainty, places):.{decimals}f}")


def plot_calibration(output, x, reading, residuals, n_helium, params, cov,
                     sigma_y, scatter, reduced_chi2, r_squared, lambda0,
                     estimated, lambda0_uncertainty):
    """Show the calibration, shared horizontal uncertainty, and residuals."""
    m, b = params
    u_m, u_b = np.sqrt(np.diag(cov)[-2:])
    fig, (ax, residual_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(8.0, 6.2),
        gridspec_kw={"height_ratios": [2.35, 1]},
    )
    fig.subplots_adjust(left=0.13, right=0.97, top=0.87, bottom=0.16, hspace=0.13)
    fig.text(0.13, 0.955, "Hartmann calibration", fontsize=18, weight="bold")
    if estimated:
        offset = format_estimate(lambda0, np.sqrt(cov[0, 0]))
        subtitle = rf"$\lambda_0 = ({offset})$ nm"
    elif lambda0_uncertainty is not None:
        subtitle = rf"$\lambda_0 = ({lambda0:g} \pm {lambda0_uncertainty:g})$ nm"
    else:
        subtitle = rf"$\lambda_0 = {lambda0:.6g}$ nm"
    fig.text(0.13, 0.915, subtitle, fontsize=11)

    x_line = np.linspace(x.min(), x.max(), 200)
    ax.plot(1e3 * x_line, m * x_line + b, color="#26354a", label="Best fit")
    residual_ax.axhline(0.0, color="#26354a", linewidth=0.9)

    effective_sigma = max(sigma_y, scatter) if estimated else sigma_y
    for label, rows, color, marker in (
        ("Helium", slice(None, n_helium), "#175e96", "o"),
        ("Hydrogen", slice(n_helium, None), "#ab471e", "s"),
    ):
        # dx/dlambda0 = x^2; convert to the same axis units as the markers.
        x_error = None if lambda0_uncertainty is None else 1e3 * x[rows]**2 * lambda0_uncertainty
        for panel, values in ((ax, reading), (residual_ax, residuals)):
            panel.errorbar(
                1e3 * x[rows], values[rows], xerr=x_error, yerr=effective_sigma, fmt=marker,
                color=color, markersize=4.8, capsize=3, elinewidth=1,
                markerfacecolor="none", label=label, zorder=3,
            )

    ax.set_ylabel(r"Scale reading $y$ (divisions)")
    residual_ax.set_ylabel("Residual (divisions)")
    residual_ax.set_xlabel(r"$x = 1/(\lambda-\lambda_0)$ ($10^{-3}$ nm$^{-1}$)")
    residual_ax.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))
    residual_ax.set_ylim(-1.12 * (np.max(np.abs(residuals)) + effective_sigma),
                         1.12 * (np.max(np.abs(residuals)) + effective_sigma))
    for panel in (ax, residual_ax):
        panel.set_axisbelow(True)
        panel.grid(alpha=0.23)
        panel.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.98, 0.05,
        rf"$m = ({format_estimate(m, u_m)})$ div nm" "\n"
        rf"$b = ({format_estimate(b, u_b)})$ div",
        transform=ax.transAxes, ha="right", va="bottom",
    )
    fig.text(
        0.55, 0.04,
        rf"$u_y = {effective_sigma:.3f}\,\mathrm{{div}}\quad "
        rf"s_{{y|x}} = {scatter:.3f}\,\mathrm{{div}}\quad "
        rf"\chi^2_\nu = {reduced_chi2:.3f}\quad R^2 = {r_squared:.4f}$",
        fontsize=10, ha="center", va="center",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: python scripts/plot_calibration.py source.xlsx "
               "--lambda0 286 --lambda0-uncertainty 2",
    )
    parser.add_argument("workbook", type=Path, help="Source .xlsx (opened read-only)")
    offset = parser.add_mutually_exclusive_group(required=True)
    offset.add_argument("--lambda0", type=float, help="Marked instrument constant in nm")
    offset.add_argument("--estimate-lambda0", action="store_true", help="Fit a provisional offset")
    parser.add_argument(
        "--lambda0-uncertainty", type=float,
        help="Stated marked uncertainty in nm; assume 1 sigma only for propagated covariance",
    )
    parser.add_argument(
        "--reading-uncertainty", type=float, metavar="DIV",
        help="Override the common reading uncertainty recorded in the workbook (scale divisions)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output figure path")
    args = parser.parse_args()

    lambda0 = args.lambda0
    estimated = args.estimate_lambda0
    lambda0_uncertainty = args.lambda0_uncertainty
    if lambda0_uncertainty is not None and (
        estimated or not np.isfinite(lambda0_uncertainty) or lambda0_uncertainty <= 0
    ):
        parser.error("--lambda0-uncertainty requires --lambda0 and must be finite and positive.")
    wavelength, reading, sigma_y, n_helium = read_calibration(args.workbook)
    if args.reading_uncertainty is not None:
        if not np.isfinite(args.reading_uncertainty) or args.reading_uncertainty <= 0:
            parser.error("--reading-uncertainty must be finite and positive.")
        sigma_y = args.reading_uncertainty
    if estimated:
        # Profile over the physical branch with the pole below the reference wavelengths.
        def residual_sum_squares(offset_nm):
            residuals = fit_line(wavelength, reading, offset_nm)[-1]
            return residuals @ residuals

        profile_fit = minimize_scalar(
            residual_sum_squares, bounds=(0.0, wavelength.min()), method="bounded",
            options={"xatol": 1e-10},
        )
        if not profile_fit.success:
            raise RuntimeError(profile_fit.message)
        lambda0 = profile_fit.x
    elif not np.isfinite(lambda0) or lambda0 >= wavelength.min():
        parser.error("--lambda0 must be finite and below the shortest reference wavelength.")

    x, jacobian, params, residuals = fit_line(wavelength, reading, lambda0)
    if estimated:
        jacobian = np.column_stack((params[0] * x**2, jacobian))
    dof = wavelength.size - jacobian.shape[1]
    sse = residuals @ residuals
    scatter = np.sqrt(sse / dof)
    chi_square = sse / sigma_y**2
    reduced_chi2 = chi_square / dof
    r_squared = 1 - sse / np.sum((reading - reading.mean()) ** 2)
    # The pseudoinverse gives the linear OLS covariance or, for a free offset,
    # its local Gauss–Newton approximation.
    jacobian_inverse = np.linalg.pinv(jacobian)
    covariance_factor = jacobian_inverse @ jacobian_inverse.T
    nominal_covariance = sigma_y**2 * covariance_factor
    scatter_based_covariance = max(sigma_y, scatter)**2 * covariance_factor
    covariance = scatter_based_covariance if estimated else nominal_covariance

    np.set_printoptions(precision=17)
    m, b = params
    print(f"Source: {args.workbook}")
    print(f"lambda0 (nm) = {lambda0:.17g} ({'provisional' if estimated else 'fixed'})")
    print(f"m (div nm) = {m:.17g}")
    print(f"b (div) = {b:.17g}")
    print(f"Parameter order: ({'lambda0, ' if estimated else ''}m, b)")
    print("Standard uncertainties:", np.sqrt(np.diag(covariance)))
    print("Covariance using assigned reading uncertainty:\n", nominal_covariance)
    print("Covariance using max(assigned, scatter) "
          f"({'adopted' if estimated else 'sensitivity check'}):\n", scatter_based_covariance)
    if not estimated:
        # Differentiate the least-squares normal equations. The nonzero derivative
        # of the design matrix is dx/dlambda0 = x^2; the intercept column is fixed.
        design_derivative = np.column_stack((x**2, np.zeros_like(x)))
        sensitivity = (
            covariance_factor @ (design_derivative.T @ residuals)
            - jacobian_inverse @ (design_derivative @ params)
        )
        print(f"dm/dlambda0 (div) = {sensitivity[0]:.17g}")
        print(f"db/dlambda0 (div/nm) = {sensitivity[1]:.17g}")
        if lambda0_uncertainty is not None:
            shared_gradient = np.r_[1.0, sensitivity]
            total_covariance = lambda0_uncertainty**2 * np.outer(shared_gradient, shared_gradient)
            total_covariance[1:, 1:] += covariance
            print(f"Assuming the stated lambda0 uncertainty ({lambda0_uncertainty:g} nm) is 1 sigma:")
            print("Total covariance in order (lambda0, m, b):\n", total_covariance)
            print("Total standard uncertainties:", np.sqrt(np.diag(total_covariance)))
    print(f"Assigned uncertainty: {sigma_y:.17g} div; residual scatter: {scatter:.17g} div")
    print(f"SSE: {sse:.17g} div^2; R^2: {r_squared:.17g}")
    print(f"chi^2: {chi_square:.17g}; dof: {dof}; reduced chi^2: {reduced_chi2:.17g}; "
          f"upper-tail p: {chi2.sf(chi_square, dof):.17g} (assigned uncertainty)")
    print(f"Reference wavelength range (nm): {wavelength.min():g} to {wavelength.max():g}")
    print(f"x range (nm^-1): {x.min():.17g} to {x.max():.17g}")
    print(f"Observed scale range (div): {reading.min():g} to {reading.max():g}")
    print(f"Fitted scale range (div): {(m*x+b).min():.17g} to {(m*x+b).max():.17g}")
    print("Residuals in workbook order (div):", residuals)
    plot_calibration(args.output, x, reading, residuals, n_helium, params, covariance,
                     sigma_y, scatter, reduced_chi2, r_squared, lambda0, estimated,
                     lambda0_uncertainty)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
