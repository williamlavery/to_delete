from __future__ import division, print_function

import ast
import inspect
import time

import numpy as np
import sympy as sp
import torch

from gplearn._program import _Function
from gplearn.functions import make_function
from gplearn.genetic import SymbolicRegressor
from pysr import PySRRegressor
from sympy import symbols, lambdify


from helpers.utils import (
    _get_species_u,
    build_save_path,
    build_save_base,
    should_skip_all,
    save_figure,
    to_torch,
    hist_properties,
    hist_properties_wrapper
)

# ---------------------------------------------------------------------
# Symbolic helpers
# ---------------------------------------------------------------------

def symbolic_from_function(func, var_name='u'):
    """
    Extract a SymPy expression from a simple Python function `func(u)`.
    """
    # Get source code
    source = inspect.getsource(func).strip()

    # Parse the function's AST
    tree = ast.parse(source)

    # Get the return statement's expression
    return_node = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Return)
    )

    # Create a mapping for allowed names (e.g., math, np, etc.)
    allowed_names = func.__globals__.copy()

    # Create symbolic variable
    u = sp.Symbol(var_name)

    # Evaluate the return expression in symbolic context
    expr = eval(
        compile(ast.Expression(return_node.value), "<ast>", "eval"),
        {**allowed_names, var_name: u}
    )

    return expr


def sym_conv(sym_expr):
    """
    Replace x0 -> u and print simplified expression.
    """
    x0, u = symbols('x0 u')
    sym_expr_sub_simplified = sym_expr.subs(x0, u).simplify()
    print("Final symbolic expression for D(u):")
    print(sp.expand(sym_expr_sub_simplified))
    return sym_expr_sub_simplified



def round_numbers(expr, sig_figs=2):
    """Round all Float numbers in a SymPy expression to given significant figures."""
    def round_sf(x, s):
        return float(f"{x:.{s}g}")  # convert to float with s significant figs

    return expr.xreplace({
        n: sp.Float(round_sf(n, sig_figs))
        for n in expr.atoms(sp.Float)
    })

def sym_conv_rounded(sym_expr, sig_figs=2):
    """
    Replace x0 -> u, simplify, and round numeric values to 2 significant figures.
    """
    x0, u = symbols('x0 u')
    sym_expr_sub_simplified = sym_expr.subs(x0, u).simplify()
    sym_expr_rounded = round_numbers(sym_expr_sub_simplified, sig_figs)

    print("Final symbolic expression for D(u):")
    print(sp.expand(sym_expr_rounded))
    return sym_expr_rounded




# ---------------------------------------------------------------------
# PySR-based SR (your original SR, now using new hist utilities)
# ---------------------------------------------------------------------

import time
import copy
import math
import numpy as np
import torch

from sympy import symbols, lambdify, Float
from sympy.core.basic import preorder_traversal


def _extract_float_constants(expr):
    """Return all numeric Float constants from a SymPy expression, in traversal order."""
    return [float(node) for node in preorder_traversal(expr) if isinstance(node, Float)]


def _replace_float_constants(expr, new_constants):
    """Replace Float constants in traversal order with new values."""
    old_constants = [node for node in preorder_traversal(expr) if isinstance(node, Float)]
    if len(old_constants) != len(new_constants):
        raise ValueError("Mismatch between number of old and new constants.")

    repl = {
        old: Float(new)
        for old, new in zip(old_constants, new_constants)
    }
    return expr.xreplace(repl)


def _rounding_step_from_variance(var):
    """
    Choose a rounding step one order of magnitude larger than the variance.
    Example:
        var = 0.001  -> step = 0.01
        var = 0.02   -> step = 0.1
        var = 1e-5   -> step = 1e-4
    """
    if var <= 0 or not np.isfinite(var):
        return None
    return 10 ** (math.floor(math.log10(var)) + 1)


def _round_constants_by_variance(expr, const_vars):
    """
    Round each constant using a step determined by its variance across seeds.
    """
    constants = _extract_float_constants(expr)
    if len(constants) != len(const_vars):
        raise ValueError("Number of constants and variances do not match.")

    rounded = []
    for c, v in zip(constants, const_vars):
        step = _rounding_step_from_variance(v)
        if step is None:
            rounded.append(c)
        else:
            rounded.append(round(c / step) * step)

    return _replace_float_constants(expr, rounded)


def SR(
    SRmodel,
    dataobj,
    orig_dic,
    num_u: int = 200,
    device: str = "cpu",
    label: str = "diff",          # "diff" or "grow"
    speciesLabel: str = "green",  # "green" or "red"
    sig_figs: int = 2,
    u_sf: int = 1,
    u_norm: float = 1.0,
    percentiles=(5, 95),
    seeds=(0, 1, 2),
):
    """
    Symbolic regression using PySRRegressor over multiple seeds.

    It:
      - fits one SR model per seed
      - compares the fitted constants across seeds
      - computes the variance of each constant
      - rounds constants in the final expression to one order of magnitude
        coarser than their variance

    Notes:
      - This assumes the discovered expressions across seeds have the same
        symbolic structure and the same number/order of Float constants.
      - If structures differ, the function falls back to the first seed's
        expression without variance-based constant rounding.
    """
    start_time = time.time()

    # ======================
    # SR u-range from histogram
    # ======================
    h = hist_properties(
        dataobj,
        speciesLabel=speciesLabel,
        num_bins=100,
        low=percentiles[0],
        high=percentiles[1],
    )
    low_u = h["low_count"]
    high_u = h["high_count"]

    # u grid
    u_vals_torch = torch.linspace(low_u, high_u, num_u).view(-1, 1).to(device)
    u_vals_np = u_vals_torch.detach().cpu().numpy()

    model_wrappers = list(orig_dic.values())
    num_funcs = len(orig_dic)

    # ======================
    # Compute ensemble NN predictions and histogram weights
    # ======================
    weights = np.zeros(num_u, dtype=float)
    f_vals_np = np.zeros_like(u_vals_np, dtype=float)

    for wrapper in model_wrappers:

        if label == "diff":
            func = wrapper.model.diffusion
            sf = wrapper.model.D_scale
        elif label == "grow":
            func = wrapper.model.growth
            sf = wrapper.model.G_scale
        else:
            raise ValueError(f"Unknown label '{label}'. Expected 'diff' or 'grow'.")

        func.to(device)

        with torch.no_grad():
            f_vals_np += func(u_vals_torch).detach().cpu().numpy() * sf

        u_train = np.asarray(wrapper.y_train, dtype=float).ravel()
        hist, bin_edges = np.histogram(u_train, bins=20, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        weights += np.interp(u_vals_np[:, 0], bin_centers, hist, left=0.0, right=0.0)

    # average across networks
    f_vals_np /= max(num_funcs, 1)
    weights /= max(num_funcs, 1)

    # scale input for SR
    u_vals_np_fit = u_vals_np * u_sf

    # ======================
    # Fit PySR model for each seed
    # ======================
    U = symbols("x0")
    per_seed = []

    for seed in seeds:
        model_i = copy.deepcopy(SRmodel)

        # set seed if available on the model
        if hasattr(model_i, "random_state"):
            model_i.random_state = seed
        if hasattr(model_i, "random_seed"):
            model_i.random_seed = seed

        model_i.fit(u_vals_np_fit, f_vals_np.ravel(), weights=weights)

        sym_expr = model_i.sympy()
        sym_expr_post = sym_expr.subs(U, U * u_norm)

        per_seed.append({
            "seed": seed,
            "model": model_i,
            "sym_expr": sym_expr,
            "sym_expr_post": sym_expr_post,
            "constants": _extract_float_constants(sym_expr_post),
        })

    # ======================
    # Compare constants across seeds
    # ======================
    reference_expr = per_seed[0]["sym_expr_post"]
    reference_constants = per_seed[0]["constants"]

    same_num_constants = all(
        len(run["constants"]) == len(reference_constants) for run in per_seed
    )

    structure_matches = all(
        str(run["sym_expr_post"].subs({c: 1 for c in preorder_traversal(run["sym_expr_post"]) if isinstance(c, Float)}))
        == str(reference_expr.subs({c: 1 for c in preorder_traversal(reference_expr) if isinstance(c, Float)}))
        for run in per_seed
    ) if same_num_constants else False

    if same_num_constants and structure_matches and len(reference_constants) > 0:
        const_matrix = np.array([run["constants"] for run in per_seed], dtype=float)
        const_vars = np.var(const_matrix, axis=0)

        # use mean constants across seeds, then round by variance
        mean_constants = np.mean(const_matrix, axis=0)
        mean_expr = _replace_float_constants(reference_expr, mean_constants)
        sym_expr_simplified = sym_conv(mean_expr)
        sym_expr_var_rounded = _round_constants_by_variance(mean_expr, const_vars)
        sym_expr_simplified_rounded = sym_conv(sym_expr_var_rounded)

    else:
        const_vars = None
        mean_expr = reference_expr
        sym_expr_simplified = sym_conv(reference_expr)
        sym_expr_simplified_rounded = sym_conv_rounded(reference_expr, sig_figs=sig_figs)

    print("Per-seed symbolic expressions:")
    for run in per_seed:
        print(f"Seed {run['seed']}: {run['sym_expr_post']}")

    print("\nFinal symbolic expression:")
    print(mean_expr)

    print("\nRounded using constant variances:")
    print(sym_expr_simplified_rounded)

    if const_vars is not None:
        print("\nConstant variances:")
        for i, v in enumerate(const_vars):
            step = _rounding_step_from_variance(v)
            print(f"  c{i}: var = {v:.6g}, rounding step = {step}")

    # lambda based on first fitted raw expression
    final_sym_expr = per_seed[0]["sym_expr"]
    f_lambda = lambdify(U, final_sym_expr, modules="numpy")

    runtime = int(time.time() - start_time)
    hours, remainder = divmod(runtime, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nFitting complete. Runtime = {hours:02d}:{minutes:02d}:{seconds:02d}")

    return {
        "u_vals": u_vals_torch * u_sf,
        "u_vals_np": u_vals_np_fit,
        "f_vals": f_vals_np,
        "weights": weights,
        "u_norm": u_norm,
        "runs": per_seed,
        "sym_expr": per_seed[0]["sym_expr"],
        "sym_expr_post": mean_expr,
        "sym_expr_simplified": sym_expr_simplified,
        "sym_expr_simplified_rounded": sym_expr_simplified_rounded,
        "constant_variances": const_vars,
        "f_lambda": f_lambda,
        "f_lambda_vals": f_lambda(u_vals_np_fit),
    }
# ---------------------------------------------------------------------
# gplearn-based SR (SR_gplearn) aligned with your utilities
# ---------------------------------------------------------------------

_EPS = 1e-10

def _safe_log(x):
    out = np.zeros_like(x, dtype=float)
    m = np.abs(x) > _EPS
    out[m] = np.log(np.abs(x[m]))
    return out


def _safe_sqrt(x):
    return np.sqrt(np.abs(x))


def _safe_exp(x):
    return np.exp(np.clip(x, -100.0, 100.0))


def _safe_pow(x, y):
    with np.errstate(all="ignore"):
        base = np.abs(x)
        res = np.where(base > _EPS, np.power(base, y), 0.0)
        res[~np.isfinite(res)] = 0.0
        return res


# gplearn ≥0.5: make_function is keyword-only – no positional args allowed
GP_PRIMITIVES = {
    "log":  make_function(function=_safe_log,  name="log",  arity=1),
    "sqrt": make_function(function=_safe_sqrt, name="sqrt", arity=1),
    "exp":  make_function(function=_safe_exp,  name="exp",  arity=1),
    "pow":  make_function(function=_safe_pow,  name="pow",  arity=2),
}


def _gp_to_sympy(tokens, var):
    """
    Convert gplearn prefix program to SymPy expression.
    """
    tokens = list(tokens)

    def parse(queue):
        tok = queue.pop(0)
        if isinstance(tok, _Function):
            args = [parse(queue) for _ in range(tok.arity)]
            mapper = {
                "add": lambda a, b: a + b,
                "sub": lambda a, b: a - b,
                "mul": lambda a, b: a * b,
                "div": lambda a, b: a / b,
                "sin": lambda a: sp.sin(a),
                "cos": lambda a: sp.cos(a),
                "exp": lambda a: sp.exp(a),
                "log": lambda a: sp.log(a),
                "sqrt": lambda a: sp.sqrt(a),
                "pow": lambda a, b: a ** b,
            }
            if tok.name not in mapper:
                raise ValueError("Unknown GP primitive: %s" % tok.name)
            return mapper[tok.name](*args)
        if tok == "X0":
            return var
        return sp.sympify(tok)

    return parse(tokens)


def _fit_symbolic_regressor(u, f_u, sample_weight=None, cfg=None):
    """
    Fit a gplearn SymbolicRegressor and return (model, sym_expr, f_lambda).
    """
    if cfg is None:
        cfg = dict(
            population_size=500,
            generations=40,
            tournament_size=20,
            stopping_criteria=1e-6,
            const_range=(-5.0, 5.0),
            parsimony_coefficient=1e-3,
            p_crossover=0.7,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.1,
            random_state=42,
        )

    primitive_set = [
        "add", "sub", "mul", "div", "sin", "cos"
    ] + list(GP_PRIMITIVES.values())

    model = SymbolicRegressor(
        function_set=primitive_set,
        max_samples=1.0,
        verbose=1,
        **cfg,
    )

    model.fit(u, f_u, sample_weight=sample_weight)

    x = symbols("x0")
    sym_expr = _gp_to_sympy(model._program.program, x)
    f_lamb = lambdify(x, sym_expr, modules="numpy")

    return model, sym_expr, f_lamb


def SR_gplearn(
    dataobj,
    orig_dic,
    func_dic,
    num_u: int = 200,
    device: str = "cpu",
    label: str = "diff",          # "diff" or "grow"
    speciesLabel: str = "green",  # pass through to hist_properties
    cfg: dict = None,
    sig_figs: int=2
):
    """
    gplearn-based symbolic regression, reworked to:

    - use new hist_properties(dataobj, speciesLabel=...)
    - optionally handle diff/grow scales via wrapper.model.D_scale / G_scale
    - keep the original return-dict keys you used.
    """
    t0 = time.perf_counter()

    # ---- determine u-range using new hist_properties ----
    h = hist_properties(dataobj, speciesLabel=speciesLabel,
                        num_bins=100, low=5, high=95)
    low_u, high_u = h["low_count"], h["high_count"]

    # grid in u
    u_vals = np.linspace(low_u, high_u, num_u).reshape(-1, 1)
    u_vals_torch = torch.linspace(low_u, high_u, num_u).view(-1, 1).to(device)

    funcs = list(func_dic.values())
    model_wrappers = list(orig_dic.values())

    f_vals = np.zeros_like(u_vals, dtype=float)
    weights = np.zeros(u_vals.shape[0], dtype=float)

    for func, wrapper in zip(funcs, model_wrappers):
        # scale factor depending on label
        if label == "diff":
            sf = getattr(wrapper.model, "D_scale", 1.0)
        elif label == "grow":
            sf = getattr(wrapper.model, "G_scale", 1.0)
        else:
            sf = 1.0

        # NN predictions
        func.to(device)
        with torch.no_grad():
            nn_vals = func(u_vals_torch).detach().cpu().numpy()
        f_vals += nn_vals * sf

        # histogram-based weights using your wrapper helper
        hpw = hist_properties_wrapper(wrapper, num_bins=20, low=5, high=95)
        hist_np = hpw["hist"].numpy()
        centers_np = hpw["bin_centers"].numpy()
        weights += np.interp(u_vals[:, 0], centers_np, hist_np,
                             left=0.0, right=0.0)

    # average over functions
    n = max(len(funcs), 1)
    f_vals /= n
    weights /= n

    # fit gplearn SR
    model, sym_expr, f_lambda = _fit_symbolic_regressor(
        u_vals, f_vals, sample_weight=weights, cfg=cfg
    )

    runtime = time.perf_counter() - t0
    m, s = divmod(int(runtime), 60)
    print("Fitting complete in %02d:%02d" % (m, s))

    sym_expr_simplified = sym_conv(sym_expr)
    sym_expr_simplified_rounded = sym_conv_rounded(sym_expr, sig_figs=sig_figs)

    return {
        "u_vals": u_vals,
        "u_vals_np": u_vals.copy(),
        "sym_expr": sym_expr,
        "sym_expr_simplified": sym_expr_simplified,
        "sym_expr_simplified_rounded": sym_expr_simplified_rounded,
        "f_vals": f_vals,
        "f_lambda": f_lambda,
        "f_lambda_vals": f_lambda(u_vals),
        "model": model,
        "weights": weights,
    }

def plot_eval_G_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1700,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None,
    f_lambdas=None,          # callable or list of callables for SR curves
    G_sym_simp_list=None,    # LaTeX strings for SR curves
    u_scale_SRs=None         # per-SR scaling for the u-axis in SR functions
):
    """
    Plot mean/min–max bands of G(u) per group (analogous to plot_eval_D_multi),
    plus a second figure with wrapper-averaged data histograms per group (as overlaid bars).

    Enhancements (analogous to plot_eval_D_multi):
    - x-domain uses the full density range for each group (unless x_lim is provided).
    - Allow multiple symbolic G(u) curves (in red) with different linestyles:
        * f_lambdas: callable or list of callables
        * G_sym_simp_list: LaTeX string or list of LaTeX strings for each SR curve
    - u_scale_SRs: list of scaling factors applied to u before calling each SR function
    """
    # Build target path (prefer structured inputs)
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # --- normalize symbolic inputs to lists ---
    if f_lambdas is None:
        f_list = []
    elif callable(f_lambdas):
        f_list = [f_lambdas]
    else:
        f_list = list(f_lambdas)

    if G_sym_simp_list is None:
        sym_texts = [None] * len(f_list)
    elif isinstance(G_sym_simp_list, (list, tuple)):
        sym_texts = list(G_sym_simp_list)
    else:
        # single string for possibly many f_lambdas (only first will get it)
        sym_texts = [G_sym_simp_list] + [None] * max(0, len(f_list) - 1)

    # Normalize u_scale_SRs to list
    if u_scale_SRs is None:
        u_scale_SRs = [1.0] * len(f_list)
    elif not isinstance(u_scale_SRs, (list, tuple)):
        u_scale_SRs = [float(u_scale_SRs)]
    else:
        u_scale_SRs = [float(v) for v in u_scale_SRs]
    if len(u_scale_SRs) < len(f_list):
        u_scale_SRs = list(u_scale_SRs) + [1.0] * (len(f_list) - len(u_scale_SRs))

    # linestyles for SR curves (all red, different styles)
    sr_linestyles = ['-', '--', '-.', ':', (0, (1, 1))]

    # Prepare labels/colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    # Linestyles for data ensembles
    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    # ---------- Figure 1: G(u) ensembles ----------
    fig, ax = plt.subplots(figsize=figsize)

    results = []         # per-group G(u) data
    u_sf_all = []        # per-group list of u_sf per wrapper
    u_sf_groups = []     # per-group mean u_sf
    hist_results = []    # for histogram figure
    sizes = []           # group sizes (for weights)
    group_low_high = []  # per-group (low_u_group, high_u_group)

    # NOTE: removed global 95th percentile restriction

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        G_ensemble = []
        u_sfs = []

        # histogram accumulation (per group)
        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        # per-group percentiles (dimensionless u)
        group_low_us = []
        group_high_us = []

        for i, wrapper in enumerate(wrappers):
            # --- per-wrapper model + grids (inside inner loop) ---
            sample_model = wrapper.model
            u_vals_np    = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            # per-wrapper u-scale by species
            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                grow_pred = sample_model.G_scale * sample_model.growth(u_vals_torch).flatten()

            # group reference grid for G(u)
            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                G_pred_np_sorted = grow_pred.detach().cpu().numpy()[sort_idx_ref]
                G_ensemble.append(G_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                G_sorted = grow_pred.detach().cpu().numpy()[sort_idx]
                G_on_ref = np.interp(u_ref_np, u_sorted, G_sorted)
                G_ensemble.append(G_on_ref[None, :])

            # --- histogram via hist_properties_wrapper (per wrapper) ---
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # MASS (sum of counts)
            mass = hist_counts

            # interpolate MASS to the group's reference centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            # percentile vlines: store dimensionless u, don't plot yet
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])

            group_low_us.append(low_u)
            group_high_us.append(high_u)

        if not G_ensemble:
            continue

        # store per-group scale info
        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))
        u_sf_groups.append(u_sf_group)

        # aggregate G(u)
        G_ensemble = np.concatenate(G_ensemble, axis=0)  # [runs, N_ref]
        G_mean = G_ensemble.mean(axis=0)
        G_min  = G_ensemble.min(axis=0)
        G_max  = G_ensemble.max(axis=0)

        # per-group percentiles (dimensionless u)
        if group_low_us and group_high_us:
            low_u_group  = float(np.mean(group_low_us))
            high_u_group = float(np.mean(group_high_us))
        else:
            low_u_group = high_u_group = None

        results.append((label, color, u_ref_np, G_mean, G_min, G_max))
        group_low_high.append((low_u_group, high_u_group))

        # aggregate histogram MASS over wrappers (mean mass at reference centers)
        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)   # [runs, num_bins]
            mass_mean_ref     = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    # normalize group weights (for histogram mixing)
    if len(sizes) > 0:
        sizes = np.array(sizes, dtype=float)
        sizes = sizes / np.sum(sizes)
    else:
        sizes = np.array([])

    # track max physical x for default x-limits
    x_max_dom = -np.inf

    # plot G(u) ensembles + symbolic G(u)
    for i, (res, (low_u_group, high_u_group)) in enumerate(zip(results, group_low_high)):
        label, color, u_ref_np, G_mean, G_min, G_max = res

        # consistent per-group physical scale
        u_sf_group = u_sf_groups[i]
        u_scale = float(u_sf_group)

        # --- CHANGED: no restriction to 95th percentile; use full u_ref_np ---
        u_ref_clip = u_ref_np
        G_mean_clip = G_mean
        G_min_clip  = G_min
        G_max_clip  = G_max

        # physical x-axis
        x_phys = u_ref_clip * K * u_scale
        if len(x_phys) > 0:
            x_max_dom = max(x_max_dom, float(x_phys[-1]))

        # ensemble G(u) band
        ax.plot(x_phys, G_mean_clip, lw=2, color=color, linestyle='-', label=label)
        if fill:
            ax.fill_between(x_phys, G_min_clip, G_max_clip, alpha=0.4, color=color)

        # --- 5% / 95% vertical lines (per group, same scale as shading) ---
        if (low_u_group is not None) and (high_u_group is not None):
            if i == 0:
                labels_v = ["5% percentile", "95% percentile"]
            else:
                labels_v = [None, None]

            ax.axvline(low_u_group  * K * u_scale, color=color, ls="-.", lw=1, alpha=0.7, label=labels_v[0])
            ax.axvline(high_u_group * K * u_scale, color=color, ls="--", lw=1, alpha=0.7, label=labels_v[1])

        # ---- symbolic G(u) overlays in red (multiple possible) ----
        if i < len(f_list):
            # representative index/label for SR (same pattern as D)
            if i == 0:
                rep = "(2,3)"
            elif i == 1:
                rep = "(2,5)"
            else:
                rep = "(3,1)"

            sym_text = sym_texts[i] if i < len(sym_texts) else None
            if sym_text is not None:
                sym_label = rf"$G_{{SR,{rep}}}(u) = {sym_text}$"
            else:
                sym_label = rf"$G_{{SR,{rep}}}(u)$"

            # apply SR-specific u scaling before feeding into SR function
            u_scale_SR = u_scale_SRs[i]
            G_sym = f_list[i](u_ref_clip * u_scale_SR)

            ax.plot(
                x_phys,
                G_sym,
                color="red",
                lw=1,
                linestyle=sr_linestyles[i % len(sr_linestyles)],
                label=sym_label,
            )

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Growth [days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    # default x-limits now based on full domain, unless user provided
    if x_lim:
        ax.set_xlim(x_lim)
    elif np.isfinite(x_max_dom):
        ax.set_xlim(left=None, right=x_max_dom)

    if y_lim:
        ax.set_ylim(y_lim)

    if legend_pos is not None:
        ax.legend(loc="lower right", bbox_to_anchor=legend_pos, ncols=legend_ncols, fontsize=legend_fontsize)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
        if save_dir2:
            save_figure(fig, f"present/{save_dir2}/{save_name}", overwrite=overwrite, dpi=100, mkdir_dir=True)
    plt.show()
    plt.close(fig)

    # ============================================================
    # FIGURE 2: HISTOGRAM + 5–95% LINES
    # ============================================================
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, ((label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group),
                (low_u_group, high_u_group)) in enumerate(zip(hist_results, group_low_high)):

            widths = np.diff(edges_ref)
            density = mass_mean_ref * (sizes[j] if len(sizes) > j else 1.0)

            edges_scaled  = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            ax_h.bar(
                edges_scaled[:-1], density,
                width=widths_scaled,
                align="edge",
                alpha=0.5, color=color, edgecolor="none",
                label=label
            )

            # percentile interval for histogram
            if low_u_group is not None:
                ax_h.axvline(low_u_group  * K * u_sf_group,
                             color=color, ls="-.", lw=1, alpha=0.7, label="5% percentile")
                ax_h.axvline(high_u_group * K * u_sf_group,
                             color=color, ls="--", lw=1, alpha=0.7, label="95% percentile")

        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]")
            ax_h.set_ylabel("Frequency")

        if legend_pos:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            ax_h.legend(by_lab.values(), by_lab.keys(),
                        loc="best",
                        ncols=legend_ncols, fontsize=legend_fontsize)

        # optional x-lim if you want to mirror the main plot:
        # if x_lim:
        #     ax_h.set_xlim(x_lim)
        # elif np.isfinite(x_max_dom):
        #     ax_h.set_xlim(right=x_max_dom)

        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}-hist{ext or '.png'}"
            save_figure(fig_h, target_hist, overwrite=overwrite)

        plt.show()
        plt.close(fig_h)


def plot_eval_D_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None,
    f_lambdas=None,          # callable or list of callables for SR curves
    D_sym_simp_list=None,    # LaTeX strings for SR curves
    u_scale_SRs=None         # per-SR scaling for the u-axis in SR functions
):
    """
    Plot mean/min–max bands of D(u) per group (Figure 1),
    plus a second figure with wrapper-averaged data histograms per group (as overlaid bars).

    Enhancements:
    - x-domain uses the full density range for each group (unless x_lim is provided).
    - Allow multiple symbolic D(u) curves (in red) with different linestyles:
        * f_lambdas: callable or list of callables
        * D_sym_simp_list: LaTeX string or list of LaTeX strings for each SR curve
    - u_scale_SRs: list of scaling factors applied to u before calling each SR function
    """
    # Build target path (prefer structured inputs)
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # --- normalize symbolic inputs to lists ---
    if f_lambdas is None:
        f_list = []
    elif callable(f_lambdas):
        f_list = [f_lambdas]
    else:
        f_list = list(f_lambdas)

    if D_sym_simp_list is None:
        sym_texts = [None] * len(f_list)
    elif isinstance(D_sym_simp_list, (list, tuple)):
        sym_texts = list(D_sym_simp_list)
    else:
        # single string for possibly many f_lambdas (only first will get it)
        sym_texts = [D_sym_simp_list] + [None] * max(0, len(f_list) - 1)

    # Normalize u_scale_SRs to list
    if u_scale_SRs is None:
        u_scale_SRs = [1.0] * len(f_list)
    elif not isinstance(u_scale_SRs, (list, tuple)):
        u_scale_SRs = [float(u_scale_SRs)]
    else:
        u_scale_SRs = [float(v) for v in u_scale_SRs]
    if len(u_scale_SRs) < len(f_list):
        u_scale_SRs = list(u_scale_SRs) + [1.0] * (len(f_list) - len(u_scale_SRs))

    # linestyles for SR curves (all red, different styles)
    sr_linestyles = ['-', '--', '-.', ':', (0, (1, 1))]

    # Prepare labels/colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    # Linestyles for data ensembles
    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    # ---------- Figure 1: D(u) ensembles ----------
    fig, ax = plt.subplots(figsize=figsize)

    results = []         # per-group D(u) data
    u_sf_all = []        # per-group list of u_sf per wrapper
    u_sf_groups = []     # per-group mean u_sf
    hist_results = []    # for histogram figure
    sizes = []           # group sizes (for weights)
    group_low_high = []  # per-group (low_u_group, high_u_group)

    # NOTE: removed global 95th percentile restriction

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        D_ensemble = []
        u_sfs = []

        # histogram accumulation (per group)
        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        # per-group percentiles (dimensionless u)
        group_low_us = []
        group_high_us = []

        for i, wrapper in enumerate(wrappers):
            # --- per-wrapper model + grids (inside inner loop) ---
            sample_model = wrapper.model
            u_vals_np    = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                diff_pred = sample_model.D_scale * sample_model.diffusion(u_vals_torch).flatten()

            # group reference grid for D(u)
            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                D_pred_np_sorted = diff_pred.detach().cpu().numpy()[sort_idx_ref]
                D_ensemble.append(D_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                D_sorted = diff_pred.detach().cpu().numpy()[sort_idx]
                D_on_ref = np.interp(u_ref_np, u_sorted, D_sorted)
                D_ensemble.append(D_on_ref[None, :])

            # --- histogram via hist_properties_wrapper (per wrapper) ---
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # MASS (sum of counts)
            mass = hist_counts

            # interpolate MASS to the group's reference centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            # percentile vlines: store dimensionless u, don't plot yet
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])

            group_low_us.append(low_u)
            group_high_us.append(high_u)

        if not D_ensemble:
            continue

        # store per-group scale info
        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))
        u_sf_groups.append(u_sf_group)

        # aggregate D(u)
        D_ensemble = np.concatenate(D_ensemble, axis=0)  # [runs, N_ref]
        D_mean = D_ensemble.mean(axis=0)
        D_min  = D_ensemble.min(axis=0)
        D_max  = D_ensemble.max(axis=0)

        # per-group percentiles (dimensionless u)
        if group_low_us and group_high_us:
            low_u_group  = float(np.mean(group_low_us))
            high_u_group = float(np.mean(group_high_us))
        else:
            low_u_group = high_u_group = None

        results.append((label, color, u_ref_np, D_mean, D_min, D_max))
        group_low_high.append((low_u_group, high_u_group))

        # aggregate histogram MASS over wrappers (mean mass at reference centers)
        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)   # [runs, num_bins]
            mass_mean_ref     = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    # normalize group weights (for histogram mixing)
    if len(sizes) > 0:
        sizes = np.array(sizes, dtype=float)
        sizes = sizes / np.sum(sizes)
    else:
        sizes = np.array([])

    # track max physical x for default x-limits
    x_max_dom = -np.inf

    # plot D(u) ensembles + symbolic D(u)
    for i, (res, (low_u_group, high_u_group)) in enumerate(zip(results, group_low_high)):
        label, color, u_ref_np, D_mean, D_min, D_max = res

        # consistent per-group physical scale
        u_sf_group = u_sf_groups[i]
        u_scale = float(u_sf_group)

        # --- CHANGED: no restriction to 95th percentile; use full u_ref_np ---
        u_ref_clip = u_ref_np
        D_mean_clip = D_mean
        D_min_clip  = D_min
        D_max_clip  = D_max

        # physical x-axis
        x_phys = u_ref_clip * K * u_scale
        if len(x_phys) > 0:
            x_max_dom = max(x_max_dom, float(x_phys[-1]))

        # ensemble D(u) band
        ax.plot(x_phys, D_mean_clip, lw=2, color=color, linestyle='-', label=label)
        if fill:
            ax.fill_between(x_phys, D_min_clip, D_max_clip, alpha=0.4, color=color)

        # --- 5% / 95% vertical lines (per group, same scale as shading) ---
        if (low_u_group is not None) and (high_u_group is not None):
            if i == 0:
                labels_v = ["5% percentile", "95% percentile"]
            else:
                labels_v = [None, None]

            ax.axvline(low_u_group  * K * u_scale, color=color, ls="-.", lw=1, alpha=0.7, label=labels_v[0])
            ax.axvline(high_u_group * K * u_scale, color=color, ls="--", lw=1, alpha=0.7, label=labels_v[1])

        # ---- symbolic D(u) overlays in red (multiple possible) ----
        if i < len(f_list):
            # representative index/label for SR
            if i == 0:
                rep = "(2,3)"
            elif i == 1:
                rep = "(2,5)"
            else:
                rep = "(3,1)"

            sym_text = sym_texts[i] if i < len(sym_texts) else None
            if sym_text is not None:
                sym_label = rf"$D_{{SR,{rep}}}(u) = {sym_text}$"
            else:
                sym_label = rf"$D_{{SR,{rep}}}(u)$"

            # apply SR-specific u scaling before feeding into SR function
            u_scale_SR = u_scale_SRs[i]
            D_sym = f_list[i](u_ref_clip * u_scale_SR)

            ax.plot(
                x_phys,
                D_sym,
                color="red",
                lw=1,
                linestyle=sr_linestyles[i % len(sr_linestyles)],
                label=sym_label,
            )

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Diffusion [mm$^2$ days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    # default x-limits based on full domain, unless user provided
    if x_lim:
        ax.set_xlim(x_lim)
    elif np.isfinite(x_max_dom):
        ax.set_xlim(left=None, right=x_max_dom)

    if y_lim:
        ax.set_ylim(y_lim)

    if legend_pos is not None:
        ax.legend(loc="lower right", bbox_to_anchor=legend_pos, ncols=legend_ncols, fontsize=legend_fontsize)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
        if save_dir2:
            save_figure(fig, f"present/{save_dir2}/{save_name}", overwrite=overwrite, dpi=100, mkdir_dir=True)
    plt.show()
    plt.close(fig)

    # ============================================================
    # FIGURE 2: HISTOGRAM + 5–95% LINES
    # ============================================================
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, ((label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group),
                (low_u_group, high_u_group)) in enumerate(zip(hist_results, group_low_high)):

            widths = np.diff(edges_ref)
            density = mass_mean_ref * (sizes[j] if len(sizes)>j else 1.0)

            edges_scaled  = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            ax_h.bar(
                edges_scaled[:-1], density,
                width=widths_scaled,
                align="edge",
                alpha=0.5, color=color, edgecolor="none",
                label=label
            )

            # percentile interval for histogram
            if low_u_group is not None:
                ax_h.axvline(low_u_group  * K * u_sf_group,
                             color=color, ls="-.", lw=1, alpha=0.7, label="5% percentile")
                ax_h.axvline(high_u_group * K * u_sf_group,
                             color=color, ls="--", lw=1, alpha=0.7, label="95% percentile")

        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]")
            ax_h.set_ylabel("Frequency")

        if legend_pos:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            ax_h.legend(by_lab.values(), by_lab.keys(),
                        loc="best",
                        ncols=legend_ncols, fontsize=legend_fontsize)


        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}-hist{ext or '.png'}"
            save_figure(fig_h, target_hist, overwrite=overwrite)

        plt.show()
        plt.close(fig_h)

def plot_eval_G_multi_std(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1700,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None,
    f_lambdas=None,          # callable or list of callables for SR curves
    G_sym_simp_list=None,    # LaTeX strings for SR curves
    u_scale_SRs=None,        # per-SR scaling for the u-axis in SR functions
    range5_95=True,          # NEW: clip evaluation/plotting to [low_u, high_u]
):
    """
    Same as plot_eval_G_multi, but the shaded band is mean ± std
    instead of min–max, and the output filename has '_std' appended.

    UPDATE:
      - When range5_95=True, the growth (and SR curves) are ONLY evaluated/plotted
        on the [low_u_group, high_u_group] interval (per group), so you don't need
        to enforce xlim post hoc.
      - Histogram is also clipped to the same interval when range5_95=True.
    """
    # Build target path (prefer structured inputs)
    target_base = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    if target_base:
        import os
        base, ext = os.path.splitext(target_base)
        target = f"{base}_std{ext or '.png'}"
    else:
        target = None

    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # --- normalize symbolic inputs to lists ---
    if f_lambdas is None:
        f_list = []
    elif callable(f_lambdas):
        f_list = [f_lambdas]
    else:
        f_list = list(f_lambdas)

    if G_sym_simp_list is None:
        sym_texts = [None] * len(f_list)
    elif isinstance(G_sym_simp_list, (list, tuple)):
        sym_texts = list(G_sym_simp_list)
    else:
        sym_texts = [G_sym_simp_list] + [None] * max(0, len(f_list) - 1)

    # Normalize u_scale_SRs to list
    if u_scale_SRs is None:
        u_scale_SRs = [1.0] * len(f_list)
    elif not isinstance(u_scale_SRs, (list, tuple)):
        u_scale_SRs = [float(u_scale_SRs)]
    else:
        u_scale_SRs = [float(v) for v in u_scale_SRs]
    if len(u_scale_SRs) < len(f_list):
        u_scale_SRs = list(u_scale_SRs) + [1.0] * (len(f_list) - len(u_scale_SRs))

    sr_linestyles = ['-', '--', '-.', ':', (0, (1, 1))]

    # Prepare labels/colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    # Linestyles for data ensembles
    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    # ---------- Figure 1: G(u) ensembles ----------
    fig, ax = plt.subplots(figsize=figsize)

    results = []
    u_sf_all = []
    u_sf_groups = []
    hist_results = []
    sizes = []
    group_low_high = []

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        G_ensemble = []
        u_sfs = []

        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        group_low_us = []
        group_high_us = []

        for i, wrapper in enumerate(wrappers):
            sample_model = wrapper.model
            u_vals_np = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            # per-wrapper u-scale by species
            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                grow_pred = sample_model.G_scale * sample_model.growth(u_vals_torch).flatten()

            # group reference grid for G(u)
            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                G_pred_np_sorted = grow_pred.detach().cpu().numpy()[sort_idx_ref]
                G_ensemble.append(G_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                G_sorted = grow_pred.detach().cpu().numpy()[sort_idx]
                G_on_ref = np.interp(u_ref_np, u_sorted, G_sorted)
                G_ensemble.append(G_on_ref[None, :])

            # --- histogram via hist_properties_wrapper (per wrapper) ---
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref = np.asarray(h_props["bin_edges"], dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            mass = hist_counts

            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            low_u = float(h_props["low_count"])
            high_u = float(h_props["high_count"])
            group_low_us.append(low_u)
            group_high_us.append(high_u)

        if not G_ensemble:
            continue

        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))
        u_sf_groups.append(u_sf_group)

        G_ensemble = np.concatenate(G_ensemble, axis=0)
        G_mean = G_ensemble.mean(axis=0)
        G_std = G_ensemble.std(axis=0)

        if group_low_us and group_high_us:
            low_u_group = float(np.mean(group_low_us))
            high_u_group = float(np.mean(group_high_us))
        else:
            low_u_group = high_u_group = None

        results.append((label, color, u_ref_np, G_mean, G_std))
        group_low_high.append((low_u_group, high_u_group))

        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)
            mass_mean_ref = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    if len(sizes) > 0:
        sizes = np.array(sizes, dtype=float)
        sizes = sizes / np.sum(sizes)
    else:
        sizes = np.array([])

    x_max_dom = -np.inf

    # plot G(u) ensembles + symbolic G(u)
    for i, (res, (low_u_group, high_u_group)) in enumerate(zip(results, group_low_high)):
        label, color, u_ref_np, G_mean, G_std = res

        u_sf_group = u_sf_groups[i]
        u_scale = float(u_sf_group)

        # ============================================================
        # CLIP DOMAIN TO [low_u_group, high_u_group] IF range5_95=True
        # ============================================================
        if range5_95 and (low_u_group is not None) and (high_u_group is not None):
            lo = min(low_u_group, high_u_group)
            hi = max(low_u_group, high_u_group)
            mask = (u_ref_np >= lo) & (u_ref_np <= hi)
        else:
            mask = slice(None)

        u_ref_clip = u_ref_np[mask]
        G_mean_clip = G_mean[mask]
        G_std_clip = G_std[mask]

        x_phys = u_ref_clip * K * u_scale
        if len(x_phys) > 0:
            x_max_dom = max(x_max_dom, float(x_phys[-1]))

        ax.plot(x_phys, G_mean_clip, lw=2, color=color, linestyle='-', label=label)
        if fill and len(x_phys) > 0:
            ax.fill_between(
                x_phys,
                G_mean_clip - G_std_clip,
                G_mean_clip + G_std_clip,
                alpha=0.4,
                color=color,
            )

        # Only draw percentile lines when NOT clipping (optional behavior)
        if (low_u_group is not None) and (high_u_group is not None) and (not range5_95):
            if i == 0:
                labels_v = ["5% percentile", "95% percentile"]
            else:
                labels_v = [None, None]
            ax.axvline(low_u_group * K * u_scale, color=color, ls="-.", lw=1, alpha=0.7, label=labels_v[0])
            ax.axvline(high_u_group * K * u_scale, color=color, ls="--", lw=1, alpha=0.7, label=labels_v[1])

        # ---- symbolic G(u) overlays in red (evaluate ONLY on clipped u grid) ----
        if i < len(f_list) and len(u_ref_clip) > 0:
            if i == 0:
                rep = 1#"(2,3)"
            elif i == 1:
                rep = 2#"(2,5)"
            else:
                rep = 3#"(3,1)"

            sym_text = sym_texts[i] if i < len(sym_texts) else None
            if sym_text is not None:
                if len(labels)==1:
                    sym_label = rf"$G_{{SR}}(u) = {sym_text}$"
                else:
                    sym_label = rf"$G_{{SR,{rep}}}(u) = {sym_text}$"
            else:
                sym_label = rf"$G_{{SR,{rep}}}(u)$"


            u_scale_SR = u_scale_SRs[i]
            G_sym = f_list[i](u_ref_clip * u_scale_SR)

            ax.plot(
                x_phys,
                G_sym,
                color="red",
                lw=1,
                linestyle=sr_linestyles[i % len(sr_linestyles)],
                label=sym_label,
            )

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Growth [days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    # If clipping, autoscale will naturally limit to clipped domain.
    # Keep manual override if you want:
    if range5_95:
        if x_lim is not None:
            ax.set_xlim(x_lim)
    else:
        if x_lim:
            ax.set_xlim(x_lim)
        elif np.isfinite(x_max_dom):
            ax.set_xlim(left=None, right=x_max_dom)

    if y_lim:
        ax.set_ylim(y_lim)

    if legend_pos is not None:
        ax.legend(loc="lower right", bbox_to_anchor=legend_pos, ncols=legend_ncols, fontsize=legend_fontsize)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
        if save_dir2 and save_name is not None:
            base_sn, ext_sn = os.path.splitext(save_name)
            save_name_std = f"{base_sn}_std{ext_sn or '.png'}"
            save_figure(fig, f"present/{save_dir2}/{save_name_std}", overwrite=overwrite, dpi=100, mkdir_dir=True)
    ax.grid(False)
    plt.show()
    plt.close(fig)

    # ============================================================
    # FIGURE 2: HISTOGRAM + (optional) 5–95% CLIPPING
    # ============================================================
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, ((label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group),
                (low_u_group, high_u_group)) in enumerate(zip(hist_results, group_low_high)):

            # Optional clipping of histogram to [low_u_group, high_u_group]
            if range5_95 and (low_u_group is not None) and (high_u_group is not None):
                lo = min(low_u_group, high_u_group)
                hi = max(low_u_group, high_u_group)

                m = (centers_ref >= lo) & (centers_ref <= hi)
                idx = np.where(m)[0]
                if len(idx) == 0:
                    continue

                centers_ref = centers_ref[m]
                mass_mean_ref = mass_mean_ref[m]

                e0, e1 = idx[0], idx[-1] + 1
                edges_ref = edges_ref[e0:e1 + 1]

            density = mass_mean_ref * (sizes[j] if len(sizes) > j else 1.0)

            edges_scaled = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            ax_h.bar(
                edges_scaled[:-1], density,
                width=widths_scaled,
                align="edge",
                alpha=0.5, color=color, edgecolor="none",
                label=label
            )


        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]")
            ax_h.set_ylabel("Frequency")

        if legend_pos:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            ax_h.legend(by_lab.values(), by_lab.keys(),
                        loc="best",
                        ncols=legend_ncols, fontsize=legend_fontsize)

        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}_hist{ext or '.png'}"
            target_hist = target_hist.replace("_hist", "_std-hist")
            save_figure(fig_h, target_hist, overwrite=overwrite)

        ax_h.grid(False)
        plt.show()
        plt.close(fig_h)


def plot_eval_D_multi_std(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None,
    f_lambdas=None,          # callable or list of callables for SR curves
    D_sym_simp_list=None,    # LaTeX strings for SR curves
    u_scale_SRs=None,        # per-SR scaling for the u-axis in SR functions
    range5_95=True,
):
    """
    Same as plot_eval_D_multi, but the shaded band is mean ± std
    instead of min–max, and the output filename has '_std' appended.

    UPDATE:
      - When range5_95=True, the diffusion (and SR curves) are ONLY evaluated/plotted
        on the [low_u_group, high_u_group] interval (per group), so you don't need
        to enforce xlim/ylim post hoc.
      - (Optional) Histogram is also clipped to the same interval when range5_95=True.
    """
    # Build target path (prefer structured inputs)
    target_base = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    if target_base:
        import os
        base, ext = os.path.splitext(target_base)
        target = f"{base}_std{ext or '.png'}"
    else:
        target = None

    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # --- normalize symbolic inputs to lists ---
    if f_lambdas is None:
        f_list = []
    elif callable(f_lambdas):
        f_list = [f_lambdas]
    else:
        f_list = list(f_lambdas)

    if D_sym_simp_list is None:
        sym_texts = [None] * len(f_list)
    elif isinstance(D_sym_simp_list, (list, tuple)):
        sym_texts = list(D_sym_simp_list)
    else:
        sym_texts = [D_sym_simp_list] + [None] * max(0, len(f_list) - 1)

    # Normalize u_scale_SRs to list
    if u_scale_SRs is None:
        u_scale_SRs = [1.0] * len(f_list)
    elif not isinstance(u_scale_SRs, (list, tuple)):
        u_scale_SRs = [float(u_scale_SRs)]
    else:
        u_scale_SRs = [float(v) for v in u_scale_SRs]
    if len(u_scale_SRs) < len(f_list):
        u_scale_SRs = list(u_scale_SRs) + [1.0] * (len(f_list) - len(u_scale_SRs))

    sr_linestyles = ['-', '--', '-.', ':', (0, (1, 1))]

    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    fig, ax = plt.subplots(figsize=figsize)

    results = []
    u_sf_all = []
    u_sf_groups = []
    hist_results = []
    sizes = []
    group_low_high = []

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        D_ensemble = []
        u_sfs = []

        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        group_low_us = []
        group_high_us = []

        for i, wrapper in enumerate(wrappers):
            sample_model = wrapper.model
            u_vals_np = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                diff_pred = sample_model.D_scale * sample_model.diffusion(u_vals_torch).flatten()

            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                D_pred_np_sorted = diff_pred.detach().cpu().numpy()[sort_idx_ref]
                D_ensemble.append(D_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                D_sorted = diff_pred.detach().cpu().numpy()[sort_idx]
                D_on_ref = np.interp(u_ref_np, u_sorted, D_sorted)
                D_ensemble.append(D_on_ref[None, :])

            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref = np.asarray(h_props["bin_edges"], dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            mass = hist_counts

            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            low_u = float(h_props["low_count"])
            high_u = float(h_props["high_count"])
            group_low_us.append(low_u)
            group_high_us.append(high_u)

        if not D_ensemble:
            continue

        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))
        u_sf_groups.append(u_sf_group)

        D_ensemble = np.concatenate(D_ensemble, axis=0)
        D_mean = D_ensemble.mean(axis=0)
        D_std = D_ensemble.std(axis=0)   # <-- std

        if group_low_us and group_high_us:
            low_u_group = float(np.mean(group_low_us))
            high_u_group = float(np.mean(group_high_us))
        else:
            low_u_group = high_u_group = None

        results.append((label, color, u_ref_np, D_mean, D_std))
        group_low_high.append((low_u_group, high_u_group))

        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)
            mass_mean_ref = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    if len(sizes) > 0:
        sizes = np.array(sizes, dtype=float)
        sizes = sizes / np.sum(sizes)
    else:
        sizes = np.array([])

    x_max_dom = -np.inf

    for i, (res, (low_u_group, high_u_group)) in enumerate(zip(results, group_low_high)):
        label, color, u_ref_np, D_mean, D_std = res

        u_sf_group = u_sf_groups[i]
        u_scale = float(u_sf_group)

        # ============================================================
        # CLIP DOMAIN TO [low_u_group, high_u_group] IF range5_95=True
        # ============================================================
        if range5_95 and (low_u_group is not None) and (high_u_group is not None):
            lo = min(low_u_group, high_u_group)
            hi = max(low_u_group, high_u_group)
            mask = (u_ref_np >= lo) & (u_ref_np <= hi)
        else:
            mask = slice(None)

        u_ref_clip = u_ref_np[mask]
        D_mean_clip = D_mean[mask]
        D_std_clip = D_std[mask]

        x_phys = u_ref_clip * K * u_scale
        if len(x_phys) > 0:
            x_max_dom = max(x_max_dom, float(x_phys[-1]))

        ax.plot(x_phys, D_mean_clip, lw=2, color=color, linestyle='-', label=label)
        if fill and len(x_phys) > 0:
            ax.fill_between(
                x_phys,
                D_mean_clip - D_std_clip,
                D_mean_clip + D_std_clip,
                alpha=0.4,
                color=color,
            )

        # Optional: only draw percentile lines when requested
        if (low_u_group is not None) and (high_u_group is not None) and (not range5_95):
            if i == 0:
                labels_v = ["5% percentile", "95% percentile"]
            else:
                labels_v = [None, None]
            ax.axvline(low_u_group * K * u_scale, color=color, ls="-.", lw=1, alpha=0.7, label=labels_v[0])
            ax.axvline(high_u_group * K * u_scale, color=color, ls="--", lw=1, alpha=0.7, label=labels_v[1])

        # SR curves: evaluate ONLY on the clipped u-grid
        if i < len(f_list) and len(u_ref_clip) > 0:
            if i == 0:
                rep = 1#"(2,3)"
            elif i == 1:
                rep = 2#"(2,5)"
            else:
                rep = 3#"(3,1)"

            sym_text = sym_texts[i] if i < len(sym_texts) else None
            if sym_text is not None:

                if len(labels)==1:
                    sym_label = rf"$D_{{SR}}(u) = {sym_text}$"
                else:
                    sym_label = rf"$D_{{SR,{rep}}}(u) = {sym_text}$"
            else:
                sym_label = rf"$D_{{SR,{rep}}}(u)$"

            u_scale_SR = u_scale_SRs[i]
            D_sym = f_list[i](u_ref_clip * u_scale_SR)

            ax.plot(
                x_phys,
                D_sym,
                color="red",
                lw=1,
                linestyle=sr_linestyles[i % len(sr_linestyles)],
                label=sym_label,
            )

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Diffusion [mm$^2$ days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    # If you still want to override limits explicitly, keep these:
    if not range5_95:
        if x_lim:
            ax.set_xlim(x_lim)
        elif np.isfinite(x_max_dom):
            ax.set_xlim(left=None, right=x_max_dom)
    else:
        # No need to set xlim; domain is clipped pre-plot
        if x_lim is not None:
            ax.set_xlim(x_lim)

    if y_lim:
        ax.set_ylim(y_lim)

    if legend_pos is not None:
        ax.legend(loc="lower right", bbox_to_anchor=legend_pos, ncols=legend_ncols, fontsize=legend_fontsize)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
        if save_dir2 and save_name is not None:
            base_sn, ext_sn = os.path.splitext(save_name)
            save_name_std = f"{base_sn}_std{ext_sn or '.png'}"
            save_figure(fig, f"present/{save_dir2}/{save_name_std}", overwrite=overwrite, dpi=100, mkdir_dir=True)
    ax.grid(False)
    plt.show()
    plt.close(fig)

    # ============================================================
    # FIGURE 2: HISTOGRAM (+ optional clipping to 5–95%)
    # ============================================================
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, ((label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group),
                (low_u_group, high_u_group)) in enumerate(zip(hist_results, group_low_high)):

            # Optional clipping of histogram to [low_u_group, high_u_group]
            if range5_95 and (low_u_group is not None) and (high_u_group is not None):
                lo = min(low_u_group, high_u_group)
                hi = max(low_u_group, high_u_group)

                m = (centers_ref >= lo) & (centers_ref <= hi)
                idx = np.where(m)[0]

                if len(idx) > 0:
                    # clip bin-wise arrays
                    centers_ref = centers_ref[m]
                    mass_mean_ref = mass_mean_ref[m]

                    # clip edges to contiguous span covering selected bins
                    e0, e1 = idx[0], idx[-1] + 1
                    edges_ref = edges_ref[e0:e1 + 1]
                else:
                    # nothing to draw for this group
                    continue

            widths = np.diff(edges_ref)
            density = mass_mean_ref * (sizes[j] if len(sizes) > j else 1.0)

            edges_scaled = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            ax_h.bar(
                edges_scaled[:-1], density,
                width=widths_scaled,
                align="edge",
                alpha=0.5, color=color, edgecolor="none",
                label=label
            )

            # Keep percentile lines on histogram (useful even when clipped)
            # if (low_u_group is not None) and (high_u_group is not None):
            #     ax_h.axvline(low_u_group * K * u_sf_group,
            #                  color=color, ls="-.", lw=1, alpha=0.7, label="5% percentile")
            #     ax_h.axvline(high_u_group * K * u_sf_group,
            #                  color=color, ls="--", lw=1, alpha=0.7, label="95% percentile")

        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]")
            ax_h.set_ylabel("Frequency")

        if legend_pos:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            ax_h.legend(by_lab.values(), by_lab.keys(),
                        loc="best",
                        ncols=legend_ncols, fontsize=legend_fontsize)

        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}_hist{ext or '.png'}"
            target_hist = target_hist.replace("_hist", "_std-hist")
            save_figure(fig_h, target_hist, overwrite=overwrite)

        ax_h.grid(False)
        plt.show()
        plt.close(fig_h)


def plot_eval_hist_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    num_bins=50,
    K=1,
    figsize=(7, 5),
    axis_labels=True,
    legend_pos="best",
    legend_ncols=1,
    legend_fontsize=10,
    base_dir=".",
    save_name="hist_combo.png",
):
    """
    Minimal version of plot_eval_D_multi that ONLY plots the
    wrapper-averaged histograms per group, using the same
    color scheme and scaling logic.
    """

    import numpy as np
    import matplotlib.pyplot as plt

    outer_keys = list(modelWrapper_dics_nested.keys())

    # labels + colors
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    hist_results = []    # (label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group)
    group_low_high = []  # per-group (low_u_group, high_u_group)
    sizes = []           # for weighting across groups

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_sfs = []
        mass_on_ref_list = []
        bin_centers_ref = None
        bin_edges_ref = None
        group_low_us = []
        group_high_us = []

        for i, wrapper in enumerate(wrappers):
            sample_model = wrapper.model

            # same scaling logic as in the original function
            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            # wrapper-specific histogram
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)

            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts   = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # use counts as "mass"
            mass = hist_counts

            # interpolate to group reference centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            # store per-wrapper low/high (dimensionless u) for percentile lines
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])
            group_low_us.append(low_u)
            group_high_us.append(high_u)

        if not mass_on_ref_list:
            continue

        # per-group scaling and mean histogram
        u_sf_group = float(np.mean(u_sfs))
        mass_on_ref_stack = np.vstack(mass_on_ref_list)  # [runs, num_bins]
        mass_mean_ref     = mass_on_ref_stack.mean(axis=0)

        # per-group percentiles (dimensionless u)
        if group_low_us and group_high_us:
            low_u_group  = float(np.mean(group_low_us))
            high_u_group = float(np.mean(group_high_us))
        else:
            low_u_group = high_u_group = None

        hist_results.append(
            (label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group)
        )
        group_low_high.append((low_u_group, high_u_group))

        # group size for weighting (same as original)
        size = wrapper.y_train.size
        sizes.append(size)

    # normalize weights across groups
    if sizes:
        sizes = np.array(sizes, dtype=float)
        sizes = sizes / np.sum(sizes)
    else:
        sizes = np.array([])

    # ============ PLOTTING ============
    fig, ax = plt.subplots(figsize=figsize)

    for j, ((label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group),
            (low_u_group, high_u_group)) in enumerate(zip(hist_results, group_low_high)):

        widths = np.diff(edges_ref)
        density = mass_mean_ref * (sizes[j] if len(sizes) > j else 1.0)

        # scale x-axis as in original: u * K * u_sf_group
        edges_scaled  = edges_ref * K * u_sf_group
        widths_scaled = np.diff(edges_scaled)

        ax.bar(
            edges_scaled[:-1],
            density,
            width=widths_scaled,
            align="edge",
            alpha=0.5,
            color=color,
            edgecolor="none",
            label=label,
        )

        # 5% / 95% vertical lines per group
        if low_u_group is not None:
            ax.axvline(
                low_u_group * K * u_sf_group,
                color='k',
                ls="-.",
                lw=1,
                alpha=0.7,
                label="5% percentile" if j == 0 else None,
            )
            ax.axvline(
                high_u_group * K * u_sf_group,
                color='k',
                ls="--",
                lw=1,
                alpha=0.7,
                label="95% percentile" if j == 0 else None,
            )

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]")
        ax.set_ylabel("Frequency")

    if legend_pos:
        handles, lbls = ax.get_legend_handles_labels()
        # deduplicate legend labels
        by_lab = dict(zip(lbls, handles))
        ax.legend(
            by_lab.values(),
            by_lab.keys(),
            loc=legend_pos,
            ncols=legend_ncols,
            fontsize=legend_fontsize,
        )
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, save_name), dpi=100, bbox_inches='tight', facecolor='None')
    plt.show()
    plt.close(fig)




import copy
import time
import numpy as np
import torch

from sympy import symbols, Float, preorder_traversal, lambdify

# Assumes these already exist in your codebase:
# - hist_properties
# - _extract_float_constants
# - _replace_float_constants
# - _round_constants_by_variance
# - _rounding_step_from_variance
# - sym_conv
# - sym_conv_rounded
class SymbolicRegressionRunner:
    """
    Run symbolic regression across multiple seeds and store all information used.

    Scaling behavior
    ----------------
    density_scaling : {"dimensionless", "dimensionfull"} or numeric
        Controls the input-density scaling convention used internally.
        - "dimensionless" -> scale factor = 1.0
        - "dimensionfull" -> scale factor = 1e6 * dataobj.u_green_max
        - numeric         -> use that numeric value directly

    y_scaling : {"dimensionless", "max_abs", "mean_abs", "std", "rms"} or numeric
        Controls the target/output scaling used internally before SR fitting.
        The fit is performed on:
            y_fit = y_raw / y_sf

        Options:
        - "dimensionless" -> scale factor = 1.0
        - "max_abs"       -> max(abs(y_raw))
        - "mean_abs"      -> mean(abs(y_raw))
        - "std"           -> std(y_raw)
        - "rms"           -> sqrt(mean(y_raw^2))
        - numeric         -> use that numeric value directly

    use_sf_for_predictions : bool
        Backward-compatible control for evaluating the fit-space callable.
        This only affects the fit-space diagnostic callable (`f_lambda_fit`).
        The main callable (`f_lambda`) is built from the postprocessed raw-space
        expression and always expects raw input u.

    u_norm : None or numeric
        The input scaling written back into the postprocessed symbolic expression.
        Default: u_sf

    y_norm : None or numeric
        The output scaling written back into the postprocessed symbolic expression.
        Default: y_sf
    """

    def __init__(
        self,
        SRmodel,
        dataobj,
        orig_dic,
        num_u: int = 200,
        device: str = "cpu",
        label: str = "diff",
        speciesLabel: str = "green",
        sig_figs: int = 2,
        density_scaling="dimensionfull",
        y_scaling="dimensionless",
        use_sf_for_predictions: bool = True,
        u_norm=None,
        y_norm=None,
        percentiles=(5, 95),
        seeds=(0, 1, 2),
    ):
        # --------
        # Inputs / config
        # --------
        self.SRmodel = SRmodel
        self.dataobj = dataobj
        self.orig_dic = orig_dic
        self.num_u = num_u
        self.device = device
        self.label = label
        self.speciesLabel = speciesLabel
        self.sig_figs = sig_figs

        self.density_scaling = density_scaling
        self.y_scaling = y_scaling
        self.use_sf_for_predictions = use_sf_for_predictions

        self.u_sf = self._resolve_density_scale(density_scaling)
        self.y_sf = None

        self.u_norm = self.u_sf if u_norm is None else u_norm
        self.y_norm = y_norm  # finalized later once y_sf is known

        self.percentiles = percentiles
        self.seeds = tuple(seeds)

        # --------
        # Stored setup / metadata
        # --------
        self.start_time = None
        self.end_time = None
        self.runtime_seconds = None
        self.runtime_hms = None

        self.model_wrappers = list(orig_dic.values())
        self.num_funcs = len(orig_dic)

        # --------
        # Histogram / u-range
        # --------
        self.hist_info = None
        self.low_u = None
        self.high_u = None

        # --------
        # Grids / arrays
        # --------
        self.u_vals_torch = None
        self.u_vals_np = None               # raw x-grid
        self.u_vals_np_fit = None           # x-grid used for fitting
        self.u_vals_np_predict = None       # fit-space diagnostic evaluation grid

        # --------
        # Ensemble predictions / weighting
        # --------
        self.weights = None
        self.f_vals_np = None               # backward-compatible alias to raw y
        self.f_vals_np_raw = None           # raw target values
        self.f_vals_np_fit = None           # scaled target values used for fitting
        self.wrapper_details = []

        # --------
        # Per-seed SR results
        # --------
        self.symbol = symbols("x0")
        self.per_seed = []

        # --------
        # PySR-only timing
        # --------
        self.seed_fit_runtimes_seconds = []
        self.seed_fit_runtimes_hms = []
        self.total_pysr_runtime_seconds = None
        self.mean_pysr_runtime_seconds = None
        self.min_pysr_runtime_seconds = None
        self.max_pysr_runtime_seconds = None

        # --------
        # Expression comparison / outputs
        # --------
        self.reference_expr = None
        self.reference_constants = None
        self.same_num_constants = None
        self.structure_matches = None
        self.const_matrix = None
        self.constant_variances = None
        self.mean_constants = None

        self.sym_expr = None                # fit-space expression
        self.sym_expr_post = None           # raw-space expression
        self.sym_expr_simplified = None
        self.sym_expr_simplified_rounded = None

        # --------
        # Callable output
        # --------
        self.f_lambda_fit = None            # fit-space callable
        self.f_lambda_fit_vals = None       # fit-space callable values
        self.f_lambda = None                # raw-space callable
        self.f_lambda_vals = None           # raw-space callable values

        # --------
        # Complexity bookkeeping
        # --------
        self.seed_pysr_complexities = []
        self.seed_selected_equations = []
        self.seed_equation_tables = []

        self.final_pysr_complexity = None
        self.final_pysr_complexity_source = None

        self.final_sympy_node_complexity = None
        self.final_simplified_sympy_node_complexity = None
        self.final_rounded_sympy_node_complexity = None

    @staticmethod
    def _seconds_to_hms(seconds):
        seconds_int = int(round(float(seconds)))
        hours, remainder = divmod(seconds_int, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    @staticmethod
    def _extract_pysr_complexity(model, sym_expr=None):
        """
        Robustly try to extract the complexity of the selected/best PySR equation.
        """
        equations_df = getattr(model, "equations_", None)
        selected_row = None
        complexity = None

        # 1) Try get_best()
        if hasattr(model, "get_best"):
            try:
                best = model.get_best()
                if isinstance(best, dict):
                    selected_row = best
                    complexity = best.get("complexity", None)
                else:
                    try:
                        selected_row = dict(best)
                        complexity = selected_row.get("complexity", None)
                    except Exception:
                        pass
            except Exception:
                pass

        # 2) Try selected model index
        if complexity is None and equations_df is not None:
            try:
                selected_idx = getattr(model, "idx_model_selection_", None)
                if selected_idx is not None:
                    row = equations_df.iloc[int(selected_idx)]
                    selected_row = dict(row)
                    complexity = row.get("complexity", None)
            except Exception:
                pass

        # 3) Try exact match against sympy string
        if complexity is None and equations_df is not None and sym_expr is not None:
            try:
                sym_str = str(sym_expr)
                for _, row in equations_df.iterrows():
                    row_sym = row.get("sympy_format", None)
                    if row_sym is not None and str(row_sym) == sym_str:
                        selected_row = dict(row)
                        complexity = row.get("complexity", None)
                        break
            except Exception:
                pass

        return complexity, selected_row, equations_df

    @staticmethod
    def _sympy_node_complexity(expr):
        """
        Fallback complexity for any SymPy expression.
        Counts total nodes in the expression tree.
        """
        if expr is None:
            return None

        try:
            return sum(1 for _ in expr.preorder_traversal())
        except Exception:
            try:
                from sympy import preorder_traversal
                return sum(1 for _ in preorder_traversal(expr))
            except Exception:
                return None

    def _resolve_density_scale(self, density_scaling):
        if isinstance(density_scaling, (int, float)):
            return float(density_scaling)

        if density_scaling == "dimensionless":
            return 1.0

        if density_scaling == "dimensionfull":
            if not hasattr(self.dataobj, "u_green_max"):
                raise AttributeError(
                    "density_scaling='dimensionfull' requires dataobj.u_green_max."
                )
            return 1e6 * self.dataobj.u_green_max

        raise ValueError(
            f"Unknown density_scaling: {density_scaling}. "
            "Expected 'dimensionless', 'dimensionfull', or numeric."
        )

    @staticmethod
    def _resolve_output_scale(y_scaling, y_values):
        y_values = np.asarray(y_values, dtype=float).ravel()

        if y_values.size == 0:
            raise ValueError("Cannot resolve y scaling from an empty target array.")

        if isinstance(y_scaling, (int, float)):
            sf = float(y_scaling)
        elif y_scaling == "dimensionless":
            sf = 1.0
        elif y_scaling == "max_abs":
            sf = float(np.max(np.abs(y_values)))
        elif y_scaling == "mean_abs":
            sf = float(np.mean(np.abs(y_values)))
        elif y_scaling == "std":
            sf = float(np.std(y_values))
        elif y_scaling == "rms":
            sf = float(np.sqrt(np.mean(y_values ** 2)))
        else:
            raise ValueError(
                f"Unknown y_scaling: {y_scaling}. "
                "Expected 'dimensionless', 'max_abs', 'mean_abs', 'std', 'rms', or numeric."
            )

        if not np.isfinite(sf) or sf == 0.0:
            raise ValueError(
                f"Resolved y scaling factor must be finite and nonzero, got {sf}."
            )

        return sf

    def _compute_u_range(self):
        self.hist_info = hist_properties(
            self.dataobj,
            speciesLabel=self.speciesLabel,
            num_bins=100,
            low=self.percentiles[0],
            high=self.percentiles[1],
        )
        self.low_u = self.hist_info["low_count"]
        self.high_u = self.hist_info["high_count"]

    def _build_u_grid(self):
        self.u_vals_torch = (
            torch.linspace(self.low_u, self.high_u, self.num_u)
            .view(-1, 1)
            .to(self.device)
        )
        self.u_vals_np = self.u_vals_torch.detach().cpu().numpy()   # raw x

        self.u_vals_np_fit = self.u_vals_np * self.u_sf             # fit-space x
        self.u_vals_np_predict = (
            self.u_vals_np_fit if self.use_sf_for_predictions else self.u_vals_np
        )

    def _compute_ensemble_predictions_and_weights(self):
        self.weights = np.zeros(self.num_u, dtype=float)
        self.f_vals_np_raw = np.zeros_like(self.u_vals_np, dtype=float)
        self.wrapper_details = []

        for wrapper in self.model_wrappers:
            if self.label == "diff":
                func = wrapper.model.diffusion
                sf = wrapper.model.D_scale
                func_name = "diffusion"
            elif self.label == "grow":
                func = wrapper.model.growth
                sf = wrapper.model.G_scale
                func_name = "growth"
            else:
                raise ValueError(
                    f"Unknown label '{self.label}'. Expected 'diff' or 'grow'."
                )

            func.to(self.device)

            with torch.no_grad():
                pred_raw = func(self.u_vals_torch).detach().cpu().numpy() * sf
                self.f_vals_np_raw += pred_raw

            u_train = np.asarray(wrapper.y_train, dtype=float).ravel()
            hist, bin_edges = np.histogram(u_train, bins=20, density=True)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

            interp_weights = np.interp(
                self.u_vals_np[:, 0],
                bin_centers,
                hist,
                left=0.0,
                right=0.0,
            )
            self.weights += interp_weights

            self.wrapper_details.append(
                {
                    "wrapper": wrapper,
                    "function_name": func_name,
                    "scale_factor": sf,
                    "u_train": u_train,
                    "hist": hist,
                    "bin_edges": bin_edges,
                    "bin_centers": bin_centers,
                    "predictions_raw": pred_raw,
                    "interp_weights": interp_weights,
                }
            )

        self.f_vals_np_raw /= max(self.num_funcs, 1)
        self.weights /= max(self.num_funcs, 1)

        # Resolve target scaling only once raw target values are known
        self.y_sf = self._resolve_output_scale(self.y_scaling, self.f_vals_np_raw)
        if self.y_norm is None:
            self.y_norm = self.y_sf

        # Build fit target
        self.f_vals_np_fit = self.f_vals_np_raw / self.y_sf

        # Backward-compatible alias
        self.f_vals_np = self.f_vals_np_raw

    def _fit_per_seed_models(self):
        U = self.symbol
        self.per_seed = []
        self.seed_fit_runtimes_seconds = []
        self.seed_fit_runtimes_hms = []

        for seed in self.seeds:
            model_i = copy.deepcopy(self.SRmodel)

            if hasattr(model_i, "random_state"):
                model_i.random_state = seed
            if hasattr(model_i, "random_seed"):
                model_i.random_seed = seed

            fit_start = time.time()
            model_i.fit(
                self.u_vals_np_fit,
                self.f_vals_np_fit.ravel(),
                weights=self.weights,
            )
            fit_end = time.time()

            fit_runtime_seconds = float(fit_end - fit_start)
            fit_runtime_hms = self._seconds_to_hms(fit_runtime_seconds)

            # sym_expr is fit-space: y_fit = sym_expr(x_fit)
            sym_expr = model_i.sympy()

            # raw-space: y_raw = y_norm * sym_expr(x_raw * u_norm)
            sym_expr_post = self.y_norm * sym_expr.subs(U, U * self.u_norm)

            complexity, selected_row, equations_df = self._extract_pysr_complexity(
                model_i,
                sym_expr=sym_expr,
            )
            sympy_nodes = self._sympy_node_complexity(sym_expr_post)

            run_info = {
                "seed": seed,
                "model": model_i,
                "sym_expr": sym_expr,                   # fit-space
                "sym_expr_post": sym_expr_post,         # raw-space
                "constants": _extract_float_constants(sym_expr_post),
                "runtime_seconds": fit_runtime_seconds,
                "runtime_hms": fit_runtime_hms,
                "pysr_complexity": complexity,
                "selected_equation": selected_row,
                "equations_df": equations_df,
                "sympy_node_complexity": sympy_nodes,
            }

            self.per_seed.append(run_info)
            self.seed_fit_runtimes_seconds.append(fit_runtime_seconds)
            self.seed_fit_runtimes_hms.append(fit_runtime_hms)

        if len(self.seed_fit_runtimes_seconds) > 0:
            runtimes = np.asarray(self.seed_fit_runtimes_seconds, dtype=float)
            self.total_pysr_runtime_seconds = float(np.sum(runtimes))
            self.mean_pysr_runtime_seconds = float(np.mean(runtimes))
            self.min_pysr_runtime_seconds = float(np.min(runtimes))
            self.max_pysr_runtime_seconds = float(np.max(runtimes))
        else:
            self.total_pysr_runtime_seconds = None
            self.mean_pysr_runtime_seconds = None
            self.min_pysr_runtime_seconds = None
            self.max_pysr_runtime_seconds = None

    def _compare_constants_across_seeds(self):
        self.reference_expr = self.per_seed[0]["sym_expr_post"]
        self.reference_constants = self.per_seed[0]["constants"]

        self.same_num_constants = all(
            len(run["constants"]) == len(self.reference_constants)
            for run in self.per_seed
        )

        if self.same_num_constants:
            self.structure_matches = all(
                str(
                    run["sym_expr_post"].subs(
                        {
                            c: 1
                            for c in preorder_traversal(run["sym_expr_post"])
                            if isinstance(c, Float)
                        }
                    )
                )
                == str(
                    self.reference_expr.subs(
                        {
                            c: 1
                            for c in preorder_traversal(self.reference_expr)
                            if isinstance(c, Float)
                        }
                    )
                )
                for run in self.per_seed
            )
        else:
            self.structure_matches = False

        if (
            self.same_num_constants
            and self.structure_matches
            and len(self.reference_constants) > 0
        ):
            self.const_matrix = np.array(
                [run["constants"] for run in self.per_seed],
                dtype=float,
            )
            self.constant_variances = np.var(self.const_matrix, axis=0)
            self.mean_constants = np.mean(self.const_matrix, axis=0)

            mean_expr = _replace_float_constants(
                self.reference_expr,
                self.mean_constants,
            )

            self.sym_expr_post = mean_expr
            self.sym_expr_simplified = sym_conv(mean_expr)

            sym_expr_var_rounded = _round_constants_by_variance(
                mean_expr,
                self.constant_variances,
            )
            self.sym_expr_simplified_rounded = sym_conv(sym_expr_var_rounded)

        else:
            self.const_matrix = None
            self.constant_variances = None
            self.mean_constants = None

            self.sym_expr_post = self.reference_expr
            self.sym_expr_simplified = sym_conv(self.reference_expr)
            self.sym_expr_simplified_rounded = sym_conv_rounded(
                self.reference_expr,
                sig_figs=self.sig_figs,
            )

    def _build_lambda(self):
        # Fit-space expression from reference seed
        self.sym_expr = self.per_seed[0]["sym_expr"]

        # Fit-space callable: expects x_fit, returns y_fit
        self.f_lambda_fit = lambdify(self.symbol, self.sym_expr, modules="numpy")
        self.f_lambda_fit_vals = self.f_lambda_fit(self.u_vals_np_predict)

        # Raw-space callable: expects raw x, returns raw y
        self.f_lambda = lambdify(self.symbol, self.sym_expr_post, modules="numpy")
        self.f_lambda_vals = self.f_lambda(self.u_vals_np)

    def _store_complexity_summary(self):
        self.seed_pysr_complexities = [
            run.get("pysr_complexity", None) for run in self.per_seed
        ]
        self.seed_selected_equations = [
            run.get("selected_equation", None) for run in self.per_seed
        ]
        self.seed_equation_tables = [
            run.get("equations_df", None) for run in self.per_seed
        ]

        self.final_pysr_complexity = (
            self.per_seed[0].get("pysr_complexity", None)
            if len(self.per_seed) > 0 else None
        )
        self.final_pysr_complexity_source = (
            f"reference_seed_{self.per_seed[0]['seed']}"
            if len(self.per_seed) > 0 else None
        )

        self.final_sympy_node_complexity = self._sympy_node_complexity(
            self.sym_expr_post
        )
        self.final_simplified_sympy_node_complexity = self._sympy_node_complexity(
            self.sym_expr_simplified
        )
        self.final_rounded_sympy_node_complexity = self._sympy_node_complexity(
            self.sym_expr_simplified_rounded
        )

    def _finalize_runtime(self):
        self.end_time = time.time()
        self.runtime_seconds = int(self.end_time - self.start_time)

        hours, remainder = divmod(self.runtime_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.runtime_hms = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def fit(self, verbose: bool = True):
        self.start_time = time.time()

        self._compute_u_range()
        self._build_u_grid()
        self._compute_ensemble_predictions_and_weights()
        self._fit_per_seed_models()
        self._compare_constants_across_seeds()
        self._build_lambda()
        self._store_complexity_summary()
        self._finalize_runtime()

        if verbose:
            print("Per-seed symbolic expressions:")
            for run in self.per_seed:
                print(
                    f"Seed {run['seed']}: {run['sym_expr_post']} "
                    f"[PySR fit time: {run['runtime_seconds']:.3f} s, "
                    f"PySR complexity: {run.get('pysr_complexity', None)}, "
                    f"SymPy nodes: {run.get('sympy_node_complexity', None)}]"
                )

            print("\nFinal symbolic expression:")
            print(self.sym_expr_post)

            print("\nRounded using constant variances:")
            print(self.sym_expr_simplified_rounded)

            print("\nScaling configuration:")
            print(f"  density_scaling        = {self.density_scaling}")
            print(f"  resolved density scale = {self.u_sf}")
            print(f"  y_scaling              = {self.y_scaling}")
            print(f"  resolved output scale  = {self.y_sf}")
            print(f"  use_sf_for_predictions = {self.use_sf_for_predictions}")
            print(f"  u_norm                 = {self.u_norm}")
            print(f"  y_norm                 = {self.y_norm}")

            print("\nFinal complexity summary:")
            print(f"  final_pysr_complexity                   = {self.final_pysr_complexity}")
            print(f"  final_sympy_node_complexity             = {self.final_sympy_node_complexity}")
            print(f"  final_simplified_sympy_node_complexity  = {self.final_simplified_sympy_node_complexity}")
            print(f"  final_rounded_sympy_node_complexity     = {self.final_rounded_sympy_node_complexity}")

            if self.constant_variances is not None:
                print("\nConstant variances:")
                for i, v in enumerate(self.constant_variances):
                    step = _rounding_step_from_variance(v)
                    print(f"  c{i}: var = {v:.6g}, rounding step = {step}")

            if self.mean_pysr_runtime_seconds is not None:
                print("\nPySR per-seed runtime summary:")
                print(f"  Mean: {self.mean_pysr_runtime_seconds:.3f} s")
                print(f"  Min : {self.min_pysr_runtime_seconds:.3f} s")
                print(f"  Max : {self.max_pysr_runtime_seconds:.3f} s")
                print(f"  Total across seeds: {self.total_pysr_runtime_seconds:.3f} s")

            print(f"\nFitting complete. Total pipeline runtime = {self.runtime_hms}")

        return self

    def to_dict(self):
        return {
            "SRmodel": self.SRmodel,
            "dataobj": self.dataobj,
            "orig_dic": self.orig_dic,
            "num_u": self.num_u,
            "device": self.device,
            "label": self.label,
            "speciesLabel": self.speciesLabel,
            "sig_figs": self.sig_figs,

            "density_scaling": self.density_scaling,
            "y_scaling": self.y_scaling,
            "use_sf_for_predictions": self.use_sf_for_predictions,

            "u_sf": self.u_sf,
            "y_sf": self.y_sf,
            "u_norm": self.u_norm,
            "y_norm": self.y_norm,

            "percentiles": self.percentiles,
            "seeds": self.seeds,

            "hist_info": self.hist_info,
            "low_u": self.low_u,
            "high_u": self.high_u,

            # x grids
            "u_vals": self.u_vals_torch * self.u_sf if self.u_vals_torch is not None else None,
            "u_vals_torch": self.u_vals_torch,
            "u_vals_np": self.u_vals_np,                 # raw x grid
            "u_vals_np_raw": self.u_vals_np,
            "u_vals_np_fit": self.u_vals_np_fit,
            "u_vals_np_predict": self.u_vals_np_predict,

            # y arrays
            "f_vals": self.f_vals_np,                    # backward-compatible alias to raw y
            "f_vals_np": self.f_vals_np,
            "f_vals_np_raw": self.f_vals_np_raw,
            "f_vals_np_fit": self.f_vals_np_fit,

            "weights": self.weights,
            "model_wrappers": self.model_wrappers,
            "num_funcs": self.num_funcs,
            "wrapper_details": self.wrapper_details,

            "runs": self.per_seed,
            "per_seed": self.per_seed,

            "seed_fit_runtimes_seconds": self.seed_fit_runtimes_seconds,
            "seed_fit_runtimes_hms": self.seed_fit_runtimes_hms,
            "total_pysr_runtime_seconds": self.total_pysr_runtime_seconds,
            "mean_pysr_runtime_seconds": self.mean_pysr_runtime_seconds,
            "min_pysr_runtime_seconds": self.min_pysr_runtime_seconds,
            "max_pysr_runtime_seconds": self.max_pysr_runtime_seconds,

            # expressions
            "sym_expr": self.sym_expr,                   # fit-space
            "sym_expr_post": self.sym_expr_post,         # raw-space
            "sym_expr_simplified": self.sym_expr_simplified,
            "sym_expr_simplified_rounded": self.sym_expr_simplified_rounded,

            "constant_variances": self.constant_variances,
            "const_matrix": self.const_matrix,
            "mean_constants": self.mean_constants,
            "same_num_constants": self.same_num_constants,
            "structure_matches": self.structure_matches,

            # callables
            "f_lambda_fit": self.f_lambda_fit,
            "f_lambda_fit_vals": self.f_lambda_fit_vals,
            "f_lambda": self.f_lambda,
            "f_lambda_vals": self.f_lambda_vals,

            "seed_pysr_complexities": self.seed_pysr_complexities,
            "seed_selected_equations": self.seed_selected_equations,
            "seed_equation_tables": self.seed_equation_tables,

            "final_pysr_complexity": self.final_pysr_complexity,
            "final_pysr_complexity_source": self.final_pysr_complexity_source,
            "final_sympy_node_complexity": self.final_sympy_node_complexity,
            "final_simplified_sympy_node_complexity": self.final_simplified_sympy_node_complexity,
            "final_rounded_sympy_node_complexity": self.final_rounded_sympy_node_complexity,

            "runtime_seconds": self.runtime_seconds,
            "runtime_hms": self.runtime_hms,
        }