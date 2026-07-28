import ast
import base64
import io
import json
import multiprocessing as mp

import numpy as np
from scipy import stats as scipy_stats


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _crest_factor(x):
    rms = _rms(x)
    return float(np.max(np.abs(x)) / rms) if rms else None


ANALYSIS_REGISTRY = {
    "mean": {"fn": lambda x: float(np.mean(x)), "description": "average value"},
    "std": {"fn": lambda x: float(np.std(x)), "description": "standard deviation (spread/variability)"},
    "variance": {"fn": lambda x: float(np.var(x)), "description": "variance"},
    "rms": {"fn": _rms, "description": "root mean square - overall signal energy/amplitude"},
    "peak_to_peak": {"fn": lambda x: float(np.max(x) - np.min(x)), "description": "max minus min (total swing)"},
    "kurtosis": {
        "fn": lambda x: float(scipy_stats.kurtosis(x)),
        "description": "peakedness/impulsiveness - high values suggest sharp transients like impacts or chipping",
    },
    "skewness": {"fn": lambda x: float(scipy_stats.skew(x)), "description": "asymmetry of the value distribution"},
    "crest_factor": {
        "fn": _crest_factor,
        "description": "peak amplitude relative to RMS - high values suggest sharp spikes on a lower baseline",
    },
    "mean_abs_deviation": {
        "fn": lambda x: float(np.mean(np.abs(x - np.mean(x)))),
        "description": "average absolute deviation from the mean",
    },
}


def list_registry_for_prompt() -> dict:
    return {name: meta["description"] for name, meta in ANALYSIS_REGISTRY.items()}


def run_registered_analysis(name: str, values: np.ndarray):
    entry = ANALYSIS_REGISTRY.get(name)
    if entry is None:
        return None
    try:
        return entry["fn"](values)
    except Exception as e:
        return {"error": str(e)}



#FFT helpers 

def infer_sample_rate_hz(ts_epoch: np.ndarray) -> float:
    """Derive the sampling rate from the actual data instead of assuming one -
    row spacing isn't documented and may differ across cycles/datasets."""
    diffs = np.diff(np.sort(ts_epoch))
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 1.0
    median_dt = float(np.median(diffs))
    return 1.0 / median_dt if median_dt > 0 else 1.0


def fft_analysis(values: np.ndarray, sample_rate_hz: float):
    n = len(values)
    if n < 4:
        return None
    windowed = values - np.mean(values)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
    magnitude = np.abs(np.fft.rfft(windowed)) / n

    dominant_freq = dominant_mag = None
    if len(freqs) > 1:
        peak_idx = int(np.argmax(magnitude[1:]) + 1)  
        dominant_freq = float(freqs[peak_idx])
        dominant_mag = float(magnitude[peak_idx])

    return {
        "freqs": freqs,
        "magnitude": magnitude,
        "dominant_frequency_hz": dominant_freq,
        "dominant_magnitude": dominant_mag,
        "sample_rate_hz": sample_rate_hz,
    }




def boxplot_stats(x: np.ndarray) -> dict:
    q1, median, q3 = (float(v) for v in np.percentile(x, [25, 50, 75]))
    iqr = q3 - q1
    lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    in_range = x[(x >= lower_fence) & (x <= upper_fence)]
    lower_whisker = float(np.min(in_range)) if len(in_range) else float(np.min(x))
    upper_whisker = float(np.max(in_range)) if len(in_range) else float(np.max(x))
    outliers = x[(x < lower_whisker) | (x > upper_whisker)]
    return {
        "min": float(np.min(x)), "q1": q1, "median": median, "q3": q3,
        "max": float(np.max(x)), "lower_whisker": lower_whisker,
        "upper_whisker": upper_whisker, "outlier_count": int(len(outliers)),
    }




class UnsafeCodeError(ValueError):
    pass


_ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.Return, ast.arguments, ast.arg,
    ast.Load, ast.Store, ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.USub, ast.UAdd, ast.Call, ast.Attribute, ast.Subscript, ast.Slice,
    ast.Compare, ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq,
    ast.BoolOp, ast.And, ast.Or, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.comprehension, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
    ast.For, ast.While, ast.If, ast.Assign, ast.AugAssign, ast.Expr,
    ast.Import, ast.ImportFrom, ast.alias, ast.keyword, ast.JoinedStr,
    ast.FormattedValue, ast.Try, ast.ExceptHandler, ast.Continue, ast.Break,
    ast.Pass,
)
_FORBIDDEN_NAMES = {
    "__import__", "exec", "eval", "open", "compile", "input", "os", "sys",
    "subprocess", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "__builtins__", "help",
}

_SAFE_IMPORT_ROOTS = {"numpy", "scipy", "math"}


def _validate_ast(tree: ast.AST):
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise UnsafeCodeError(f"Disallowed syntax: {type(node).__name__}")

        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _SAFE_IMPORT_ROOTS:
                    raise UnsafeCodeError(f"Import not allowed: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _SAFE_IMPORT_ROOTS:
                raise UnsafeCodeError(f"Import not allowed: {node.module}")

        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise UnsafeCodeError(f"Disallowed name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise UnsafeCodeError(f"Disallowed attribute access: {node.attr}")


def _run_sandboxed_script(code: str, data: dict, plt_module):

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        raise UnsafeCodeError(f"Syntax error: {e}")

    _validate_ast(tree)

    def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] not in _SAFE_IMPORT_ROOTS:
            raise ImportError(f"Import not allowed in sandbox: {name}")
        return __import__(name, globals, locals, fromlist, level)

    restricted_builtins = {
        "len": len, "min": min, "max": max, "sum": sum, "abs": abs,
        "range": range, "float": float, "int": int, "round": round,
        "sorted": sorted, "enumerate": enumerate, "zip": zip, "list": list,
        "dict": dict, "str": str, "bool": bool, "set": set,
        "__import__": _restricted_import,
    }
    namespace = {
        "__builtins__": restricted_builtins,
        "np": np, "stats": scipy_stats, "plt": plt_module, "data": data,
    }
    exec(compile(tree, "<llm_analysis>", "exec"), namespace)
    return namespace.get("result")


def _neutralize_plt_io(plt_module):
    from matplotlib.figure import Figure
    real_savefig = Figure.savefig
    Figure.savefig = lambda self, *a, **k: None
    plt_module.savefig = lambda *a, **k: None
    plt_module.show = lambda *a, **k: None
    plt_module.imsave = lambda *a, **k: None
    return real_savefig


def _subprocess_worker(code: str, data_lists: dict, conn):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        real_savefig = _neutralize_plt_io(plt)

        data = {col: np.array(vals) for col, vals in data_lists.items()}
        result = _run_sandboxed_script(code, data, plt)

        chart_b64 = None
        if plt.get_fignums():
            fig = plt.gcf()
            buf = io.BytesIO()
            real_savefig(fig, buf, format="png", dpi=130)
            buf.seek(0)
            chart_b64 = base64.b64encode(buf.read()).decode("utf-8")
            plt.close("all")

        if chart_b64:
            if isinstance(result, dict):
                result = {**result, "chart_base64": chart_b64}
            else:
                result = {"result": result, "chart_base64": chart_b64} if result is not None else {"chart_base64": chart_b64}

        conn.send(("ok", result))
    except Exception as e:
        conn.send(("error", str(e)))
    finally:
        conn.close()


def run_custom_analysis(code: str, data: dict, timeout_sec: int = 5):
    tree = ast.parse(code, mode="exec")
    _validate_ast(tree)

    data_lists = {col: np.asarray(vals).tolist() for col, vals in data.items()}

    parent_conn, child_conn = mp.Pipe()
    process = mp.Process(target=_subprocess_worker, args=(code, data_lists, child_conn))
    process.start()
    process.join(timeout_sec)

    if process.is_alive():
        process.terminate()
        process.join()
        raise UnsafeCodeError(f"Analysis code timed out after {timeout_sec}s")

    if not parent_conn.poll():
        raise UnsafeCodeError("Analysis process exited without a result")

    status, payload = parent_conn.recv()
    if status == "error":
        raise UnsafeCodeError(payload)

    json.dumps(payload, default=str)  # ensure it's actually serializable before returning
    return payload