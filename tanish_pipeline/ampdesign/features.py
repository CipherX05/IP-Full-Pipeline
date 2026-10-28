"""Choosing the regressor's featurizer from config, and loading user code by "module:attribute".

The same featurizer must be used when the regressor is trained and when the loop runs. `featurizer_spec` gives a
short string that train_regressor.py stores next to the model and run_loop.py compares against the config.

Own features (Pfeature, Ankh, ESM3, ...): write a module on the import path (the project folder or the folder you run
from) with a zero-argument factory that returns a callable list[str] -> 2-D array, and set in config.yaml
    regressor: {featurizer: custom, custom: my_features:make_featurizer}
Ankh and ESM3 extraction is deliberately not built in: it was never run here, so use the code you already used for your scores.
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Callable

from .regressor import CallableFeaturizer, CompositionFeaturizer, EmbeddingFeaturizer


def load_callable(spec: str) -> Callable:
    """'package.module:attribute' -> the attribute. The project folder and the current folder are searched."""
    if ":" not in spec:
        raise ValueError(f"{spec!r}: expected 'module:attribute'")
    mod_name, attr = spec.split(":", 1)
    for p in (os.getcwd(), os.path.join(os.path.dirname(__file__), "..")):
        p = os.path.abspath(p)
        if p not in sys.path:
            sys.path.insert(0, p)
    importlib.invalidate_caches()  # a module file created after Python started is otherwise not seen
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise ImportError(f"cannot import module {mod_name!r} for {spec!r}: {e}") from e
    if not hasattr(mod, attr):
        raise AttributeError(f"module {mod_name!r} has no attribute {attr!r}")
    return getattr(mod, attr)


def featurizer_spec(reg_cfg: dict, esm_model: str) -> str:
    name = reg_cfg["featurizer"]
    if name == "composition" or name == "prot_bert":
        return name
    if name == "esm2":
        return f"esm2:{esm_model}"
    if name == "custom":
        return f"custom:{reg_cfg['custom']}"
    raise ValueError(f"unknown featurizer {name!r}: composition | esm2 | prot_bert | custom")


def build_featurizer(reg_cfg: dict, esm_model: str):
    name = reg_cfg["featurizer"]
    if name == "composition":
        return CompositionFeaturizer()
    if name == "esm2":
        return EmbeddingFeaturizer(esm_model)
    if name == "prot_bert":
        return EmbeddingFeaturizer("Rostlab/prot_bert")
    if name == "custom":
        if not reg_cfg.get("custom"):
            raise ValueError("featurizer: custom needs regressor.custom: 'module:factory' in config.yaml")
        obj = load_callable(reg_cfg["custom"])()
        return obj if isinstance(obj, CallableFeaturizer) else CallableFeaturizer(obj)
    raise ValueError(f"unknown featurizer {name!r}: composition | esm2 | prot_bert | custom")
