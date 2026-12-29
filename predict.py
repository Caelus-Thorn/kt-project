"""对外预测接口，评测时调用 predict(history, target)。"""

import pickle
from pathlib import Path

from src.data import parse_kc
from src.features import features

_ROOT = Path(__file__).resolve().parent
_BUNDLE = None


def _load():
    global _BUNDLE
    if _BUNDLE is None:
        with open(_ROOT / "models" / "kt.pkl", "rb") as f:
            _BUNDLE = pickle.load(f)
    return _BUNDLE


def predict(history: list[dict], target: dict) -> float:
    """history: [{'item_id': 12, 'kc_ids': [3, 5], 'correct': 1}, ...]
       target:  {'item_id': 18, 'kc_ids': [6]}
       返回：答对概率，0~1
    """
    bundle = _load()
    stats = bundle["stats"]

    if not history:
        return float(stats["global_acc"])

    x = features(history, target, stats)
    xs = bundle["scaler"].transform([x])
    return float(bundle["model"].predict_proba(xs)[0, 1])