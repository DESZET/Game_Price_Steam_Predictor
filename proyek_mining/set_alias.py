"""Deprecated: the current application loads a versioned pair of local bundles.

The former Registry alias referenced a single price model and cannot represent
the paired price-regression and discount-classification pipeline.
"""

raise SystemExit(
    "Registry alias lama sudah tidak dipakai. Latih model dengan 01_train.py; "
    "pasangan bundle tersimpan di model_price_steam.joblib dan model_discount_steam.joblib."
)
