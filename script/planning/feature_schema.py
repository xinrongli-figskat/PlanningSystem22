"""Ordered feature names shared by extraction and inference without CT dependencies."""

FEATURE_COLUMNS = ("f1_entry_hu", "f2_transition_hu", "f3_tip_hu", "f4_body_hu",
                   "f5_thread_hu", "f6_cv", "f7_insert_len_mm",
                   "f8_fill_ratio", "f9_offset_deg", "f10_age")

# BMD replaces only the five local HU means. F6 remains the original HU CV.
BMD_COLUMNS = {name: name[:-3] + "_bmd" for name in FEATURE_COLUMNS[:5]}
