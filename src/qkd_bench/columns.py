"""Column groups of windows.csv.

Feature: anything Alice and Bob can compute from their own records plus the public
classical discussion. These are the only allowed detector inputs.
Label: everything else (ground truth); never a detector input.

The lists describe a run with decoys enabled (the default). With
`source.decoy_enabled = False` the decoy and vacuum class columns and the decoy
estimates are absent.
"""

ID_COLUMNS = ("scenario", "seed", "window", "macro_time_s")

FEATURE_COLUMNS = (
    # counts and rates
    "pulses", "clicks", "click_rate", "double_click_rate", "d1_share",
    # sifted key and errors
    "sifted_bits", "qber", "qber_z", "qber_x", "sifted_z", "sifted_x",
    # correlation in discarded (different-basis) rounds
    "corr_zx", "corr_xz",
    # per intensity class
    "gain_signal", "qber_signal", "pulses_signal",
    "gain_decoy", "qber_decoy", "pulses_decoy",
    "gain_vacuum", "qber_vacuum", "pulses_vacuum",
    # decoy estimates, this window and pooled over the last 5 windows
    "y0", "y1_lower", "e1_upper", "skr_asym",
    "y0_r5", "y1_lower_r5", "e1_upper_r5", "skr_asym_r5",
    # inter-click interval histogram
    *(f"ici_{i}" for i in range(11)), "ici_short",
)

LABEL_COLUMNS = (
    "attack", "is_attack",
    "drift_theta", "drift_phi", "drift_chi", "drift_err_z", "drift_err_x",
    "raman_power_mw", "raman_rate", "raman_injected",
    "ir_scheduled", "ir_active", "ir_fraction", "ir_attacked_share", "ir_info_window",
    "jam_scheduled", "jam_active", "jam_target_increase", "jam_rate", "jam_injected", "jam_info_window",
    "loss_active", "loss_extra_db",
    "faraday_active", "faraday_rotation",
)
