import pytest

from rmf.config import ConfigError, load_defaults, validate_config


def test_dir_window_reversal_cross_check_reads_only_present_keys():
    sv = load_defaults()["schema_version"]
    validate_config({"schema_version": sv, "net": {"dir_window_reversal": .025}})   # partial: NetConfig checks the merge
    for net in ({"loc_own": False}, {"head_scale": "free"}):
        with pytest.raises(ConfigError, match="dir_window_reversal"):
            validate_config({"schema_version": sv, "net": {"dir_window_reversal": .025, **net}})
    validate_config({"schema_version": sv, "net": {"dir_window_reversal": .025, "loc_own": True, "head_scale": "unit"}})
