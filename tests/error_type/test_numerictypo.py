import pandas as pd
from pandas.api.types import is_numeric_dtype

from tab_err import error_mechanism, error_type
from tab_err.api.low_level import create_errors


def test_numerictypo() -> None:
    """Test that NumericTypo replaces digits and commas with a random neighboring character."""
    test_data = pd.DataFrame(
        {
            "A": [1, 2.0, 3, 45, 678, 90],
        }
    )
    modified_df, _ = create_errors(test_data, "A", 1, error_mechanism.ECAR(), error_type.NumericTypo())
    assert (test_data != modified_df).all(axis=None)  # All values were perturbed
    assert is_numeric_dtype(modified_df["A"])


def test_numerictypo_keeps_missing_values() -> None:
    """Test that NumericTypo works on a column with a missing value and leaves that value missing."""
    test_data = pd.DataFrame({"A": pd.Series([12.5, None], dtype="Float64")})
    modified_df, _ = create_errors(test_data, "A", 1, error_mechanism.ECAR(), error_type.NumericTypo())
    assert modified_df["A"][0] != test_data["A"][0]
    assert modified_df["A"].isna().to_list() == [False, True]
