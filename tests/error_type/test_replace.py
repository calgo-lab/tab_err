import pandas as pd

from tab_err import error_mechanism, error_type
from tab_err.api.low_level import create_errors


def test_replace_draws_character_per_column() -> None:
    """Test that Replace ignores empty values when drawing a character and draws a new one for each column."""
    test_data = pd.DataFrame({"A": ["", "", "a"], "B": ["b", "b", "b"]})
    replace = error_type.Replace()
    for column in ["A", "B"]:
        modified_df, _ = create_errors(test_data, column, 1, error_mechanism.ECAR(), replace)
        assert modified_df[column].to_list() == ["", "", ""]
