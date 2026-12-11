import pandas as pd

from tab_err import error_type


def test_permutate_valid_columns_require_separator_in_every_value() -> None:
    """Test that Permutate only reports columns it can split, so the high level API does not fail."""
    test_data = pd.DataFrame(
        {
            "all": ["Ada Lovelace", "Alan Turing"],
            "some": ["Ada Lovelace", "Turing"],
            "none": ["Ada", "Alan"],
            "missing": pd.Series(["Ada Lovelace", None], dtype="string"),
            "mixed": ["Ada Lovelace", 1],
            "int": [1, 2],
        }
    )
    assert error_type.Permutate().get_valid_columns(test_data) == ["all", "missing"]
    assert error_type.Permutate({"permutation_separator": "a"}).get_valid_columns(test_data) == ["all", "none", "missing"]
