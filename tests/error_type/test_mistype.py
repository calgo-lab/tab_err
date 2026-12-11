import pandas as pd

from tab_err import error_type


def test_mistype_valid_columns_exclude_uninferable_dtypes() -> None:
    """Test that Mistype only reports columns whose target dtype _apply can infer, so the high level API does not fail."""
    test_data = pd.DataFrame(
        {
            "int": [1, 2, 3],
            "float": [1.0, 2.0, 3.0],
            "category": pd.Series(["a", "b", "a"], dtype="category"),
            "object": ["a", "b", "c"],
        }
    )
    assert error_type.Mistype().get_valid_columns(test_data) == ["int", "float"]
