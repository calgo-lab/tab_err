import numpy as np
import pandas as pd
import pytest

from tab_err.api.high_level import create_errors, create_errors_with_config


class TestHighLevelAPI:
    """Tests the high-level API."""

    def test_create_errors_basic(self, test_data: dict[str, pd.DataFrame]) -> None:
        """Test that create_errors returns two DataFrames with expected properties."""
        seed = 42
        error_rate = 0.5
        modified_data_4rows_5columns, data_4rows_5columns_error_mask = create_errors(test_data["data_4rows_5columns"], error_rate, seed=seed)
        modified_data_10rows_3columns, data_10rows_3columns_error_mask = create_errors(test_data["data_10rows_3columns"], error_rate, seed=seed)

        # Check that they are still dataframes
        assert isinstance(modified_data_4rows_5columns, pd.DataFrame)
        assert isinstance(data_4rows_5columns_error_mask, pd.DataFrame)
        assert isinstance(modified_data_10rows_3columns, pd.DataFrame)
        assert isinstance(data_10rows_3columns_error_mask, pd.DataFrame)

        # Check Shapes
        assert modified_data_4rows_5columns.shape == test_data["data_4rows_5columns"].shape
        assert data_4rows_5columns_error_mask.shape == test_data["data_4rows_5columns"].shape
        assert modified_data_10rows_3columns.shape == test_data["data_10rows_3columns"].shape
        assert data_10rows_3columns_error_mask.shape == test_data["data_10rows_3columns"].shape

        # Assert the error masks contain only boolean values
        assert data_4rows_5columns_error_mask.dtypes.apply(lambda dt: np.issubdtype(dt, np.bool_)).all()
        assert data_10rows_3columns_error_mask.dtypes.apply(lambda dt: np.issubdtype(dt, np.bool_)).all()

        # Assert that the error masks have the correct proportion of True to False
        assert pytest.approx(error_rate) == data_4rows_5columns_error_mask.to_numpy().mean()
        assert pytest.approx(error_rate) == data_10rows_3columns_error_mask.to_numpy().mean()

    def test_create_errors_seed(self, test_data: dict[str, pd.DataFrame]) -> None:
        """Test that create_errors returns the same dataframe when a seed is used."""
        seed = 42
        error_rate = 0.5

        modified_data_1, error_mask_1 = create_errors(test_data["data_10rows_3columns"], error_rate=error_rate, seed=seed)
        modified_data_2, error_mask_2 = create_errors(test_data["data_10rows_3columns"], error_rate=error_rate, seed=seed)

        # Ensure same seed yields same dataframes
        pd.testing.assert_frame_equal(modified_data_1, modified_data_2)
        pd.testing.assert_frame_equal(error_mask_1, error_mask_2)

    def test_create_errors_error_rates(self, test_data: dict[str, pd.DataFrame]) -> None:
        """Test that create_errors returns two DataFrames with expected properties."""
        seed = 42
        for i in range(11):
            error_rate = 0.1 * float(i)
            _, data_100rows_3columns_error_mask = create_errors(test_data["data_100rows_3columns"], error_rate, seed=seed)
            _, data_10rows_3columns_error_mask = create_errors(test_data["data_10rows_3columns"], error_rate, seed=seed)
            _, data_10rows_3columns_with_datetime_error_mask = create_errors(test_data["data_10rows_3columns_with_datetime"], error_rate, seed=seed)

            # Assert that the error masks have the correct proportion of True to False
            assert pytest.approx(error_rate) == data_100rows_3columns_error_mask.to_numpy().mean()
            assert pytest.approx(error_rate) == data_10rows_3columns_error_mask.to_numpy().mean()
            assert pytest.approx(error_rate) == data_10rows_3columns_with_datetime_error_mask.to_numpy().mean()

    def test_create_errors_more_models(self, test_data: dict[str, pd.DataFrame]) -> None:
        """Test that when more error models are introduced, the create_errors method has expected DataFrame return."""
        error_rate = 1.0
        seed = 42
        n_error_models = 2

        modified_data_4rows_5columns, data_4rows_5columns_error_mask = create_errors(
            test_data["data_4rows_5columns"], error_rate, n_error_models_per_column=n_error_models, seed=seed
        )
        modified_data_10rows_3columns, data_10rows_3columns_error_mask = create_errors(
            test_data["data_10rows_3columns"], error_rate, n_error_models_per_column=n_error_models, seed=seed
        )
        modified_data_100rows_3columns, data_100rows_3columns_error_mask = create_errors(
            test_data["data_100rows_3columns"], error_rate, n_error_models_per_column=n_error_models, seed=seed
        )

        # Check that they are still dataframes
        assert isinstance(modified_data_4rows_5columns, pd.DataFrame)
        assert isinstance(data_4rows_5columns_error_mask, pd.DataFrame)
        assert isinstance(modified_data_10rows_3columns, pd.DataFrame)
        assert isinstance(data_10rows_3columns_error_mask, pd.DataFrame)
        assert isinstance(modified_data_100rows_3columns, pd.DataFrame)
        assert isinstance(data_100rows_3columns_error_mask, pd.DataFrame)

        # Check Shapes
        assert modified_data_4rows_5columns.shape == test_data["data_4rows_5columns"].shape
        assert data_4rows_5columns_error_mask.shape == test_data["data_4rows_5columns"].shape
        assert modified_data_10rows_3columns.shape == test_data["data_10rows_3columns"].shape
        assert data_10rows_3columns_error_mask.shape == test_data["data_10rows_3columns"].shape
        assert modified_data_100rows_3columns.shape == test_data["data_100rows_3columns"].shape
        assert data_100rows_3columns_error_mask.shape == test_data["data_100rows_3columns"].shape

        # Assert the error masks contain only boolean values
        assert data_4rows_5columns_error_mask.dtypes.apply(lambda dt: np.issubdtype(dt, np.bool_)).all()
        assert data_10rows_3columns_error_mask.dtypes.apply(lambda dt: np.issubdtype(dt, np.bool_)).all()
        assert data_100rows_3columns_error_mask.dtypes.apply(lambda dt: np.issubdtype(dt, np.bool_)).all()

        # Assert that the error masks have the correct proportion of True to False
        assert pytest.approx(error_rate) == data_4rows_5columns_error_mask.to_numpy().mean()
        assert pytest.approx(error_rate) == data_10rows_3columns_error_mask.to_numpy().mean()
        assert pytest.approx(error_rate) == data_100rows_3columns_error_mask.to_numpy().mean()

    def test_create_errors_mechanism_classes_balanced(self) -> None:
        """Test that EAR, one instance per conditioning column, does not dominate the mechanisms of a wide table."""
        n_columns, max_ear = 30, 20
        rng = np.random.default_rng(0)
        data = pd.DataFrame({f"col{i}": rng.random(100) for i in range(n_columns)})
        _, _, config = create_errors_with_config(data, error_rate=0.1, seed=42)

        mechanisms = [type(model.error_mechanism).__name__ for models in config.columns.values() for model in models]
        # Uniform over all instances would give EAR about 28 of 30 columns, uniform over classes about 10.
        assert mechanisms.count("EAR") <= max_ear
        assert {"EAR", "ECAR", "ENAR"} <= set(mechanisms)
