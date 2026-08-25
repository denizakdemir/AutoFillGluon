# Standard library imports
import os
import shutil
import pickle
from random import shuffle

# Third-party imports
import pandas as pd
import numpy as np

# AutoGluon imports
from autogluon.tabular import TabularPredictor
# to evaluate use scikit-learn metrics
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error

import contextlib
import sys

import logging
logger = logging.getLogger(__name__)


@contextlib.contextmanager
def redirect_stdout_to_file(file_path):
    """
    Context manager for redirecting standard output to a file.

    This context manager temporarily redirects the standard output (sys.stdout)
    to the specified file. Any print statements or output generated within
    the context will be written to the file instead of the console. Once the
    context is exited, the standard output is restored to its original state,
    and the file is closed.

    Parameters:
    file_path (str): The path to the file where the standard output will be redirected.
                    The file is opened in append mode, so existing content will not be overwritten.
    """
    original_stdout = sys.stdout
    file = open(file_path, 'a')
    sys.stdout = file
    try:
        yield
    finally:
        sys.stdout = original_stdout
        file.close()


class Imputer:
    def __init__(self, num_iter=10, time_limit=60, presets=['medium_quality', 'optimize_for_deployment'],
                 column_settings=None, use_missingness_features=False, simple_impute_columns=None):
        """
        Imputer leveraging AutoGluon for predictive imputation of missing data.

        Parameters
        ----------
        num_iter : int, optional (default=10)
            Number of iterations for the imputation process.

        time_limit : int, optional (default=60)
            Time in seconds for each individual model training during the imputation.

        presets : list[str] or str, optional (default=['medium_quality', 'optimize_for_deployment'])
            Configuration presets to use with AutoGluon. For detailed options, refer to the AutoGluon documentation.

        column_settings : dict, optional (default=None)
            Fine-tuning for specific columns. Allows setting time limits, presets per column and evaluation metric, e.g.,
            {'column_name': {'time_limit': 120, 'presets': 'best_quality', 'eval_metric': 'roc_auc'}}.

        use_missingness_features : bool, optional (default=False)
            If True, additional features indicating the missingness of other columns will be added to the dataset during imputation.

        simple_impute_columns : list, optional (default=None)
            Columns that should only ever receive the initial mean/mode imputation and never
            have a predictive model trained for them.

        Attributes
        ----------
        col_data_types : dict
            Dictionary mapping column names to their data types ('numeric' or 'object').

        initial_imputes : dict
            Initial imputation values for each column, either mean (for numeric columns) or mode (for object columns).

        models : dict
            Dictionary storing trained AutoGluon models for each column with missing data.

        missing_cells : pandas.DataFrame
            DataFrame indicating the location of missing values in the original input.

        colsummary : dict
            Summary statistics or unique values for each column, assisting in consistent imputation during the transform step.
        """
        self.num_iter = num_iter
        self.time_limit = time_limit
        self.presets = presets
        self.col_data_types = {}
        self.initial_imputes = {}
        self.models = {}
        self.colsummary = {}
        self.column_settings = column_settings or {}
        self.use_missingness_features = use_missingness_features
        self.simple_impute_columns = simple_impute_columns or []
        self.missing_cells = None

    def dataset_overview(self, train_data, test_data, label):
        """
        Provide an overview of the dataset using AutoGluon's EDA tools.

        Parameters:
        ----------
        train_data : DataFrame
            The training dataset.
        test_data : DataFrame
            The testing dataset.
        label : str
            The target variable.

        Returns:
        -------
        None. Prints the overview of the dataset.
        """
        try:
            # Imported lazily: autogluon.eda is an optional, separately-versioned
            # package and is not required for the core imputation functionality.
            from autogluon.eda import auto
            auto.dataset_overview(train_data=train_data, test_data=test_data, label=label)
        except ImportError as e:
            logger.error(f"autogluon.eda is not installed; dataset_overview is unavailable: {e}")
        except Exception as e:
            logger.error(f"An error occurred while providing the dataset overview: {e}")

    def missingness_matrix(self, df):
        """
        Build a boolean-as-int missingness indicator matrix for the given dataframe.

        Parameters
        ----------
        df : pandas.DataFrame
            The dataframe to compute missingness indicators for.

        Returns
        -------
        pandas.DataFrame
            A dataframe with one ``{column}_missing`` column per input column, containing
            1 where the original value was missing and 0 otherwise.
        """
        missingness = df.isnull().astype(int)
        missingness.columns = [f"{col}_missing" for col in df.columns]
        return missingness

    def _model_dir(self, base_path, col):
        return os.path.join(base_path, f"ag_imputer_{col}")

    def fit(self, X_missing, save_path=None):
        logger.info("Fitting the imputer to the data...")
        with redirect_stdout_to_file('autogluon_fit.log'):
            self.missing_cells = pd.isnull(X_missing)
            X_imputed = X_missing.copy()

            if self.use_missingness_features:
                missingness_cols = self.missingness_matrix(X_missing)
                X_imputed = pd.concat([X_imputed, missingness_cols], axis=1)

            for col in X_missing.columns:
                if X_imputed[col].dtype == 'object' or str(X_imputed[col].dtype) == 'category':
                    self.col_data_types[col] = 'object'
                    mode_value = X_imputed[col].mode().iloc[0]
                    X_imputed[col] = X_imputed[col].fillna(mode_value)
                    self.initial_imputes[col] = mode_value
                else:
                    self.col_data_types[col] = 'numeric'
                    mean_value = X_imputed[col].mean()
                    X_imputed[col] = X_imputed[col].fillna(mean_value)
                    self.initial_imputes[col] = mean_value

            base_path = save_path if save_path is not None else "AutogluonModels"

            for iteration in range(self.num_iter):
                columns = list(X_imputed.columns)
                shuffle(columns)

                for col in columns:
                    if (col.endswith('_missing') and self.use_missingness_features) or col in self.simple_impute_columns:
                        continue
                    logger.debug(f"Processing column {col}")

                    mask = self.missing_cells[col] == False

                    col_time_limit = self.column_settings.get(col, {}).get('time_limit', self.time_limit)
                    col_presets = self.column_settings.get(col, {}).get('presets', self.presets)
                    col_label = self.column_settings.get(col, {}).get('label', col)
                    col_eval_metric = self.column_settings.get(col, {}).get('eval_metric', None)

                    model_save_path = self._model_dir(base_path, col)
                    if os.path.exists(model_save_path):
                        shutil.rmtree(model_save_path)

                    predictor = TabularPredictor(
                        label=col_label,
                        eval_metric=col_eval_metric,
                        path=model_save_path,
                    ).fit(
                        X_imputed[mask],
                        time_limit=col_time_limit,
                        presets=col_presets,
                        verbosity=0,
                    )

                    mask_missing = self.missing_cells[col] == True
                    if mask_missing.any():
                        X_imputed.loc[mask_missing, col] = predictor.predict(X_imputed.loc[mask_missing])

                    self.models[col] = predictor

            self.colsummary = {}
            for col in X_missing.columns:
                if self.col_data_types[col] == 'numeric':
                    self.colsummary[col] = {'min': X_imputed[col].min(), 'max': X_imputed[col].max()}
                else:
                    self.colsummary[col] = {'categories': list(pd.unique(X_imputed[col]))}

            # Drop any missingness indicator helper columns from the returned frame;
            # they are an internal training aid, not part of the imputed dataset.
            if self.use_missingness_features:
                helper_cols = [c for c in X_imputed.columns if c.endswith('_missing') and c not in X_missing.columns]
                X_imputed = X_imputed.drop(columns=helper_cols)

        return X_imputed

    def transform(self, X_missing):
        """
        Imputes missing values in the dataset using pre-trained models and initial imputation values.

        Parameters:
        ----------
        X_missing : DataFrame
            The dataset with missing values that need to be imputed. It is assumed to have the same structure
            as the dataset used during model training.

        Returns:
        -------
        DataFrame
            The dataset with imputed values.
        """
        X_imputed = X_missing.copy()
        if self.use_missingness_features:
            missingness_cols = self.missingness_matrix(X_missing)
            X_imputed = pd.concat([X_imputed, missingness_cols], axis=1)

        for col in X_missing.columns:
            if col in self.initial_imputes:
                X_imputed[col] = X_imputed[col].fillna(self.initial_imputes[col])

        for iteration in range(self.num_iter):
            columns = list(X_missing.columns)
            shuffle(columns)

            for col in columns:
                if (col.endswith('_missing') and self.use_missingness_features) or col in self.simple_impute_columns:
                    continue
                mask_missing = pd.isnull(X_missing[col])

                if not mask_missing.any():
                    continue

                if col in self.models:
                    try:
                        X_imputed.loc[mask_missing, col] = self.models[col].predict(X_imputed.loc[mask_missing])
                    except Exception as e:
                        logger.error(f"An error occurred while predicting column {col}: {e}")
                else:
                    logger.warning(f"No model found for column {col}. Skipping imputation.")

            for col in columns:
                if col in self.col_data_types and self.col_data_types[col] == 'object':
                    X_imputed[col] = X_imputed[col].astype('category')
                    X_imputed[col] = X_imputed[col].cat.set_categories(self.colsummary[col]['categories'])

        if self.use_missingness_features:
            helper_cols = [c for c in X_imputed.columns if c.endswith('_missing') and c not in X_missing.columns]
            X_imputed = X_imputed.drop(columns=helper_cols)

        return X_imputed

    def feature_importance(self, X_imputed):
        """
        Computes the feature importance for each column using the pre-trained models.

        Parameters:
        ----------
        X_imputed : DataFrame
            The dataset with imputed values, used to evaluate feature importance.

        Returns:
        -------
        dict
            A dictionary containing feature importances (as a DataFrame) for each modeled column,
            or None if computing importance failed for that column.
        """
        data = X_imputed
        if self.use_missingness_features:
            missing_helper_cols = [f"{col}_missing" for col in X_imputed.columns]
            if not set(missing_helper_cols).issubset(X_imputed.columns):
                # Reconstruct the missingness indicator features the models were
                # trained on; they are not part of the imputed dataset itself.
                missingness_cols = self.missingness_matrix(X_imputed)
                data = pd.concat([X_imputed, missingness_cols], axis=1)

        feature_importances = {}
        for col, model in self.models.items():
            try:
                feature_importances[col] = model.feature_importance(data)
            except Exception as e:
                feature_importances[col] = None
                logger.error(f"An error occurred while computing feature importance for column '{col}': {e}")

        return feature_importances

    def save_models(self, path):
        """
        Saves the trained models and related data to the specified directory.

        Parameters:
        ----------
        path : str
            The directory path where the models and related data will be saved. If the directory does not
            exist, it will be created.
        """
        if not os.path.exists(path):
            os.makedirs(path)
            logger.info(f"Created directory {path}")

        for col, model in self.models.items():
            dest_dir = os.path.join(path, f"ag_imputer_{col}")
            try:
                if os.path.exists(dest_dir):
                    shutil.rmtree(dest_dir)
                if os.path.abspath(model.path) != os.path.abspath(dest_dir):
                    shutil.copytree(model.path, dest_dir)
                logger.info(f"Saved model for column '{col}' to {dest_dir}")
            except Exception as e:
                logger.error(f"Failed to save model for column '{col}': {e}")

        try:
            with open(os.path.join(path, 'initial_imputes.pkl'), 'wb') as f:
                pickle.dump(self.initial_imputes, f)
            logger.info(f"Saved initial imputes to {os.path.join(path, 'initial_imputes.pkl')}")
        except Exception as e:
            logger.error(f"Failed to save initial imputes: {e}")

        try:
            with open(os.path.join(path, 'colsummary.pkl'), 'wb') as f:
                pickle.dump(self.colsummary, f)
            logger.info(f"Saved column summary to {os.path.join(path, 'colsummary.pkl')}")
        except Exception as e:
            logger.error(f"Failed to save column summary: {e}")

        try:
            with open(os.path.join(path, 'model_columns.pkl'), 'wb') as f:
                pickle.dump(list(self.models.keys()), f)
            logger.info(f"Saved model columns to {os.path.join(path, 'model_columns.pkl')}")
        except Exception as e:
            logger.error(f"Failed to save model columns: {e}")

        try:
            with open(os.path.join(path, 'col_data_types.pkl'), 'wb') as f:
                pickle.dump(self.col_data_types, f)
        except Exception as e:
            logger.error(f"Failed to save column data types: {e}")

        # Persist configuration needed to reproduce fit-time behavior (e.g. the
        # missingness-indicator features that trained models may depend on).
        try:
            config = {
                'use_missingness_features': self.use_missingness_features,
                'simple_impute_columns': self.simple_impute_columns,
                'column_settings': self.column_settings,
                'num_iter': self.num_iter,
                'time_limit': self.time_limit,
                'presets': self.presets,
            }
            with open(os.path.join(path, 'config.pkl'), 'wb') as f:
                pickle.dump(config, f)
        except Exception as e:
            logger.error(f"Failed to save imputer configuration: {e}")

    def load_models(self, path):
        """
        Loads the trained models and related metadata from the specified directory.

        Parameters:
        ----------
        path : str
            The directory path from which the models and related data will be loaded.
        """
        with open(os.path.join(path, 'model_columns.pkl'), 'rb') as f:
            model_columns = pickle.load(f)

        self.models = {}
        for col in model_columns:
            self.models[col] = TabularPredictor.load(os.path.join(path, f"ag_imputer_{col}"))

        with open(os.path.join(path, 'initial_imputes.pkl'), 'rb') as f:
            self.initial_imputes = pickle.load(f)

        with open(os.path.join(path, 'colsummary.pkl'), 'rb') as f:
            self.colsummary = pickle.load(f)

        col_data_types_path = os.path.join(path, 'col_data_types.pkl')
        if os.path.exists(col_data_types_path):
            with open(col_data_types_path, 'rb') as f:
                self.col_data_types = pickle.load(f)
        else:
            # Fall back to inferring types from the loaded column summary.
            self.col_data_types = {
                col: ('numeric' if 'min' in summary else 'object')
                for col, summary in self.colsummary.items()
            }

        config_path = os.path.join(path, 'config.pkl')
        if os.path.exists(config_path):
            with open(config_path, 'rb') as f:
                config = pickle.load(f)
            self.use_missingness_features = config.get('use_missingness_features', self.use_missingness_features)
            self.simple_impute_columns = config.get('simple_impute_columns', self.simple_impute_columns)
            self.column_settings = config.get('column_settings', self.column_settings)
            self.num_iter = config.get('num_iter', self.num_iter)
            self.time_limit = config.get('time_limit', self.time_limit)
            self.presets = config.get('presets', self.presets)
        else:
            logger.warning(
                "No config.pkl found; use_missingness_features and other fit-time settings "
                "were not restored and may not match the loaded models."
            )

    def add_missingness_at_random(self, data, percentage):
        """
        Add missingness at random at a specified percentage without overlapping with original missingness.

        Parameters
        ----------
        data : pandas.DataFrame
            The input data.
        percentage : float
            The fraction (0-1) of non-missing values to set to NaN, per column.

        Returns
        -------
        pandas.DataFrame
            The data with added missingness.
        dict
            Dictionary containing indices of additional missingness for each column.
        """
        modified_data = data.copy(deep=True)
        missingness_indices = {}

        for col in modified_data.columns:
            if col not in self.models:
                logger.warning(f"No model found for column {col}. Skipping...")
                continue

            non_missing_indices = modified_data[col].dropna().index

            n_missing = int(len(non_missing_indices) * percentage)
            logger.info(f"Adding missingness to column {col}: {n_missing} values will be set to NaN")

            missing_indices = np.random.choice(non_missing_indices, size=n_missing, replace=False)
            modified_data.loc[missing_indices, col] = np.nan
            missingness_indices[col] = missing_indices.tolist()
            logger.info(f"Missingness added to column {col}")

        return modified_data, missingness_indices

    def evaluate_imputation(self, data, percentage, ntimes=10):
        """
        Evaluates the imputation performance of the model by measuring the accuracy or error metrics on imputed data.

        Parameters:
        ----------
        data : DataFrame
            The original dataset containing the true values.
        percentage : float
            The fraction (0-1) of data to randomly introduce as missing in each iteration.
        ntimes : int, optional, default=10
            The number of times to repeat the evaluation process.

        Returns:
        -------
        dict
            A dictionary where each key is the iteration number and each value is another dictionary containing
            evaluation metrics for each column.
        """
        accuracies = {}

        for rep in range(ntimes):
            results = {}
            modified_data, missingness_indices = self.add_missingness_at_random(data, percentage)
            logger.info(f"Missing data introduced in {percentage * 100}% of the dataset")
            imputed_data = self.transform(modified_data)
            logger.info("Data imputation completed")

            for col in data.columns:
                if col not in self.models:
                    logger.warning(f"No model found for column {col}. Skipping...")
                    continue
                y_true_subset = data.loc[missingness_indices[col], col]
                y_pred_subset = imputed_data.loc[missingness_indices[col], col]

                valid_indices = ~y_true_subset.isna()
                y_true_subset = y_true_subset[valid_indices]
                y_pred_subset = y_pred_subset[valid_indices]

                if len(y_true_subset) == 0:
                    continue

                logger.info(f"Evaluating column {col}")

                if self.col_data_types[col] == 'object':
                    evaluation_acc_score = accuracy_score(y_true_subset, y_pred_subset)
                    evaluation = {'accuracy': evaluation_acc_score}
                    logger.info(f"Accuracy for column {col}: {evaluation_acc_score:.4f}")
                else:
                    evaluation_mse_score = mean_squared_error(y_true_subset, y_pred_subset)
                    evaluation_mae_score = mean_absolute_error(y_true_subset, y_pred_subset)
                    evaluation = {'mse': evaluation_mse_score, 'mae': evaluation_mae_score}
                    logger.info(f"MSE for column {col}: {evaluation_mse_score:.4f}, MAE for column {col}: {evaluation_mae_score:.4f}")

                results[col] = evaluation
            accuracies[rep] = results
        logger.info("Imputation evaluation completed")
        return accuracies


def multiple_imputation(data, n_imputations=5, fitonce=False, **kwargs):
    """
    Perform multiple imputation on a dataset using the Imputer class.

    Parameters:
    ----------
    data : pandas DataFrame
        The dataset with missing values to be imputed.
    n_imputations : int, optional (default=5)
        Number of multiple imputations to be performed.
    fitonce : bool, optional (default=False)
        If True, fit the model only once and reuse it for all imputations (note that with a single
        set of models, the repeated transforms will not differ except through their random column
        processing order). If False, a fresh Imputer is fit for each imputation.
    **kwargs :
        Arguments to be passed to the Imputer class.

    Returns:
    -------
    imputed_datasets : list of pandas DataFrame
        List of datasets with imputed values.
    """
    imputed_datasets = []

    if fitonce:
        logger.info("Fitting the model once and imputing multiple times...")
        imputer = Imputer(**kwargs)
        imputer.fit(data)
        for i in range(n_imputations):
            try:
                imputed_data = imputer.transform(data)
                imputed_datasets.append(imputed_data)
            except Exception as e:
                logger.error(f"Error during imputation {i + 1}: {e}")
                break
    else:
        for i in range(n_imputations):
            logger.debug(f"Performing imputation {i + 1}/{n_imputations}")
            try:
                imputer = Imputer(**kwargs)
                imputed_data = imputer.fit(data)
                imputed_datasets.append(imputed_data)
            except Exception as e:
                logger.error(f"Error during imputation {i + 1}: {e}")
                break
    return imputed_datasets
