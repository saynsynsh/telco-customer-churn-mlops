"""
Feature Engineering Module
TODO: Implement the functions below
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif


def scale_features(X_train, X_test, method="standard"):
    """Scale features using the specified method.
    TODO: Implement this function
    - method: "standard", "minmax", or "none"
    - Return (X_train_scaled, X_test_scaled, scaler)
    """
    method = str(method).lower()
    if method == "none":
        return X_train.copy(), X_test.copy(), None
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError("method must be 'standard', 'minmax', or 'none'.")

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    if isinstance(X_train, pd.DataFrame):
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    return X_train_scaled, X_test_scaled, scaler


def select_features(X_train, y_train, X_test, k=10):
    """Select top-k features using ANOVA F-value.
    TODO: Implement this function
    - Return (X_train_selected, X_test_selected, selector)
    """
    if X_train.shape[1] == 0:
        raise ValueError("At least one feature is required for feature selection.")
    if int(k) < 1:
        raise ValueError("k must be at least 1.")
    selected_k = min(int(k), X_train.shape[1])
    selector = SelectKBest(score_func=f_classif, k=selected_k)
    train_selected = selector.fit_transform(X_train, y_train)
    test_selected = selector.transform(X_test)
    if isinstance(X_train, pd.DataFrame):
        selected_columns = X_train.columns[selector.get_support()].tolist()
        train_selected = pd.DataFrame(train_selected, columns=selected_columns, index=X_train.index)
        test_selected = pd.DataFrame(test_selected, columns=selected_columns, index=X_test.index)
    return train_selected, test_selected, selector
