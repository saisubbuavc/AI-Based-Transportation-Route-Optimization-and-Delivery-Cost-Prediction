
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE = Path(__file__).resolve().parents[1]

RAW = BASE / "data" / "raw"
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"

MODELS.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)


# Cost assumptions
FUEL_COST_PER_KM = 8.0
DRIVER_COST_PER_HOUR = 120.0
SERVICE_COST_PER_STOP = 0.0

# Route optimization assumptions
PLANNING_HORIZON = 48 * 60
LATE_DELIVERY_PENALTY = 1000


# Model file paths
MODEL_PATH = MODELS / "travel_time_ann.keras"
SCALER_PATH = MODELS / "feature_scaler.joblib"
FEATURES_PATH = MODELS / "feature_columns.joblib"


# ============================================================
# 2. DATASET FILE DISCOVERY
# ============================================================

def _day_number(path):

    match = re.search(
        r"day[_\s-]*(\d+)",
        str(path).lower()
    )

    return int(match.group(1)) if match else None


def _day_number_from_text(text):

    match = re.search(
        r"day[_\s-]*(\d+)",
        str(text).lower()
    )

    return int(match.group(1)) if match else None


def find_day_files(day, raw_dir=RAW):

    files = (
        list(Path(raw_dir).rglob("*.xlsx"))
        + list(Path(raw_dir).rglob("*.xls"))
    )

    def pick(pattern):

        candidates = [
            p for p in files
            if re.search(pattern, p.name.lower())
            and _day_number(p) == day
        ]

        return candidates[0] if candidates else None

    distance = pick(
        r"distance.*matrix|matrix.*distance"
    )

    most_likely = pick(
        r"time.*most.?likely|most.?likely.*time"
    )

    orders = [
        p for p in files
        if p.name.lower() == "orders.xlsx"
    ]

    orders_file = orders[0] if orders else None

    return distance, most_likely, orders_file


# ============================================================
# 3. READ DISTANCE AND TRAVEL-TIME MATRICES
# ============================================================

def _read_matrix(path):

    if path is None:

        raise FileNotFoundError(
            "Requested matrix workbook not found. "
            "Check the files inside data/raw."
        )

    df = pd.read_excel(
        path,
        header=0,
        index_col=0
    )

    # Remove unnamed rows and columns
    df = df.loc[
        ~df.index.astype(str).str.contains(
            "^Unnamed",
            case=False,
            na=False
        )
    ]

    df = df.loc[
        :,
        ~df.columns.astype(str).str.contains(
            "^Unnamed",
            case=False,
            na=False
        )
    ]

    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Fallback for workbooks without row/column labels
    if df.isna().all().all():

        df = pd.read_excel(
            path,
            header=None
        )

        df = df.apply(
            pd.to_numeric,
            errors="coerce"
        )

    df = (
        df.dropna(axis=0, how="all")
          .dropna(axis=1, how="all")
    )

    matrix = df.to_numpy(dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:

        raise ValueError(
            f"Expected a square matrix in {path.name}, "
            f"but received {matrix.shape}."
        )

    if not np.isfinite(matrix).all():

        raise ValueError(
            f"Matrix {path.name} contains missing or invalid values."
        )

    if (matrix < 0).any():

        raise ValueError(
            f"Matrix {path.name} contains negative values."
        )

    return matrix


# ============================================================
# 4. READ ORDERS FOR THE SELECTED DAY
# ============================================================

def _read_orders(path, n_nodes, day=None):

    if path is None:

        warnings.warn(
            "orders.xlsx not found. "
            "Using default service times and time windows."
        )

        return pd.DataFrame({
            "service_time_min": np.zeros(n_nodes - 1),
            "earliest_min": np.zeros(n_nodes - 1),
            "latest_min": np.full(n_nodes - 1, 24 * 60)
        })

    excel = pd.ExcelFile(path)

    sheets = excel.sheet_names

    # Select the correct daily worksheet
    matching_sheets = [
        sheet for sheet in sheets
        if _day_number_from_text(sheet) == day
    ]

    if matching_sheets:

        selected_sheet = matching_sheets[0]

    elif len(sheets) == 1:

        selected_sheet = sheets[0]

    else:

        raise ValueError(
            f"Could not identify the worksheet for Day {day}. "
            f"Available worksheets: {sheets}"
        )

    df = pd.read_excel(
        path,
        sheet_name=selected_sheet
    )

    df.columns = [
        str(col).strip().lower().replace(" ", "_")
        for col in df.columns
    ]

    def find_column(keys):

        for col in df.columns:

            if any(key in col for key in keys):
                return col

        return None

    service_col = find_column([
        "service_time",
        "service"
    ])

    earliest_col = find_column([
        "earliest",
        "time_window_start",
        "eat"
    ])

    latest_col = find_column([
        "latest",
        "time_window_end",
        "lat"
    ])

    def numeric_column(column, default):

        if column is None:
            return pd.Series(default, index=df.index)

        return pd.to_numeric(
            df[column],
            errors="coerce"
        )

    orders = pd.DataFrame({

        "service_time_min": numeric_column(
            service_col, 0
        ),

        "earliest_min": numeric_column(
            earliest_col, 0
        ),

        "latest_min": numeric_column(
            latest_col, 24 * 60
        )

    })

    orders = orders.dropna(
        how="all"
    ).reset_index(drop=True)

    # Remove a depot row if the workbook contains one
    if len(orders) == n_nodes:

        orders = orders.iloc[1:].reset_index(drop=True)

    orders = orders.fillna({
        "service_time_min": 0,
        "earliest_min": 0,
        "latest_min": 24 * 60
    })

    if len(orders) != n_nodes - 1:

        raise ValueError(
            f"Day {day}: Expected {n_nodes - 1} delivery orders, "
            f"but found {len(orders)} in worksheet "
            f"'{selected_sheet}'."
        )

    if (orders["service_time_min"] < 0).any():

        raise ValueError("Service times cannot be negative.")

    if (orders["earliest_min"] < 0).any():

        raise ValueError("Earliest times cannot be negative.")

    if (
        orders["latest_min"] < orders["earliest_min"]
    ).any():

        raise ValueError(
            "Some latest delivery times are earlier "
            "than their earliest delivery times."
        )

    return orders.reset_index(drop=True)


# ============================================================
# 5. LOAD DATA FOR A PARTICULAR DELIVERY DAY
# ============================================================

def load_day(day, raw_dir=RAW):

    distance_file, time_file, orders_file = find_day_files(
        day,
        raw_dir
    )

    distance = _read_matrix(distance_file)

    actual_most_likely = _read_matrix(time_file)

    if distance.shape != actual_most_likely.shape:

        raise ValueError(
            f"Distance matrix {distance.shape} and "
            f"time matrix {actual_most_likely.shape} differ."
        )

    orders = _read_orders(
        orders_file,
        distance.shape[0],
        day=day
    )

    return distance, actual_most_likely, orders


# ============================================================
# 6. BUILD ANN TRAINING DATA
# ============================================================

def build_training_data(raw_dir=RAW):

    rows = []

    for day in range(1, 10):

        try:

            distance, travel_time, orders = load_day(
                day,
                raw_dir
            )

        except FileNotFoundError:

            continue

        n = distance.shape[0]

        for origin in range(n):

            for destination in range(n):

                if origin == destination:
                    continue

                dist = distance[origin, destination]

                travel = travel_time[
                    origin, destination
                ]

                if not np.isfinite(dist) or not np.isfinite(travel):
                    continue

                if dist < 0 or travel < 0:
                    continue

                rows.append((
                    dist,
                    origin,
                    destination,
                    day,
                    travel
                ))

    if not rows:

        raise RuntimeError(
            "No training data found. "
            "Run python download_data.py and check data/raw."
        )

    training_df = pd.DataFrame(
        rows,
        columns=[
            "distance_km",
            "origin_node",
            "destination_node",
            "day",
            "travel_time_min"
        ]
    )

    return training_df


# ============================================================
# 7. TRAIN ARTIFICIAL NEURAL NETWORK
# ============================================================

def train_ann(
    training_df,
    epochs=80,
    batch_size=256
):

    import tensorflow as tf

    from tensorflow.keras import Sequential

    from tensorflow.keras.layers import (
        Dense,
        Dropout,
        Input
    )

    from tensorflow.keras.callbacks import EarlyStopping

    features = [
        "distance_km",
        "origin_node",
        "destination_node",
        "day"
    ]

    X = training_df[features].astype(float).values

    y = training_df[
        "travel_time_min"
    ].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    model = Sequential([

        Input(shape=(X_train_scaled.shape[1],)),

        Dense(64, activation="relu"),

        Dropout(0.15),

        Dense(32, activation="relu"),

        Dense(16, activation="relu"),

        Dense(1, activation="linear")

    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=0
    )

    predictions = model.predict(
        X_test_scaled,
        verbose=0
    ).ravel()

    metrics = {

        "MAE_min": float(
            mean_absolute_error(y_test, predictions)
        ),

        "RMSE_min": float(
            np.sqrt(
                mean_squared_error(y_test, predictions)
            )
        ),

        "R2": float(
            r2_score(y_test, predictions)
        )

    }

    # Save trained model and preprocessing objects
    model.save(MODEL_PATH)

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    joblib.dump(
        features,
        FEATURES_PATH
    )

    # Save training metrics
    joblib.dump(
        metrics,
        MODELS / "ann_metrics.joblib"
    )

    return model, scaler, metrics, history


# ============================================================
# 8. PREDICT TRAVEL-TIME MATRIX
# ============================================================

def predict_time_matrix(
    model,
    scaler,
    distance,
    day
):

    n = distance.shape[0]

    origins, destinations = np.meshgrid(
        np.arange(n),
        np.arange(n),
        indexing="ij"
    )

    X = np.column_stack([

        distance.ravel(),

        origins.ravel(),

        destinations.ravel(),

        np.full(n * n, day)

    ])

    X_scaled = scaler.transform(X)

    predictions = model.predict(
        X_scaled,
        verbose=0
    ).reshape(n, n)

    predictions = np.maximum(
        predictions,
        0
    )

    np.fill_diagonal(
        predictions,
        0
    )

    return predictions


# ============================================================
# 9. CALCULATE ROUTE METRICS
# ============================================================

def _route_metrics(
    route,
    dist,
    times,
    orders
):

    travel_time = sum(
        times[a, b]
        for a, b in zip(
            route[:-1],
            route[1:]
        )
    )

    distance_km = sum(
        dist[a, b]
        for a, b in zip(
            route[:-1],
            route[1:]
        )
    )

    service_time = sum(

        float(
            orders.iloc[node - 1][
                "service_time_min"
            ]
        )

        for node in route

        if node != 0

    )

    total_time = travel_time + service_time

    estimated_cost = (

        distance_km * FUEL_COST_PER_KM

        + (total_time / 60) * DRIVER_COST_PER_HOUR

        + max(0, len(route) - 2) * SERVICE_COST_PER_STOP

    )

    return {

        "distance_km": float(distance_km),

        "travel_time_min": float(travel_time),

        "service_time_min": float(service_time),

        "total_time_min": float(total_time),

        "estimated_cost": float(estimated_cost)

    }


# ============================================================
# 10. SINGLE-VEHICLE OR-TOOLS ROUTE OPTIMIZATION
# ============================================================

def solve_vrptw(
    time_matrix,
    distance_matrix,
    orders,
    time_limit_seconds=30
):

    from ortools.constraint_solver import (
        pywrapcp,
        routing_enums_pb2
    )

    time_matrix = np.asarray(
        time_matrix,
        dtype=float
    )

    distance_matrix = np.asarray(
        distance_matrix,
        dtype=float
    )

    n = len(time_matrix)

    if time_matrix.shape != (n, n):

        raise ValueError(
            "Travel-time matrix must be square."
        )

    if distance_matrix.shape != (n, n):

        raise ValueError(
            "Distance matrix must be square."
        )

    if len(orders) != n - 1:

        raise ValueError(
            f"Expected {n - 1} orders, "
            f"but received {len(orders)}."
        )

    if not np.isfinite(time_matrix).all():

        raise ValueError(
            "Travel-time matrix contains invalid values."
        )

    if (time_matrix < 0).any():

        raise ValueError(
            "Travel times cannot be negative."
        )

    # One vehicle and depot node 0
    manager = pywrapcp.RoutingIndexManager(
        n,
        1,
        0
    )

    routing = pywrapcp.RoutingModel(
        manager
    )

    # Travel time + service time
    def time_callback(
        from_index,
        to_index
    ):

        origin = manager.IndexToNode(
            from_index
        )

        destination = manager.IndexToNode(
            to_index
        )

        travel = int(
            round(
                time_matrix[origin, destination]
            )
        )

        service = 0

        if origin != 0:

            service = int(
                round(
                    orders.iloc[origin - 1][
                        "service_time_min"
                    ]
                )
            )

        return max(0, travel) + max(0, service)

    transit_index = routing.RegisterTransitCallback(
        time_callback
    )

    routing.SetArcCostEvaluatorOfAllVehicles(
        transit_index
    )

    # Time dimension
    horizon = PLANNING_HORIZON

    routing.AddDimension(
        transit_index,
        horizon,
        horizon,
        False,
        "Time"
    )

    time_dimension = routing.GetDimensionOrDie(
        "Time"
    )

    # Soft delivery time windows
    for node in range(1, n):

        index = manager.NodeToIndex(node)

        earliest = int(
            orders.iloc[node - 1][
                "earliest_min"
            ]
        )

        latest = int(
            orders.iloc[node - 1][
                "latest_min"
            ]
        )

        # Earliest time remains a hard constraint.
        time_dimension.CumulVar(
            index
        ).SetRange(
            earliest,
            horizon
        )

        # Late delivery is permitted with a penalty.
        time_dimension.SetCumulVarSoftUpperBound(
            index,
            latest,
            LATE_DELIVERY_PENALTY
        )

    time_dimension.CumulVar(
        routing.Start(0)
    ).SetRange(
        0,
        horizon
    )

    time_dimension.CumulVar(
        routing.End(0)
    ).SetRange(
        0,
        horizon
    )

    # Search settings
    search = pywrapcp.DefaultRoutingSearchParameters()

    search.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy
        .PATH_CHEAPEST_ARC
    )

    search.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic
        .GUIDED_LOCAL_SEARCH
    )

    search.time_limit.FromSeconds(
        time_limit_seconds
    )

    solution = routing.SolveWithParameters(
        search
    )

    if solution is None:

        raise RuntimeError(
            "OR-Tools could not find a feasible route. "
            "Check time windows, service times and input data."
        )

    # Extract optimized route
    route = [0]

    index = routing.Start(0)

    while not routing.IsEnd(index):

        index = solution.Value(
            routing.NextVar(index)
        )

        if not routing.IsEnd(index):

            route.append(
                manager.IndexToNode(index)
            )

    route.append(0)

    # Verify that every delivery is visited once
    if len(route) != n + 1:

        raise RuntimeError(
            "Optimized route does not contain all delivery nodes."
        )

    if set(route[1:-1]) != set(range(1, n)):

        raise RuntimeError(
            "Some delivery nodes are missing or duplicated."
        )

    return route


# ============================================================
# 11. GENERATE DELIVERY-WISE SCHEDULE
# ============================================================

def generate_delivery_schedule(
    route,
    predicted_time_matrix,
    orders
):

    current_time = 0.0

    previous_node = 0

    results = []

    for stop_number, node in enumerate(
        route[1:],
        start=1
    ):

        travel_time = float(
            predicted_time_matrix[
                previous_node,
                node
            ]
        )

        current_time += travel_time

        if node != 0:

            order = orders.iloc[node - 1]

            earliest = float(
                order["earliest_min"]
            )

            latest = float(
                order["latest_min"]
            )

            service = float(
                order["service_time_min"]
            )

            arrival_time = current_time

            service_start = max(
                arrival_time,
                earliest
            )

            lateness = max(
                0,
                service_start - latest
            )

            service_end = (
                service_start + service
            )

            results.append({

                "Stop Number": stop_number,

                "Delivery Node": node,

                "Travel Time (min)": round(
                    travel_time, 2
                ),

                "Arrival Time (min)": round(
                    arrival_time, 2
                ),

                "Service Start (min)": round(
                    service_start, 2
                ),

                "Service End (min)": round(
                    service_end, 2
                ),

                "Earliest Allowed (min)": earliest,

                "Latest Allowed (min)": latest,

                "Service Time (min)": service,

                "Lateness (min)": round(
                    lateness, 2
                ),

                "Status": (
                    "Late"
                    if lateness > 0
                    else "On Time"
                )

            })

            current_time = service_end

        previous_node = node

    return pd.DataFrame(results)


# ============================================================
# 12. COMPARE BASELINE AND OPTIMIZED ROUTES
# ============================================================

def compare_routes(
    day,
    raw_dir=RAW
):

    import tensorflow as tf

    # Check trained model
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():

        raise FileNotFoundError(
            "Trained ANN model not found. "
            "Train the ANN first using the notebook "
            "or Streamlit dashboard."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    scaler = joblib.load(
        SCALER_PATH
    )

    # Load selected day's data
    distance, actual_most_likely, orders = load_day(
        day,
        raw_dir
    )

    # ANN travel-time prediction
    predicted = predict_time_matrix(
        model,
        scaler,
        distance,
        day
    )

    n = len(distance)

    # Original numerical delivery sequence
    baseline_route = (
        list(range(n)) + [0]
    )

    # OR-Tools optimized route
    optimized_route = solve_vrptw(
        predicted,
        distance,
        orders
    )

    # Calculate metrics
    baseline_metrics = _route_metrics(
        baseline_route,
        distance,
        predicted,
        orders
    )

    optimized_metrics = _route_metrics(
        optimized_route,
        distance,
        predicted,
        orders
    )

    # Generate delivery-wise schedule
    schedule = generate_delivery_schedule(
        optimized_route,
        predicted,
        orders
    )

    # Delivery validation summary
    total_deliveries = len(schedule)

    on_time = int(
        (schedule["Status"] == "On Time").sum()
    )

    late = int(
        (schedule["Status"] == "Late").sum()
    )

    on_time_percentage = (
        on_time / total_deliveries * 100
        if total_deliveries > 0
        else 0
    )

    return {

        "day": day,

        "baseline_route": baseline_route,

        "optimized_route": optimized_route,

        "baseline": baseline_metrics,

        "optimized": optimized_metrics,

        "predicted_matrix": predicted,

        "actual_most_likely_matrix": actual_most_likely,

        "distance_matrix": distance,

        "orders": orders,

        "schedule": schedule,

        "total_deliveries": total_deliveries,

        "on_time_deliveries": on_time,

        "late_deliveries": late,

        "on_time_percentage": float(
            on_time_percentage
        )

    }
