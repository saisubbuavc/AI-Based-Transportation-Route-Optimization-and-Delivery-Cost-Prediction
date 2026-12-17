# AI-Based Transportation Route Optimization and Delivery Cost Prediction

## 1. Project Overview

The **AI-Based Transportation Route Optimization and Delivery Cost Prediction System** is a machine learning and optimization project designed to improve last-mile delivery planning.

The project uses an Artificial Neural Network (ANN) as an experimental travel-time prediction model and Google OR-Tools to optimize delivery routes. A Streamlit dashboard provides an interactive interface for selecting delivery days, comparing routes, analyzing delivery costs, and viewing delivery schedules.

The current implementation considers **one delivery vehicle** that starts from a central depot, visits the required delivery locations, and returns to the depot.

> **Important:** The original dataset already contains pairwise travel-time matrices. Therefore, ANN is not required to optimize routes when the original matrix is available. This project uses direct-matrix optimization as a baseline and ANN-based optimization as an additional prediction experiment.

## 2. Project Objectives

- Analyze real-world last-mile delivery data.
- Process distance matrices, travel-time matrices, and delivery details.
- Develop an ANN regression model for pairwise travel-time prediction.
- Use OR-Tools to solve the Vehicle Routing Problem with Time Windows (VRPTW).
- Optimize delivery sequences while considering service times and delivery time windows.
- Estimate delivery costs based on distance and delivery duration.
- Compare baseline and optimized routes.
- Develop an interactive Streamlit dashboard.
- Generate downloadable delivery schedules and reports.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas, NumPy | Data preprocessing and manipulation |
| Scikit-learn | Feature scaling and model evaluation |
| TensorFlow / Keras | ANN model development |
| Google OR-Tools | Route optimization |
| Streamlit | Dashboard development |
| Plotly | Interactive visualizations |
| OpenPyXL | Excel file processing |
| Joblib | Saving and loading model preprocessing objects |

## 4. Dataset Description

The project uses the publicly available dataset:

**Delivering Data: A Real-World Dataset for Last-Mile Delivery Optimization**

- Dataset: https://zenodo.org/records/15310106
- Research paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12206052/
- GitHub repository: https://github.com/annavrani/Delivering-Data

The dataset represents pharmaceutical last-mile delivery operations and contains nine daily delivery instances, with approximately 60–85 delivery requests per day.

### Dataset contents

Each delivery day contains:

- Distance matrix – pairwise distances between locations in kilometres.
- Most-likely travel-time matrix – expected travel times in minutes.
- Optimistic travel-time matrix – best-case travel times.
- Pessimistic travel-time matrix – worst-case travel times.
- Orders information – shipment attributes, service times, and delivery time windows.

The exact delivery addresses are anonymized and are not publicly provided.

### Matrix interpretation

- Rows represent origin locations.
- Columns represent destination locations.
- Each cell represents the travel time or distance between two locations.
- Node 0 represents the depot in this project.
- Remaining nodes represent delivery locations.

## 5. Project Workflow

### A. Direct-matrix optimization

The existing most-likely travel-time matrix is passed directly to OR-Tools along with delivery service times and time windows.

**Workflow:**

Original travel-time matrix → OR-Tools → Optimized delivery route → Cost and schedule analysis.

### B. ANN-based optimization experiment

The ANN learns relationships between the input features and historical travel times.

**Input features:**
- Distance between locations.
- Origin node.
- Destination node.
- Delivery day.

**Target variable:** Travel time in minutes.

The trained ANN predicts travel times for origin-destination pairs. These predictions are assembled into a travel-time matrix and passed to OR-Tools.

**Workflow:**

Historical dataset → Data preprocessing → ANN training → Predicted travel-time matrix → OR-Tools → Optimized route.

The two approaches can be compared to understand whether ANN predictions provide useful results for unseen delivery scenarios.

## 6. ANN Architecture

The project uses a feed-forward Artificial Neural Network for regression.

| Layer | Configuration |
|---|---|
| Input layer | 4 input features |
| Hidden layer 1 | 64 neurons, ReLU |
| Dropout | 0.2 |
| Hidden layer 2 | 32 neurons, ReLU |
| Hidden layer 3 | 16 neurons, ReLU |
| Output layer | 1 neuron, Linear activation |

A StandardScaler is used to scale the input features.

### Recorded ANN evaluation results

One training run produced the following results:

| Metric | Score |
|---|---:|
| MAE | 3.14 minutes |
| RMSE | 4.19 minutes |
| R² | 0.7762 (77.62%) |

These scores represent one evaluation run. Performance should also be checked using a complete delivery day that was not included in training.

## 7. Route Optimization Using OR-Tools

Google OR-Tools is used to solve the Vehicle Routing Problem with Time Windows (VRPTW).

The optimization considers:

- Travel time between locations.
- Distance between locations.
- Delivery service time.
- Earliest delivery time.
- Latest delivery time.
- Depot location.
- One delivery vehicle.

The current solver uses soft upper time-window constraints, allowing late deliveries with penalties rather than making the entire problem infeasible.

OR-Tools searches for an efficient delivery sequence based on the supplied data and optimization objective. It is an optimization algorithm, not a machine learning prediction model.

## 8. Delivery Cost Prediction

The project estimates delivery costs using configurable assumptions.

| Cost component | Assumed value |
|---|---:|
| Fuel cost per kilometre | 8.0 |
| Driver cost per hour | 120.0 |
| Service cost per stop | 0.0 |

The estimated delivery cost is calculated using route distance, delivery duration, and the number of stops according to the cost formula implemented in `src/pipeline.py`.

These are illustrative project assumptions, not actual company operating costs.

## 9. Streamlit Dashboard Features

The dashboard provides:

- Delivery-day selection.
- ANN training and retraining.
- Route optimization.
- Baseline versus optimized route comparison.
- Route distance and travel-time analysis.
- Delivery cost comparison.
- Delivery schedule visualization.
- On-time and late delivery statistics.
- Downloadable CSV reports.

## 10. Project Folder Structure

```text
transport_route_optimization/
│
├── app.py
├── download_data.py
├── requirements.txt
├── README.md
│
├── data/
│   └── raw/
│       ├── distance_matrix_1.xlsx
│       ├── time_matrix_mostlikely_1.xlsx
│       ├── time_matrix_optimistic_1.xlsx
│       ├── time_matrix_pessimistic_1.xlsx
│       └── orders.xlsx
│
├── models/
│   ├── travel_time_ann.keras
│   ├── feature_scaler.joblib
│   └── feature_columns.joblib
│
├── notebooks/
│   └── route_optimization_ann.ipynb
│
├── outputs/
│
└── src/
    └── pipeline.py
```

### Main files

- `app.py` – Streamlit application.
- `pipeline.py` – data processing, ANN training, prediction, optimization, and cost calculations.
- `route_optimization_ann.ipynb` – notebook for experimentation and analysis.
- `download_data.py` – dataset download and extraction helper, if configured.
- `requirements.txt` – required Python libraries.
- `data/raw/` – source dataset files.
- `models/` – trained ANN model and saved preprocessing objects.
- `outputs/` – generated reports and schedules.

## 11. Installation and Execution

### Step 1: Clone or open the project

```bash
cd transport_route_optimization
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Download the dataset

Download the dataset from:

https://zenodo.org/records/15310106

Extract the required Excel files into the `data/raw/` directory.

Ensure that the distance matrix, travel-time matrix, and orders worksheet correspond to the same delivery day and node ordering.

### Step 5: Run the Streamlit application

From the project root:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the dashboard.

## 12. Model and Route Evaluation

The ANN model is evaluated using:

- **MAE:** Mean Absolute Error.
- **RMSE:** Root Mean Squared Error.
- **R²:** Coefficient of Determination.

The optimized routes are evaluated using:

- Total travel distance.
- Total travel time.
- Estimated delivery cost.
- Number of on-time deliveries.
- Number of late deliveries.
- On-time delivery percentage.

For a fair experiment, compare:

1. Original most-likely travel-time matrix + OR-Tools.
2. ANN-predicted travel-time matrix + OR-Tools.

When evaluating an ANN-based route, calculate its actual performance using the original held-out travel-time matrix, not just the ANN predictions.

## 13. Limitations

- The current project supports one delivery vehicle.
- Exact delivery addresses and GPS coordinates are not available.
- Street-level route visualization is not supported.
- ANN does not directly model live traffic, weather, or road conditions.
- Node IDs are identifiers, not geographic coordinates.
- The original dataset already provides pairwise travel-time matrices, so ANN is an additional experimental component.
- Delivery cost values are assumptions and should be adjusted for actual operating conditions.
- Soft time-window constraints can result in late deliveries.

## 14. Future Enhancements

- Extend the system to multiple vehicles.
- Add vehicle capacity constraints.
- Compare optimistic, most-likely, and pessimistic traffic scenarios.
- Improve ANN predictions using additional traffic and road-related features if available.
- Evaluate the model on unseen delivery days.
- Add GPS coordinates and interactive maps if location data becomes available.
- Add more detailed cost and delay analysis.
- Generate consolidated PDF and Excel reports.

## 15. References

1. Vrani, A., Apostolidis, S. D., Kapoutsis, A. Ch., and Kosmatopoulos, E. (2025). *Delivering data: A real-world dataset for last-mile delivery optimization*. Data in Brief, 61, 111762. https://pmc.ncbi.nlm.nih.gov/articles/PMC12206052/
2. Dataset: https://zenodo.org/records/15310106
3. Dataset processing repository: https://github.com/annavrani/Delivering-Data
4. Google OR-Tools: https://developers.google.com/optimization

---

**Project:** AI-Based Transportation Route Optimization and Delivery Cost Prediction System

**Author:** A V SAI SUBRAMANYAM.
