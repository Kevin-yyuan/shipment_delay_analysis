# Predictive Shipment Delay Analysis

This project aims to predict whether a shipment will be delayed based on historical shipment data. The analysis is performed in a Jupyter Notebook (`Shipment_Analysis.ipynb`) and the prediction logic is exposed via a FastAPI application.

## Business Value

- **Proactive Customer Service**: Notify customers of potential delays in advance.
- **Improved Resource Planning**: Allocate resources more effectively to mitigate predicted delays.
- **Performance Tracking**: Identify carriers, routes, or warehouses that consistently contribute to delays.

## Files

- `generate_dataset.py`: A Python script to generate the initial sample datasets (`shipment_data.csv` and `upcoming_shipments.csv`).
- `shipment_data.csv`: The historical shipment data.
- `upcoming_shipments.csv`: A dataset of upcoming shipments to be used for prediction.
- `Shipment_Analysis.ipynb`: A Jupyter Notebook containing the complete analysis, from data preparation to prediction and visualization.
- `src/train.py`: A script to train the machine learning models.
- `src/predict.py`: A script that contains the prediction logic.
- `src/main.py`: A FastAPI application that exposes the prediction logic via a web API.
- `src/app.py`: A Streamlit web application that provides a UI for the API.
- `models/`: A directory where the trained models are stored.
- `requirements.txt`: A file listing the Python dependencies for this project.
- `.gitignore`: A file specifying which files and directories to ignore in version control.
- `Dockerfile`: A file to containerize the FastAPI application.

## How to Run

1.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

2.  **Generate the datasets:**

    ```bash
    python generate_dataset.py
    ```

3.  **Train the models:**

    ```bash
    python src/train.py
    ```

4.  **Run the API and UI:**

    In one terminal, run the API:
    ```bash
    uvicorn src.main:app --reload
    ```

    In another terminal, run the UI:
    ```bash
    streamlit run src/app.py
    ```

## Containerization (Optional)

This project includes a `Dockerfile` to containerize the FastAPI application.

1.  **Build the Docker image:**

    ```bash
    docker build -t shipment-delay-api .
    ```

2.  **Run the Docker container:**

    ```bash
    docker run -p 8000:8000 shipment-delay-api
    ```

Once the container is running, the API will be accessible at [http://localhost:8000](http://localhost:8000).