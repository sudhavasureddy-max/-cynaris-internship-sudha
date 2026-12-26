
import os
import joblib
import pandas as pd


def test_titanic_preprocessing_pipeline():

    folder = "WEEK02/DAY05-END-TO-END-PREPROCESSING"

    dataset_path = os.path.join(folder, "titanic.csv")
    model_path = os.path.join(folder, "titanic_preprocessor.pkl")
    output_path = os.path.join(folder, "titanic_processed.csv")

    df = pd.read_csv(dataset_path)

    pipeline = joblib.load(model_path)

    X = df.drop(
        columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"]
    )

    transformed = pipeline.transform(X)

    processed_df = pd.read_csv(output_path)

    assert len(transformed) == 891
    assert processed_df.shape == (891, 10)
    assert processed_df.isnull().sum().sum() == 0
    assert os.path.exists(model_path)
    assert os.path.exists(output_path)
