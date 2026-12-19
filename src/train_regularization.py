import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error

from eta_pipeline import create_eta_pipeline


train = pd.read_csv("data/train.csv")

freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


drop_cols = [
    "delivery_time_min",
    "order_id",
    "cancelled",
    "refund_issued"
]


X = train.drop(columns=drop_cols)
y = train["delivery_time_min"]


cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=10000),
    "ElasticNet": ElasticNet(max_iter=10000)
}


alphas = np.logspace(
    -4,
    2,
    8
)


results = []


for name, model in models.items():

    pipeline = Pipeline([
        (
            "features",
            create_eta_pipeline(freq_counts)
            .named_steps["features"]
        ),
        (
            "preprocessor",
            create_eta_pipeline(freq_counts)
            .named_steps["preprocessor"]
        ),
        (
            "model",
            model
        )
    ])


    params = {
        "model__alpha": alphas
    }


    if name == "ElasticNet":
        params["model__l1_ratio"] = [
            0.2,
            0.5,
            0.8
        ]


    search = GridSearchCV(
        pipeline,
        params,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )


    search.fit(
        X,
        y
    )


    results.append(
        {
            "model": name,
            "best_params": search.best_params_,
            "cv_rmse": -search.best_score_
        }
    )


    print("\n", name)
    print("Best params:", search.best_params_)
    print("CV RMSE:", -search.best_score_)



pd.DataFrame(results).to_csv(
    "reports/regularization_results.csv",
    index=False
)


# Lasso feature elimination

lasso_search = GridSearchCV(
    Pipeline([
        (
            "features",
            create_eta_pipeline(freq_counts)
            .named_steps["features"]
        ),
        (
            "preprocessor",
            create_eta_pipeline(freq_counts)
            .named_steps["preprocessor"]
        ),
        (
            "model",
            Lasso(max_iter=10000)
        )
    ]),
    {
        "model__alpha": alphas
    },
    cv=cv,
    scoring="neg_root_mean_squared_error"
)


lasso_search.fit(
    X,
    y
)


lasso_model = (
    lasso_search
    .best_estimator_
)


feature_names = (
    lasso_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)


coefficients = pd.DataFrame(
    {
        "feature": feature_names,
        "coefficient":
            lasso_model.named_steps["model"].coef_
    }
)


zero_features = coefficients[
    coefficients["coefficient"] == 0
]


print("\nLasso zero coefficients:")
print(len(zero_features))

print(zero_features)


zero_features.to_csv(
    "reports/lasso_zero_features.csv",
    index=False
)