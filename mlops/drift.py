import pandas as pd
import numpy as np
from scipy.stats import ks_2samp


TRAIN = "data/train.csv"
TEST = "data/test.csv"


NUMERIC_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used"
]


def calculate_psi(expected, actual, bins=10):

    quantiles = np.linspace(
        0,
        1,
        bins + 1
    )

    edges = np.quantile(
        expected,
        quantiles
    )

    edges = np.unique(edges)


    expected_hist, _ = np.histogram(
        expected,
        bins=edges
    )

    actual_hist, _ = np.histogram(
        actual,
        bins=edges
    )


    expected_share = (
        expected_hist /
        len(expected)
    )

    actual_share = (
        actual_hist /
        len(actual)
    )


    expected_share = expected_share + 1e-4
    actual_share = actual_share + 1e-4


    psi = np.sum(
        (actual_share - expected_share)
        *
        np.log(actual_share / expected_share)
    )


    return psi, len(edges)-1



def drift_flag(psi):

    if psi < 0.1:
        return "No drift"

    elif psi < 0.2:
        return "Monitor"

    else:
        return "Significant drift"



def numeric_drift(train, test):

    results=[]


    for col in NUMERIC_COLS:

        ref = train[col].dropna()

        cur = test[col].dropna()


        ks, p = ks_2samp(
            ref,
            cur
        )


        psi,bins = calculate_psi(
            ref.values,
            cur.values
        )


        results.append({

            "feature":col,

            "KS":ks,

            "p_value":p,

            "PSI":psi,

            "bins":bins,

            "status":drift_flag(psi)

        })


    return pd.DataFrame(results)



def weather_drift(train,test):

    train_weather = (
        train["weather"]
        .fillna("missing")
    )

    test_weather = (
        test["weather"]
        .fillna("missing")
    )


    categories=[
        "clear",
        "rain",
        "heavy_rain",
        "missing"
    ]


    ref=[]
    act=[]


    for c in categories:

        ref.append(
            (train_weather==c).mean()
        )

        act.append(
            (test_weather==c).mean()
        )


    ref=np.array(ref)+1e-4
    act=np.array(act)+1e-4


    psi=np.sum(
        (act-ref)
        *
        np.log(act/ref)
    )


    return {

        "feature":"weather",

        "PSI":psi,

        "status":drift_flag(psi)

    }



if __name__=="__main__":

    train=pd.read_csv(TRAIN)

    test=pd.read_csv(
    "data/test_shifted.csv"
	)


    print("\nNumeric Drift")
    print(
        numeric_drift(
            train,
            test
        )
    )


    print("\nWeather Drift")

    print(
        weather_drift(
            train,
            test
        )
    )