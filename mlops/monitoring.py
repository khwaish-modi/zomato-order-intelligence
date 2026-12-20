import numpy as np


class Metrics:

    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flags = []
        self.latencies = []


    def record_prediction(self, latency_ms, flagged=None):

        self.total_predictions += 1

        self.latencies.append(latency_ms)

        if flagged is not None:
            self.cancel_flags.append(flagged)

            # keep only last 100
            self.cancel_flags = self.cancel_flags[-100:]


    def record_error(self):

        self.total_errors += 1


    def report(self):

        return {
            "total_predictions": self.total_predictions,

            "total_errors": self.total_errors,

            "cancel_flag_share_last_100":
                np.mean(self.cancel_flags)
                if self.cancel_flags
                else 0,

            "P50_latency_ms":
                np.percentile(self.latencies, 50)
                if self.latencies else 0,

            "P95_latency_ms":
                np.percentile(self.latencies, 95)
                if self.latencies else 0,

            "P99_latency_ms":
                np.percentile(self.latencies, 99)
                if self.latencies else 0
        }


metrics = Metrics()