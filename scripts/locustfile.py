"""Run Locust against an API with an appropriately sized benchmark policy."""

import os

from locust import HttpUser, constant, task


class ModerationUser(HttpUser):
    wait_time = constant(0.01)

    @task
    def text(self):
        headers = {"X-API-Key": os.environ.get("BENCHMARK_API_KEY", "")}
        self.client.post("/v1/moderate/text", headers=headers,
                         json={"text": "Congratulations on finishing the project. See you tomorrow."})
