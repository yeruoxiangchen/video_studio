"""The API and both workers can bootstrap one empty MinIO deployment together."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from camcat.config import get_settings
from camcat.services.object_store import ObjectStore


@pytest.mark.integration
@pytest.mark.external
@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_TEST_MINIO"), reason="requires isolated local MinIO")
def test_concurrent_first_start_uses_one_owned_bucket():
    bucket = "plus-startup-" + uuid4().hex
    config = get_settings().model_copy(
        update={
            "object_store_endpoint": os.environ["VIDEOSTUDIO_TEST_MINIO"],
            "object_store_bucket": bucket,
        }
    )
    store = ObjectStore(config)
    gate = Barrier(6)

    def bootstrap():
        gate.wait(timeout=10)
        store.ensure_bucket()

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(bootstrap) for _ in range(6)]
            for future in futures:
                future.result()
        rules = store._client.get_bucket_lifecycle_configuration(Bucket=bucket)["Rules"]
        assert [row["ID"] for row in rules] == ["expire-transient-user-media"]
    finally:
        store._client.delete_bucket(Bucket=bucket)
