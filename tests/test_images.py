import asyncio
import io
import pytest
from unittest.mock import patch
from httpx import AsyncClient
from PIL import Image

from app.models.protected_image import ProtectedImage


@pytest.mark.asyncio
async def test_upload_image_creates_record(client: AsyncClient, test_token: str, tmp_path):
    """Test that uploading creates a DB row and spawns the background task."""
    
    # We mock the heavy protection pipeline so the test runs instantly.
    # The actual protection engine math is tested in test_engine.py
    with patch("app.routes.images.settings.storage_dir", str(tmp_path)), \
         patch("app.protection.engine.protect_image_pipeline") as mock_pipeline:
         
        mock_pipeline.return_value = ("dummy_out.png", {"protection_meta": {}, "evaluation_metrics": {"global_ssim": 0.95, "psnr_db": 30.0, "avg_y_npr_percent": 150.0}})
        
        # Create dummy image
        img_byte_arr = io.BytesIO()
        Image.new('RGB', (100, 100), color='red').save(img_byte_arr, format='JPEG')# type:ignore
        img_byte_arr.seek(0)
        
        response = await client.post(
            "/api/images/protect",
            headers={"Authorization": f"Bearer {test_token}"},
            files={"files": ("test.jpg", img_byte_arr, "image/jpeg")},
            data={"protection_strength": 0.5}
        )
        
        assert response.status_code == 202
        data = response.json()
        assert len(data) == 1
        assert data[0]["status"] == "pending"
        
        image_id = data[0]["id"]
        
        # Let the background task run via executor
        await asyncio.sleep(0.1)
        
        # Check if DB was updated by the background task
        status_res = await client.get(f"/api/images/status/{image_id}", headers={"Authorization": f"Bearer {test_token}"})
        assert status_res.status_code == 200
        assert status_res.json()["status"] in ["pending", "processing", "completed"]


@pytest.mark.asyncio
async def test_list_images(client: AsyncClient, test_token: str, db, test_user):
    img = ProtectedImage(
        user_id=test_user.id, 
        original_filename="test.jpg", 
        original_path="/dummy/test.jpg", 
        status="completed"
    )
    db.add(img)
    await db.commit()
    
    res = await client.get("/api/images/list", headers={"Authorization": f"Bearer {test_token}"})
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 1
    assert data["images"][0]["original_filename"] == "test.jpg"


@pytest.mark.asyncio
async def test_failed_protection_purges_original_file(client: AsyncClient, db, test_token: str, tmp_path):
    """Ensure original unperturbed upload is unlinked even when protection fails."""
    class _SessionCtx:
        async def __aenter__(self):
            return db

        async def __aexit__(self, *args):
            pass

    with patch("app.routes.images.settings.storage_dir", str(tmp_path)), \
         patch("app.database.async_session", lambda: _SessionCtx()), \
         patch("app.protection.engine.protect_image_pipeline", side_effect=RuntimeError("Simulated engine failure")):
        img_byte_arr = io.BytesIO()
        Image.new("RGB", (100, 100), color="blue").save(img_byte_arr, format="JPEG")  # type: ignore
        img_byte_arr.seek(0)

        res = await client.post(
            "/api/images/protect",
            headers={"Authorization": f"Bearer {test_token}"},
            files={"files": ("private_portrait.jpg", img_byte_arr, "image/jpeg")},
        )
        assert res.status_code == 202
        image_id = res.json()[0]["id"]

        await asyncio.sleep(0.15)

        status_res = await client.get(
            f"/api/images/status/{image_id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "failed"

        # Original uploaded file must NOT remain on disk
        remaining_originals = list(tmp_path.rglob("*_original.*"))
        assert remaining_originals == []


@pytest.mark.asyncio
async def test_oversized_and_partial_batch_upload_unlinks_originals_and_restores_queue(
    client: AsyncClient, test_token: str, tmp_path
):
    """Rejecting >4096px upload or failing mid-batch must unlink all saved originals and restore queue depth."""
    import app.routes.images as img_routes

    async with img_routes._queue_lock:
        img_routes._pending_jobs_count = 0

    big_buf = io.BytesIO()
    Image.new("RGB", (4100, 4100), color="red").save(big_buf, format="PNG")
    big_bytes = big_buf.getvalue()

    small_buf = io.BytesIO()
    Image.new("RGB", (100, 100), color="green").save(small_buf, format="JPEG")
    small_bytes = small_buf.getvalue()

    with patch("app.routes.images.settings.storage_dir", str(tmp_path)):
        # 1. Single oversized upload
        res1 = await client.post(
            "/api/images/protect",
            headers={"Authorization": f"Bearer {test_token}"},
            files=[("files", ("too_big.png", big_bytes, "image/png"))],
        )
        assert res1.status_code == 400
        assert "exceed maximum allowed resolution" in res1.json()["detail"]
        assert list(tmp_path.rglob("*_original.*")) == []
        assert img_routes._pending_jobs_count == 0

        # 2. Mixed batch where second file exceeds limit
        res2 = await client.post(
            "/api/images/protect",
            headers={"Authorization": f"Bearer {test_token}"},
            files=[
                ("files", ("first_valid.jpg", small_bytes, "image/jpeg")),
                ("files", ("second_big.png", big_bytes, "image/png")),
            ],
        )
        assert res2.status_code == 400
        assert list(tmp_path.rglob("*_original.*")) == []
        assert img_routes._pending_jobs_count == 0


@pytest.mark.asyncio
async def test_idempotent_pending_submission_does_not_spawn_duplicate_task(
    client: AsyncClient, test_token: str, tmp_path
):
    """Submitting an identical file while still pending returns the existing record without launching a second worker."""
    import app.routes.images as img_routes

    async with img_routes._queue_lock:
        img_routes._pending_jobs_count = 0

    img_buf = io.BytesIO()
    Image.new("RGB", (100, 100), color="purple").save(img_buf, format="JPEG")
    img_bytes = img_buf.getvalue()

    launched_ids: list[str] = []

    async def fake_run_task(*, image_id, **kwargs):
        launched_ids.append(str(image_id))

    with patch("app.routes.images.settings.storage_dir", str(tmp_path)), \
         patch("app.routes.images._run_protection_task", side_effect=fake_run_task):
        # Hold semaphore so task remains in 'pending' state across both submissions
        async with img_routes._protection_semaphore:
            res1 = await client.post(
                "/api/images/protect",
                headers={"Authorization": f"Bearer {test_token}"},
                files={"files": ("dup_test.jpg", img_bytes, "image/jpeg")},
            )
            assert res1.status_code == 202
            first_id = res1.json()[0]["id"]
            assert img_routes._pending_jobs_count == 1

            res2 = await client.post(
                "/api/images/protect",
                headers={"Authorization": f"Bearer {test_token}"},
                files={"files": ("dup_test.jpg", img_bytes, "image/jpeg")},
            )
            assert res2.status_code == 202
            assert res2.json()[0]["id"] == first_id
            assert img_routes._pending_jobs_count == 1

            await asyncio.sleep(0.05)

        assert launched_ids == [first_id]
        # Clean up pending counter and temp original
        async with img_routes._queue_lock:
            img_routes._pending_jobs_count = 0
        for p in tmp_path.rglob("*_original.*"):
            p.unlink(missing_ok=True)
