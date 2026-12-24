import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app import create_app


def main():
    app = create_app()
    client = app.test_client()

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200, f"Health check failed: {health_resp.data}"
    health_data = health_resp.get_json()
    print("HEALTH:", health_data["status"], "| U-Net weights loaded:", health_data["services"]["pytorch_unet"]["weights_loaded"])
    classifier_available = health_data["services"]["tumor_classifier"]["weights_loaded"]

    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    samples = samples_resp.get_json()["samples"]
    assert len(samples) == 3, f"Expected 3 samples, got {len(samples)}"

    for sample in samples:
        res = client.post(
            "/api/scans/analyze",
            json={"sample_id": sample["sample_id"]},
        )
        assert res.status_code == 201, f"Analyze failed for {sample['sample_id']}: {res.data}"
        body = res.get_json()
        assert isinstance(body.get("tumor_classification"), dict)
        assert body["tumor_classification"]["available"] == classifier_available
        print(
            f"SAMPLE {sample['sample_id']}:",
            f"CSF={body['segmentation_metrics']['csf_ventricles_pct']}%",
            f"GM={body['segmentation_metrics']['gray_matter_pct']}%",
            f"WM={body['segmentation_metrics']['white_matter_pct']}%",
            f"ROIs={body['abnormality_summary']['flagged_roi_count']}",
            f"Priority={body['report']['review_priority']}",
        )
        for img_key in ["original", "preprocessed", "segmentation_overlay", "abnormality_heatmap"]:
            img_resp = client.get(body["images"][img_key])
            assert img_resp.status_code == 200, f"Missing image {img_key}"

    cohort_resp = client.get("/api/analytics/cohort")
    assert cohort_resp.status_code == 200
    cohort = cohort_resp.get_json()
    print("COHORT:", cohort["engine"], "| Total scans:", cohort["total_scans_processed"])

    events_resp = client.get("/api/events")
    assert events_resp.status_code == 200
    print("EVENTS count:", len(events_resp.get_json()["events"]))
    print("ALL BACKEND VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
