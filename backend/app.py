import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai import (
    BrainUNetInference,
    analyze_abnormalities,
    generate_medical_review_report,
    generate_visualizations,
    preprocess_mri_image,
    segment_brain_structures,
    validate_brain_mri_image,
)
from ai.brain_detector import BrainMRIDetector
from ai.tumor_classifier import BrainTumorClassifierInference
from config import (
    Config,
    DB_FALLBACK_DIR,
    HDFS_MIRROR_DIR,
    OVERLAY_DIR,
    SAMPLE_MRI_DIR,
    UPLOAD_DIR,
)
from pipeline import (
    HDFSStorageClient,
    KafkaScanEventBus,
    ScanMetadataRepository,
    run_spark_cohort_analytics,
)
from scripts.generate_sample_mris import ensure_sample_mris

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    ensure_sample_mris(SAMPLE_MRI_DIR)

    unet_runner = BrainUNetInference(weights_path=Config.UNET_WEIGHTS_PATH)
    tumor_classifier = BrainTumorClassifierInference(
        weights_path=Config.TUMOR_CLASSIFIER_WEIGHTS_PATH
    )
    brain_detector = BrainMRIDetector(weights_path=Config.BRAIN_DETECTOR_WEIGHTS_PATH)
    hdfs_client = HDFSStorageClient(
        web_url=Config.HDFS_WEB_URL,
        user=Config.HDFS_USER,
        base_path=Config.HDFS_BASE_PATH,
        mirror_dir=HDFS_MIRROR_DIR,
        timeout_sec=Config.HDFS_TIMEOUT_SEC,
    )
    metadata_repo = ScanMetadataRepository(
        mongo_uri=Config.MONGO_URI,
        db_name=Config.MONGO_DB_NAME,
        collection_name=Config.MONGO_COLLECTION,
        fallback_dir=DB_FALLBACK_DIR,
        timeout_ms=Config.MONGO_TIMEOUT_MS,
    )
    kafka_bus = KafkaScanEventBus(
        bootstrap_servers=Config.KAFKA_BOOTSTRAP_SERVERS,
        topic=Config.KAFKA_TOPIC,
        timeout_ms=Config.KAFKA_TIMEOUT_MS,
    )

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "service": "Brain MRI Assistive Analysis API",
                "disclaimer": "Assistive research prototype only — not a diagnostic tool.",
                "services": {
                    "flask_api": {"connected": True, "mode": "Flask 3.0 REST API"},
                    "pytorch_unet": {
                        "connected": True,
                        "mode": "PyTorch UNet2D",
                        "weights_loaded": unet_runner.weights_loaded,
                        "device": str(unet_runner.device),
                    },
                    "tumor_classifier": {
                        "connected": tumor_classifier.weights_loaded,
                        "mode": (
                            "ResNet50 (4-Class Loaded)"
                            if tumor_classifier.weights_loaded
                            else "ResNet50 (Weights Not Found)"
                        ),
                        "weights_loaded": tumor_classifier.weights_loaded,
                    },
                    "brain_detector": {
                        "connected": brain_detector.weights_loaded,
                        "mode": (
                            "ResNet18 Brain Gate (Loaded)"
                            if brain_detector.weights_loaded
                            else "Basic Grayscale Gate"
                        ),
                        "weights_loaded": brain_detector.weights_loaded,
                    },
                    "mongodb": metadata_repo.check_health(),
                    "kafka": kafka_bus.check_health(),
                    "hdfs": hdfs_client.check_health(),
                    "spark": {"connected": True, "mode": f"PySpark ({Config.SPARK_MASTER}) / Cohort Engine"},
                },
            }
        )

    @app.get("/api/samples")
    def list_samples():
        samples = ensure_sample_mris(SAMPLE_MRI_DIR)
        formatted = []
        for s in samples:
            formatted.append(
                {
                    **s,
                    "preview_url": f"/api/samples/{s['sample_id']}/image",
                }
            )
        return jsonify({"samples": formatted})

    @app.get("/api/samples/<sample_id>/image")
    def get_sample_image(sample_id: str):
        samples = ensure_sample_mris(SAMPLE_MRI_DIR)
        for s in samples:
            if s["sample_id"] == sample_id:
                return send_file(s["path"], mimetype="image/png")
        return jsonify({"error": "Sample MRI not found"}), 404

    @app.post("/api/scans/analyze")
    def analyze_scan():
        scan_id = str(uuid.uuid4())[:12]
        sequence = request.form.get("sequence") or (request.json or {}).get("sequence", "T1-Weighted") if request.is_json else request.form.get("sequence", "T1-Weighted")
        plane = request.form.get("plane") or (request.json or {}).get("plane", "Axial") if request.is_json else request.form.get("plane", "Axial")
        age_group = request.form.get("age_group") or (request.json or {}).get("age_group", "Unspecified") if request.is_json else request.form.get("age_group", "Unspecified")

        sample_id = request.form.get("sample_id") or ((request.json or {}).get("sample_id") if request.is_json else None)
        upload_path = None
        filename = None

        if "file" in request.files and request.files["file"].filename:
            file_obj = request.files["file"]
            safe_name = secure_filename(file_obj.filename)
            ext = Path(safe_name).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return jsonify({"error": f"Unsupported file format '{ext}'. Please upload PNG, JPG, BMP, or TIFF."}), 400
            filename = safe_name
            upload_path = UPLOAD_DIR / f"{scan_id}_{safe_name}"
            file_obj.save(upload_path)
        elif sample_id:
            samples = ensure_sample_mris(SAMPLE_MRI_DIR)
            match = next((s for s in samples if s["sample_id"] == sample_id), None)
            if not match:
                return jsonify({"error": f"Sample MRI '{sample_id}' not found"}), 404
            filename = match["filename"]
            sequence = match["sequence"]
            plane = match["plane"]
            age_group = match["age_group"]
            upload_path = UPLOAD_DIR / f"{scan_id}_{filename}"
            upload_path.write_bytes(Path(match["path"]).read_bytes())
        else:
            return jsonify({"error": "Provide an MRI image 'file' or a 'sample_id'."}), 400

        brain_check = brain_detector.check(upload_path)
        if not brain_check["is_brain_mri"]:
            if upload_path and upload_path.exists():
                upload_path.unlink(missing_ok=True)
            kafka_bus.publish(scan_id, "scan.rejected", brain_check["reason"])
            return jsonify(
                {
                    "error": brain_check["reason"],
                    "is_brain_mri": False,
                    "brain_probability": brain_check["brain_probability"],
                    "scan_id": scan_id,
                }
            ), 400

        try:
            validate_brain_mri_image(upload_path, target_size=Config.IMAGE_SIZE)
        except ValueError as val_err:
            if upload_path and upload_path.exists():
                upload_path.unlink(missing_ok=True)
            kafka_bus.publish(scan_id, "scan.rejected", str(val_err))
            return jsonify(
                {
                    "error": str(val_err),
                    "is_brain_mri": False,
                    "brain_probability": 0.0,
                    "scan_id": scan_id,
                }
            ), 400

        # Stage 1: Upload + HDFS storage + Kafka event
        hdfs_result = hdfs_client.store_mri(scan_id, filename, upload_path)
        events = [
            kafka_bus.publish(
                scan_id,
                "scan.uploaded",
                f"MRI '{filename}' stored in {hdfs_result['backend']}",
                {"hdfs_uri": hdfs_result["hdfs_uri"]},
            )
        ]

        try:
            # Stage 2: Preprocessing
            preprocessed = preprocess_mri_image(upload_path, target_size=Config.IMAGE_SIZE)
            events.append(
                kafka_bus.publish(
                    scan_id,
                    "scan.preprocessed",
                    f"Standardized to {preprocessed['telemetry']['standardized_resolution']}, SNR {preprocessed['telemetry']['estimated_snr_db']} dB",
                    preprocessed["telemetry"],
                )
            )

            # Stage 3: U-Net Brain Segmentation
            segmentation = segment_brain_structures(preprocessed, unet_runner, sequence=sequence)
            events.append(
                kafka_bus.publish(
                    scan_id,
                    "scan.segmented",
                    f"Segmented CSF {segmentation['metrics']['csf_ventricles_pct']}%, GM {segmentation['metrics']['gray_matter_pct']}%, WM {segmentation['metrics']['white_matter_pct']}%",
                    segmentation["metrics"],
                )
            )

            # Stage 4: Abnormality Analysis
            abnormality = analyze_abnormalities(preprocessed, segmentation, plane=plane, sequence=sequence)
            events.append(
                kafka_bus.publish(
                    scan_id,
                    "scan.analyzed",
                    abnormality["attention_level"],
                    {
                        "flagged_rois": len(abnormality["findings"]),
                        "asymmetry_index": abnormality["asymmetry_index"],
                    },
                )
            )

            # Stage 5: Visualization Overlays
            image_urls = generate_visualizations(
                scan_id=scan_id,
                preprocessed=preprocessed,
                segmentation=segmentation,
                abnormality=abnormality,
                output_dir=OVERLAY_DIR,
            )
            events.append(
                kafka_bus.publish(
                    scan_id,
                    "scan.visualized",
                    "Generated anatomical segmentation and abnormality attention overlays",
                )
            )

            # Stage 6: Structured Medical-Review Report
            scan_meta = {
                "filename": filename,
                "sequence": sequence,
                "plane": plane,
                "age_group": age_group,
                "sample_id": sample_id,
            }
            tumor_classification = tumor_classifier.predict(upload_path)
            report = generate_medical_review_report(
                scan_id=scan_id,
                metadata=scan_meta,
                preprocessed=preprocessed,
                segmentation=segmentation,
                abnormality=abnormality,
                tumor_classification=tumor_classification,
            )
            report["tumor_classification"] = tumor_classification

            record = {
                "scan_id": scan_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "metadata": scan_meta,
                "hdfs_storage": hdfs_result,
                "preprocessing": preprocessed["telemetry"],
                "model": segmentation["model_metadata"],
                "tumor_classification": tumor_classification,
                "segmentation_metrics": segmentation["metrics"],
                "abnormality_summary": {
                    "asymmetry_index": abnormality["asymmetry_index"],
                    "max_attention_score": abnormality["max_attention_score"],
                    "attention_level": abnormality["attention_level"],
                    "flagged_roi_count": len(abnormality["findings"]),
                    "findings": abnormality["findings"],
                },
                "images": image_urls,
                "report": report,
                "pipeline_events": events,
            }

            db_backend = metadata_repo.save_scan(record)
            final_event = kafka_bus.publish(
                scan_id,
                "scan.report_ready",
                f"Report {report['report_id']} persisted to {db_backend}",
                {"db_backend": db_backend, "review_priority": report["review_priority"]},
            )
            record["pipeline_events"].append(final_event)
            record["metadata_backend"] = db_backend
            metadata_repo.save_scan(record)

            return jsonify(record), 201

        except Exception as exc:
            kafka_bus.publish(scan_id, "scan.failed", str(exc))
            return jsonify({"error": str(exc), "scan_id": scan_id}), 500

    @app.get("/api/scans")
    def list_scans():
        scans = metadata_repo.list_scans()
        return jsonify({"scans": scans})

    @app.get("/api/scans/<scan_id>")
    def get_scan(scan_id: str):
        record = metadata_repo.get_scan(scan_id)
        if not record:
            return jsonify({"error": "Scan record not found"}), 404
        return jsonify(record)

    @app.get("/api/scans/<scan_id>/image/<image_type>")
    def get_scan_image(scan_id: str, image_type: str):
        allowed = {"original", "preprocessed", "segmentation_overlay", "abnormality_heatmap"}
        if image_type not in allowed:
            return jsonify({"error": "Invalid image type"}), 400
        img_path = OVERLAY_DIR / scan_id / f"{image_type}.png"
        if not img_path.exists():
            return jsonify({"error": "Visualization image not found"}), 404
        return send_file(img_path, mimetype="image/png")

    @app.get("/api/events")
    def get_events():
        scan_id = request.args.get("scan_id")
        return jsonify({"events": kafka_bus.recent_events(scan_id=scan_id, limit=50)})

    @app.get("/api/analytics/cohort")
    def cohort_analytics():
        records = metadata_repo.list_scans()
        summary = run_spark_cohort_analytics(
            records,
            spark_master=Config.SPARK_MASTER,
            app_name=Config.SPARK_APP_NAME,
        )
        return jsonify(summary)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
