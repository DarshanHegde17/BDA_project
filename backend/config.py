import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("BDA_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
OVERLAY_DIR = DATA_DIR / "overlays"
SAMPLE_MRI_DIR = DATA_DIR / "sample_mris"
HDFS_MIRROR_DIR = DATA_DIR / "hdfs_mirror"
DB_FALLBACK_DIR = DATA_DIR / "db_fallback"
MODELS_DIR = BASE_DIR / "models"

for directory in [
    DATA_DIR,
    UPLOAD_DIR,
    OVERLAY_DIR,
    SAMPLE_MRI_DIR,
    HDFS_MIRROR_DIR,
    DB_FALLBACK_DIR,
    MODELS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


class Config:
    HOST = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT = int(os.getenv("FLASK_PORT", "5000"))
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    # AI Model configuration
    UNET_WEIGHTS_PATH = Path(os.getenv("UNET_WEIGHTS_PATH", MODELS_DIR / "unet_brain.pt"))
    TUMOR_CLASSIFIER_WEIGHTS_PATH = Path(
        os.getenv("TUMOR_CLASSIFIER_WEIGHTS_PATH", MODELS_DIR / "brain_tumor_resnet50.pt")
    )
    BRAIN_DETECTOR_WEIGHTS_PATH = Path(
        os.getenv("BRAIN_DETECTOR_WEIGHTS_PATH", MODELS_DIR / "brain_detector.pt")
    )
    IMAGE_SIZE = int(os.getenv("MRI_IMAGE_SIZE", "256"))

    # MongoDB configuration
    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "brain_mri_bda")
    MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "mri_scans")
    MONGO_TIMEOUT_MS = int(os.getenv("MONGO_TIMEOUT_MS", "1200"))

    # Apache Kafka configuration
    KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "mri-scan-events")
    KAFKA_TIMEOUT_MS = int(os.getenv("KAFKA_TIMEOUT_MS", "1200"))

    # Hadoop HDFS WebHDFS configuration
    HDFS_WEB_URL = os.getenv("HDFS_WEB_URL", "http://localhost:9870")
    HDFS_USER = os.getenv("HDFS_USER", "root")
    HDFS_BASE_PATH = os.getenv("HDFS_BASE_PATH", "/brain_mri_datasets")
    HDFS_TIMEOUT_SEC = float(os.getenv("HDFS_TIMEOUT_SEC", "1.5"))

    # Apache Spark configuration
    SPARK_MASTER = os.getenv("SPARK_MASTER", "local[2]")
    SPARK_APP_NAME = os.getenv("SPARK_APP_NAME", "BrainMRI-BDA-CohortAnalytics")
