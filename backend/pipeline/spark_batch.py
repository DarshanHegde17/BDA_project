from collections import defaultdict
from typing import Dict, List


def _python_fallback_cohort_analytics(records: List[Dict]) -> Dict:
    age_buckets = defaultdict(list)
    seq_buckets = defaultdict(list)

    for rec in records:
        meta = rec.get("metadata", {})
        seg = rec.get("segmentation_metrics", {})
        abn = rec.get("abnormality_summary", {})
        age_group = meta.get("age_group", "Unspecified")
        seq = meta.get("sequence", "T1-Weighted")

        entry = {
            "csf_pct": float(seg.get("csf_ventricles_pct", 0.0)),
            "parenchyma_pct": float(seg.get("parenchyma_pct", 0.0)),
            "asymmetry": float(abn.get("asymmetry_index", 0.0)),
            "flagged": 1 if abn.get("flagged_roi_count", 0) > 0 else 0,
        }
        age_buckets[age_group].append(entry)
        seq_buckets[seq].append(entry)

    by_age_group = []
    for age_group, items in age_buckets.items():
        n = len(items)
        by_age_group.append(
            {
                "age_group": age_group,
                "scan_count": n,
                "avg_csf_ventricles_pct": round(sum(i["csf_pct"] for i in items) / n, 2),
                "avg_parenchyma_pct": round(sum(i["parenchyma_pct"] for i in items) / n, 2),
                "avg_asymmetry_index": round(sum(i["asymmetry"] for i in items) / n, 4),
                "flagged_scan_count": sum(i["flagged"] for i in items),
            }
        )

    by_sequence = []
    for seq, items in seq_buckets.items():
        n = len(items)
        by_sequence.append(
            {
                "sequence": seq,
                "scan_count": n,
                "avg_csf_ventricles_pct": round(sum(i["csf_pct"] for i in items) / n, 2),
                "flagged_scan_count": sum(i["flagged"] for i in items),
            }
        )

    total = len(records)
    flagged_total = sum(1 for r in records if r.get("abnormality_summary", {}).get("flagged_roi_count", 0) > 0)
    return {
        "engine": "Python NumPy Fallback (PySpark compatible schema)",
        "total_scans_processed": total,
        "flagged_scans_total": flagged_total,
        "by_age_group": sorted(by_age_group, key=lambda x: x["age_group"]),
        "by_sequence": sorted(by_sequence, key=lambda x: x["sequence"]),
    }


def run_spark_cohort_analytics(records: List[Dict], spark_master: str = "local[*]", app_name: str = "BrainMRI-BDA") -> Dict:
    """
    Aggregate large MRI dataset trends (e.g., aging-related brain & CSF volume shifts)
    using Apache Spark DataFrames when PySpark is available, falling back cleanly otherwise.
    """
    if not records:
        return {
            "engine": "No scans yet",
            "total_scans_processed": 0,
            "flagged_scans_total": 0,
            "by_age_group": [],
            "by_sequence": [],
        }

    try:
        import os
        import sys
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F

        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

        spark = (
            SparkSession.builder.master(spark_master)
            .appName(app_name)
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.default.parallelism", "2")
            .config("spark.python.worker.reuse", "true")
            .config("spark.pyspark.python", sys.executable)
            .config("spark.pyspark.driver.python", sys.executable)
            .getOrCreate()
        )
        rows = []
        for rec in records:
            meta = rec.get("metadata", {})
            seg = rec.get("segmentation_metrics", {})
            abn = rec.get("abnormality_summary", {})
            rows.append(
                {
                    "scan_id": rec.get("scan_id", ""),
                    "age_group": str(meta.get("age_group", "Unspecified")),
                    "sequence": str(meta.get("sequence", "T1-Weighted")),
                    "csf_pct": float(seg.get("csf_ventricles_pct", 0.0)),
                    "parenchyma_pct": float(seg.get("parenchyma_pct", 0.0)),
                    "asymmetry": float(abn.get("asymmetry_index", 0.0)),
                    "flagged": 1 if abn.get("flagged_roi_count", 0) > 0 else 0,
                }
            )

        df = spark.createDataFrame(rows).coalesce(1).cache()
        age_df = (
            df.groupBy("age_group")
            .agg(
                F.count("*").alias("scan_count"),
                F.round(F.avg("csf_pct"), 2).alias("avg_csf_ventricles_pct"),
                F.round(F.avg("parenchyma_pct"), 2).alias("avg_parenchyma_pct"),
                F.round(F.avg("asymmetry"), 4).alias("avg_asymmetry_index"),
                F.sum("flagged").alias("flagged_scan_count"),
            )
            .orderBy("age_group")
        )
        seq_df = (
            df.groupBy("sequence")
            .agg(
                F.count("*").alias("scan_count"),
                F.round(F.avg("csf_pct"), 2).alias("avg_csf_ventricles_pct"),
                F.sum("flagged").alias("flagged_scan_count"),
            )
            .orderBy("sequence")
        )

        by_age = [row.asDict() for row in age_df.collect()]
        by_seq = [row.asDict() for row in seq_df.collect()]
        flagged_total = int(df.agg(F.sum("flagged")).collect()[0][0] or 0)

        return {
            "engine": f"Apache Spark ({spark.version})",
            "total_scans_processed": len(rows),
            "flagged_scans_total": flagged_total,
            "by_age_group": by_age,
            "by_sequence": by_seq,
        }
    except Exception:
        return _python_fallback_cohort_analytics(records)
