import json
from pathlib import Path
from typing import Dict, List, Optional

from pymongo import MongoClient


class ScanMetadataRepository:
    """Stores patient-independent MRI scan metadata & analysis results in MongoDB with JSON fallback."""

    def __init__(self, mongo_uri: str, db_name: str, collection_name: str, fallback_dir: Path, timeout_ms: int = 1200):
        self.mongo_uri = mongo_uri
        self.db_name = db_name
        self.collection_name = collection_name
        self.timeout_ms = timeout_ms
        self.fallback_file = Path(fallback_dir) / "scans.json"
        self.fallback_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.fallback_file.exists():
            self.fallback_file.write_text("[]", encoding="utf-8")

        self._client: Optional[MongoClient] = None

    def _get_collection(self):
        try:
            if self._client is None:
                self._client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=self.timeout_ms)
            self._client.admin.command("ping")
            return self._client[self.db_name][self.collection_name]
        except Exception:
            return None

    def check_health(self) -> Dict:
        col = self._get_collection()
        if col is not None:
            return {"connected": True, "mode": "MongoDB", "database": self.db_name}
        return {"connected": False, "mode": "Local JSON Store Fallback", "path": str(self.fallback_file)}

    def _read_fallback(self) -> List[Dict]:
        try:
            return json.loads(self.fallback_file.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _write_fallback(self, records: List[Dict]) -> None:
        self.fallback_file.write_text(json.dumps(records, indent=2), encoding="utf-8")

    def save_scan(self, record: Dict) -> str:
        # Always mirror to local fallback for resilience
        records = [r for r in self._read_fallback() if r.get("scan_id") != record.get("scan_id")]
        records.insert(0, record)
        self._write_fallback(records)

        col = self._get_collection()
        if col is not None:
            doc = dict(record)
            doc["_id"] = record["scan_id"]
            col.replace_one({"_id": doc["_id"]}, doc, upsert=True)
            return "mongodb"
        return "local_json_fallback"

    def list_scans(self) -> List[Dict]:
        col = self._get_collection()
        if col is not None:
            docs = list(col.find({}, {"_id": 0}).sort("created_at", -1))
            if docs:
                return docs
        return self._read_fallback()

    def get_scan(self, scan_id: str) -> Optional[Dict]:
        col = self._get_collection()
        if col is not None:
            doc = col.find_one({"_id": scan_id}, {"_id": 0})
            if doc:
                return doc
        for item in self._read_fallback():
            if item.get("scan_id") == scan_id:
                return item
        return None
