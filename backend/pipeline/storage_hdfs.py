import shutil
import socket
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

import requests


def _webhdfs_port_open(web_url: str, timeout_sec: float = 0.2) -> bool:
    parsed = urlparse(web_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 9870
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


class HDFSStorageClient:
    """Stores MRI datasets in Hadoop HDFS via WebHDFS REST API, with automatic local HDFS mirror fallback."""

    def __init__(self, web_url: str, user: str, base_path: str, mirror_dir: Path, timeout_sec: float = 1.5):
        self.web_url = web_url.rstrip("/")
        self.user = user
        self.base_path = "/" + base_path.strip("/")
        self.mirror_dir = Path(mirror_dir)
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_sec = timeout_sec

    def check_health(self) -> Dict:
        if _webhdfs_port_open(self.web_url):
            try:
                resp = requests.get(
                    f"{self.web_url}/webhdfs/v1/?op=LISTSTATUS&user.name={self.user}",
                    timeout=self.timeout_sec,
                )
                if resp.status_code == 200:
                    return {"connected": True, "mode": "Hadoop WebHDFS", "endpoint": self.web_url}
            except Exception:
                pass
        return {
            "connected": False,
            "mode": "Local HDFS Mirror Fallback",
            "endpoint": str(self.mirror_dir),
        }

    def store_mri(self, scan_id: str, filename: str, local_file: Path) -> Dict:
        hdfs_target = f"{self.base_path}/{scan_id}/{filename}"
        mirror_target = self.mirror_dir / scan_id / filename
        mirror_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_file, mirror_target)

        if _webhdfs_port_open(self.web_url):
            try:
                # Step 1: Request WebHDFS CREATE redirect URL
                init_url = (
                    f"{self.web_url}/webhdfs/v1{hdfs_target}"
                    f"?op=CREATE&overwrite=true&user.name={self.user}"
                )
                r1 = requests.put(init_url, allow_redirects=False, timeout=self.timeout_sec)
                if r1.status_code in (307, 201) and "Location" in r1.headers:
                    with open(local_file, "rb") as f:
                        r2 = requests.put(r1.headers["Location"], data=f, timeout=max(self.timeout_sec * 3, 5.0))
                    if r2.status_code in (200, 201):
                        return {
                            "backend": "hadoop_hdfs",
                            "hdfs_uri": f"hdfs://{hdfs_target}",
                            "mirror_path": str(mirror_target),
                            "bytes_stored": local_file.stat().st_size,
                        }
            except Exception:
                pass

        return {
            "backend": "local_hdfs_mirror",
            "hdfs_uri": f"hdfs_mirror://{hdfs_target}",
            "mirror_path": str(mirror_target),
            "bytes_stored": local_file.stat().st_size,
        }
