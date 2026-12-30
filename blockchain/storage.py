"""Off-chain storage backends (local simulated default + optional IPFS Kubo adapter).

Important distinction:
- SHA-256 digests identify exact file/artifact byte contents for cryptographic integrity.
- IPFS CIDs (when IPFS mode is enabled) are content-addressed multihash pointers produced
  by IPFS Kubo and are NOT interchangeable with raw SHA-256 file digests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_STORAGE_DIR = REPO_ROOT / "blockchain" / "offchain_storage"


class StorageError(RuntimeError):
    """Raised when an off-chain storage operation fails."""


def compute_sha256_bytes(data: bytes) -> str:
    """Compute lowercase hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(filepath: Path | str) -> str:
    """Compute lowercase hex SHA-256 digest of a file using streaming reads."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 verification: {path}")
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a Python object into deterministic UTF-8 canonical JSON bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def compute_json_sha256(payload: Any) -> Tuple[str, bytes]:
    """Return (sha256_hex, canonical_bytes) for a JSON-serializable object."""
    raw = canonical_json_bytes(payload)
    return compute_sha256_bytes(raw), raw


class LocalOffChainStorage:
    """Simulated off-chain storage backed by the local repository filesystem.

    - Existing model checkpoints under saved_models/ are referenced in place without duplication.
    - Decision and explanation JSON artifacts are stored deterministically under
      blockchain/offchain_storage/<kind>/<artifact_id>.json.
    """

    mode = "local_simulated"

    def __init__(self, base_dir: Path | str = DEFAULT_LOCAL_STORAGE_DIR, repo_root: Path = REPO_ROOT):
        self.base_dir = Path(base_dir).resolve()
        self.repo_root = Path(repo_root).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _to_repo_uri(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            rel = resolved.relative_to(self.repo_root)
            return f"local://{rel.as_posix()}"
        except ValueError:
            return f"local-abs://{resolved.as_posix()}"

    def resolve_uri(self, uri: str) -> Path:
        """Resolve a local:// or local-abs:// URI to a filesystem Path."""
        if uri.startswith("local://"):
            rel = uri[len("local://") :].lstrip("/")
            return (self.repo_root / rel).resolve()
        if uri.startswith("local-abs://"):
            return Path(uri[len("local-abs://") :]).resolve()
        raise StorageError(f"Unsupported URI scheme for LocalOffChainStorage: {uri}")

    def store_model_reference(self, model_path: Path | str) -> Tuple[str, str]:
        """Reference an existing model checkpoint without duplicating it.

        Returns (offchain_uri, sha256_hex).
        """
        path = Path(model_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint missing: {path}")
        digest = compute_sha256_file(path)
        return self._to_repo_uri(path), digest

    def store_json_artifact(self, kind: str, artifact_id: str, payload: Dict[str, Any]) -> Tuple[str, str]:
        """Persist deterministic canonical JSON bytes and return (offchain_uri, sha256_hex)."""
        safe_kind = "".join(c for c in kind if c.isalnum() or c in ("_", "-"))
        safe_id = "".join(c for c in artifact_id if c.isalnum() or c in ("_", "-", "."))
        if not safe_kind or not safe_id:
            raise ValueError("Both kind and artifact_id must contain valid filename characters.")

        target_dir = self.base_dir / safe_kind
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{safe_id}.json"

        digest, raw_bytes = compute_json_sha256(payload)
        target_path.write_bytes(raw_bytes)
        return self._to_repo_uri(target_path), digest

    def retrieve_bytes(self, uri: str) -> bytes:
        path = self.resolve_uri(uri)
        if not path.is_file():
            raise FileNotFoundError(f"Off-chain artifact missing at {path} (URI: {uri})")
        return path.read_bytes()

    def verify_artifact(self, uri: str, expected_sha256: str, override_path: Optional[Path | str] = None) -> Dict[str, Any]:
        """Verify artifact byte integrity against an expected SHA-256 hex digest."""
        target = Path(override_path).resolve() if override_path is not None else self.resolve_uri(uri)
        expected = expected_sha256.lower().removeprefix("0x")
        if not target.is_file():
            return {
                "uri": uri,
                "path": str(target),
                "exists": False,
                "expected_sha256": expected,
                "actual_sha256": None,
                "verified": False,
                "status": "MISSING",
            }
        actual = compute_sha256_file(target)
        matched = actual == expected
        return {
            "uri": uri,
            "path": str(target),
            "exists": True,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "verified": matched,
            "status": "PASS" if matched else "TAMPER_DETECTED",
        }


class IPFSStorageAdapter:
    """Optional IPFS Kubo HTTP RPC adapter (local daemon only).

    Note: This adapter targets a local IPFS Kubo node (default http://127.0.0.1:5001)
    and never uploads project data to public gateways or external pinning services.
    """

    mode = "ipfs_kubo_local"

    def __init__(self, api_url: str = "http://127.0.0.1:5001", timeout: float = 15.0):
        parsed = urlparse(api_url)
        if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise StorageError(
                f"Refusing non-local IPFS endpoint ({api_url}). Only local Kubo nodes are allowed."
            )
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            resp = requests.post(f"{self.api_url}/api/v0/id", timeout=min(self.timeout, 3.0))
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def add_bytes(self, data: bytes, filename: str = "artifact.bin", pin: bool = True) -> Dict[str, str]:
        """Upload raw bytes to local IPFS Kubo and return CID + distinct SHA-256 digest."""
        sha256_hex = compute_sha256_bytes(data)
        try:
            resp = requests.post(
                f"{self.api_url}/api/v0/add",
                params={"pin": "true" if pin else "false"},
                files={"file": (filename, data)},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            body = resp.json()
            cid = body["Hash"]
            return {
                "cid": cid,
                "uri": f"ipfs://{cid}",
                "sha256": sha256_hex,
                "size": str(body.get("Size", len(data))),
            }
        except Exception as exc:
            raise StorageError(f"IPFS add failed: {exc}") from exc

    def add_file(self, filepath: Path | str, pin: bool = True) -> Dict[str, str]:
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Cannot upload missing file to IPFS: {path}")
        return self.add_bytes(path.read_bytes(), filename=path.name, pin=pin)

    def pin_cid(self, cid: str) -> None:
        resp = requests.post(
            f"{self.api_url}/api/v0/pin/add",
            params={"arg": cid},
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def retrieve_bytes(self, uri_or_cid: str) -> bytes:
        cid = uri_or_cid.removeprefix("ipfs://").strip()
        try:
            resp = requests.post(
                f"{self.api_url}/api/v0/cat",
                params={"arg": cid},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.content
        except Exception as exc:
            raise StorageError(f"IPFS retrieve failed for {cid}: {exc}") from exc

    def verify_artifact(self, uri: str, expected_sha256: str) -> Dict[str, Any]:
        expected = expected_sha256.lower().removeprefix("0x")
        data = self.retrieve_bytes(uri)
        actual = compute_sha256_bytes(data)
        matched = actual == expected
        return {
            "uri": uri,
            "path": uri,
            "exists": True,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "verified": matched,
            "status": "PASS" if matched else "TAMPER_DETECTED",
        }


def get_storage_backend(mode: str = "local", **kwargs):
    """Factory returning LocalOffChainStorage (default) or IPFSStorageAdapter."""
    normalized = mode.lower().strip()
    if normalized in ("local", "local_simulated"):
        return LocalOffChainStorage(**kwargs)
    if normalized in ("ipfs", "ipfs_kubo"):
        return IPFSStorageAdapter(**kwargs)
    raise ValueError(f"Unsupported storage mode: {mode}. Use 'local' or 'ipfs'.")
