"""Pluggable artifact synchronization backends (Local, Hugging Face Hub, S3)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol, runtime_checkable

from exam_ml.config.schemas import ExamMLConfig
from exam_ml.runtime.context import RuntimeContext


@runtime_checkable
class ArtifactStore(Protocol):
    """Neutral interface for saving/restoring checkpoints and evaluation bundles."""

    def push_directory(self, local_dir: Path, remote_key: str) -> str:
        """Upload or store a directory under remote_key and return a reference URI."""
        ...

    def pull_directory(self, remote_key: str, target_dir: Path) -> Path:
        """Download or copy artifacts from remote_key into target_dir."""
        ...


def _normalize_key(remote_key: str) -> Path:
    parts = [p for p in Path(remote_key.replace("\\", "/")).parts if p not in ("", ".", "/")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Unsafe remote artifact key: {remote_key!r}")
    return Path(*parts)


class LocalArtifactStore:
    """Stores artifacts inside a local or mounted directory (e.g. Drive / NFS / disk)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def push_directory(self, local_dir: Path, remote_key: str) -> str:
        src = local_dir.resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"Source directory does not exist: {src}")
        dest = self.root_dir / _normalize_key(remote_key)
        if src != dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dest, dirs_exist_ok=True)
        return str(dest)

    def pull_directory(self, remote_key: str, target_dir: Path) -> Path:
        src = self.root_dir / _normalize_key(remote_key)
        if not src.is_dir():
            raise FileNotFoundError(f"Remote artifact key not found locally: {src}")
        dest = target_dir.resolve()
        if src != dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dest, dirs_exist_ok=True)
        return dest


class HuggingFaceArtifactStore:
    """Synchronizes checkpoints and evaluation bundles to a Hugging Face Hub repository."""

    def __init__(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        token: str | None = None,
    ) -> None:
        if not repo_id:
            raise ValueError("storage.hf_repo_id must be set when using hf_hub backend")
        self.repo_id = repo_id
        self.repo_type = repo_type
        self.token = token

    def _api(self):
        from huggingface_hub import HfApi

        return HfApi(token=self.token)

    def push_directory(self, local_dir: Path, remote_key: str) -> str:
        src = local_dir.resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"Source directory does not exist: {src}")
        key = _normalize_key(remote_key).as_posix()
        api = self._api()
        api.create_repo(
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            private=True,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(src),
            path_in_repo=key,
            repo_id=self.repo_id,
            repo_type=self.repo_type,
        )
        return f"hf://{self.repo_type}s/{self.repo_id}/{key}"

    def pull_directory(self, remote_key: str, target_dir: Path) -> Path:
        from huggingface_hub import snapshot_download

        key = _normalize_key(remote_key).as_posix()
        dest = target_dir.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            snapshot_download(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                allow_patterns=[f"{key}/**"],
                token=self.token,
            )
        )
        source_sub = downloaded / key
        if source_sub.is_dir():
            shutil.copytree(source_sub, dest, dirs_exist_ok=True)
        return dest


class S3ArtifactStore:
    """Cloud S3 / Cloudflare R2 artifact synchronization backend."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "exam-ml",
        endpoint_url: str | None = None,
    ) -> None:
        if not bucket:
            raise ValueError("storage.s3_bucket must be set when using s3 backend")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = endpoint_url

    def _client(self):
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("Install extra 'cloud' (boto3) to use S3ArtifactStore") from exc
        return boto3.client("s3", endpoint_url=self.endpoint_url or None)

    def push_directory(self, local_dir: Path, remote_key: str) -> str:
        src = local_dir.resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"Source directory does not exist: {src}")
        key_prefix = f"{self.prefix}/{_normalize_key(remote_key).as_posix()}".strip("/")
        client = self._client()
        for file_path in sorted(p for p in src.rglob("*") if p.is_file()):
            rel = file_path.relative_to(src).as_posix()
            client.upload_file(str(file_path), self.bucket, f"{key_prefix}/{rel}")
        return f"s3://{self.bucket}/{key_prefix}"

    def pull_directory(self, remote_key: str, target_dir: Path) -> Path:
        key_prefix = f"{self.prefix}/{_normalize_key(remote_key).as_posix()}".strip("/")
        dest = target_dir.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        client = self._client()
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=f"{key_prefix}/"):
            for obj in page.get("Contents", []):
                obj_key = obj["Key"]
                rel = obj_key[len(key_prefix) + 1 :]
                if not rel:
                    continue
                local_file = dest / rel
                local_file.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(self.bucket, obj_key, str(local_file))
        return dest


def create_artifact_store(config: ExamMLConfig, context: RuntimeContext) -> ArtifactStore:
    """Instantiate the configured neutral ArtifactStore backend."""
    backend = config.storage.backend
    if backend == "local":
        return LocalArtifactStore(context.artifact_dir / "store")
    if backend == "hf_hub":
        return HuggingFaceArtifactStore(
            repo_id=config.storage.hf_repo_id or "",
            repo_type=config.storage.hf_repo_type,
            token=context.get_secret("HF_TOKEN"),
        )
    if backend == "s3":
        return S3ArtifactStore(
            bucket=config.storage.s3_bucket or "",
            prefix=config.storage.s3_prefix,
            endpoint_url=config.storage.s3_endpoint_url,
        )
    raise ValueError(f"Unsupported storage backend: {backend!r}")
