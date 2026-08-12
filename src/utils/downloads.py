"""
Downloads utility module for SeedVR2
Handles model and VAE downloads from HuggingFace repositories with integrity validation
"""

import os
import hashlib
import io
import json
from contextlib import contextmanager
import urllib.request
from typing import Optional
from tqdm import tqdm
import time
from enum import Enum

from .model_registry import MODEL_REGISTRY, DEFAULT_VAE
from .constants import (
    get_base_cache_dir,
    get_all_model_paths,
    find_model_file,
    get_validation_cache_path,
    HUGGINGFACE_BASE_URL,
    DOWNLOAD_CHUNK_SIZE,
    DOWNLOAD_MAX_RETRIES,
    DOWNLOAD_RETRY_DELAY
)
from .secure_io import (
    atomic_publish,
    atomic_write_json,
    discard_staged,
    ensure_safe_directory,
    open_regular_file_nofollow,
    open_staged_file,
    stat_regular_file_nofollow,
    staging_path,
    unlink_regular_file_nofollow,
)


class FileValidation(Enum):
    VALID = "valid"
    CORRUPT = "corrupt"
    UNSAFE = "unsafe"

def load_validation_cache(cache_dir: Optional[str] = None):
    """
    Load validation cache.
    
    Args:
        cache_dir: Optional directory containing cache file. If None, uses default.
    """
    cache_path = get_validation_cache_path(cache_dir)
    try:
        with open_regular_file_nofollow(cache_path) as raw_stream:
            with io.TextIOWrapper(raw_stream, encoding="utf-8") as stream:
                return json.load(stream)
    except (OSError, RuntimeError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return {}


def save_validation_cache(cache, cache_dir: Optional[str] = None):
    """
    Save validation cache.
    
    Args:
        cache: Cache dictionary to save
        cache_dir: Optional directory for cache file. If None, uses default.
    """
    cache_path = get_validation_cache_path(cache_dir)
    try:
        atomic_write_json(cache_path, cache)
    except (OSError, RuntimeError, TypeError, ValueError):
        pass


def is_file_validated_cached(
    filepath: str,
    expected_hash: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> bool:
    """
    Check if file is validated using cache (fast).
    
    Args:
        filepath: Path to file to check
        cache_dir: Optional directory containing cache file. If None, uses default.
    """
    if not expected_hash:
        return False
    
    cache = load_validation_cache(cache_dir)
    canonical_path = os.path.abspath(filepath)
    cache_key = canonical_path
    
    if cache_key in cache:
        cached = cache[cache_key]
        try:
            current = stat_regular_file_nofollow(filepath)
        except (OSError, RuntimeError):
            return False
        if (
            cached.get("path") == canonical_path
            and cached.get("hash") == expected_hash
            and cached.get("size") == current.st_size
            and cached.get("mtime_ns") == current.st_mtime_ns
            and cached.get("ctime_ns") == current.st_ctime_ns
            and cached.get("device") == current.st_dev
            and cached.get("inode") == current.st_ino
        ):
            return True
    
    return False


def validate_file_status(
    filepath: str,
    expected_hash: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> FileValidation:
    """
    File validation with hash check and cache update.
    
    Args:
        filepath: Path to file to validate
        expected_hash: Optional SHA256 hash to verify against
        cache_dir: Optional directory for cache file. If None, uses default.
    """
    try:
        with open_regular_file_nofollow(filepath) as stream:
            file_stat = os.fstat(stream.fileno())
            file_size = file_stat.st_size
            if file_size == 0:
                return FileValidation.CORRUPT

            if filepath.endswith('.safetensors'):
                header_size = int.from_bytes(stream.read(8), 'little')
                if header_size <= 0 or header_size > file_size:
                    return FileValidation.CORRUPT
                stream.seek(0)

            if expected_hash:
                sha256 = hashlib.sha256()
                while chunk := stream.read(DOWNLOAD_CHUNK_SIZE):
                    sha256.update(chunk)
                if sha256.hexdigest() != expected_hash:
                    return FileValidation.CORRUPT

                current = stat_regular_file_nofollow(filepath)
                identity = (
                    "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"
                )
                if any(getattr(current, field) != getattr(file_stat, field) for field in identity):
                    return FileValidation.UNSAFE
    except (OSError, RuntimeError, ValueError):
        return FileValidation.UNSAFE

    if expected_hash:
        canonical_path = os.path.abspath(filepath)
        cache = load_validation_cache(cache_dir)
        cache[canonical_path] = {
            "path": canonical_path,
            "size": file_stat.st_size,
            "mtime_ns": file_stat.st_mtime_ns,
            "ctime_ns": file_stat.st_ctime_ns,
            "device": file_stat.st_dev,
            "inode": file_stat.st_ino,
            "hash": expected_hash,
        }
        save_validation_cache(cache, cache_dir)

    return FileValidation.VALID


def validate_file(filepath: str, expected_hash: Optional[str] = None, cache_dir: Optional[str] = None) -> bool:
    """Compatibility wrapper returning whether secure validation succeeded."""
    return validate_file_status(filepath, expected_hash, cache_dir) is FileValidation.VALID


@contextmanager
def open_validated_model(filepath: str, expected_hash: str):
    """Yield a private immutable copy hashed from one no-follow source handle."""
    staged = staging_path(filepath)
    try:
        with open_regular_file_nofollow(filepath) as source, \
             open_staged_file(staged, "wb") as destination:
            file_stat = os.fstat(source.fileno())
            if file_stat.st_size <= 0:
                raise RuntimeError("Model file is empty")
            sha256 = hashlib.sha256()
            copied = 0
            while chunk := source.read(DOWNLOAD_CHUNK_SIZE):
                sha256.update(chunk)
                destination.write(chunk)
                copied += len(chunk)
            destination.flush()
            os.fsync(destination.fileno())
            fchmod = getattr(os, "fchmod", None)
            if fchmod is not None:
                fchmod(destination.fileno(), 0o400)
            if copied != file_stat.st_size or sha256.hexdigest() != expected_hash:
                raise RuntimeError("Model file hash validation failed")
        yield str(staged)
    finally:
        discard_staged(staged)


def download_with_resume(url: str, filepath: str, debug=None) -> bool:
    """Download through a private same-directory stage and publish atomically."""
    temp_file = None
    try:
        target = os.path.abspath(filepath)
        ensure_safe_directory(os.path.dirname(target))
        temp_file = staging_path(target)
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as response:
            content_length = int(response.headers.get('Content-Length', 0))
            total_size = content_length
            
            pbar = tqdm(total=total_size, initial=0, unit='B',
                       unit_scale=True, unit_divisor=1024, 
                       desc=os.path.basename(filepath))
            
            with open_staged_file(temp_file, 'wb') as f:
                while chunk := response.read(DOWNLOAD_CHUNK_SIZE):
                    f.write(chunk)
                    pbar.update(len(chunk))
            pbar.close()
        
        atomic_publish(temp_file, target)
        return True
        
    except Exception as e:
        if debug:
            debug.log(f"Download error: {e}", level="ERROR", category="download", force=True)
        return False
    finally:
        if temp_file:
            discard_staged(temp_file)


def download_weight(dit_model: str, vae_model: str, model_dir: Optional[str] = None, debug=None) -> bool:
    """Download SeedVR2 DiT and VAE models with integrity checking"""
    cache_dir = model_dir or get_base_cache_dir()
    ensure_safe_directory(cache_dir)
    
    files_to_download = [
        (dit_model, MODEL_REGISTRY.get(dit_model)),
        (vae_model, MODEL_REGISTRY.get(vae_model))
    ]
    
    for filename, model_info in files_to_download:
        if not model_info:
            if debug:
                debug.log(f"{filename} not in registry, skipping validation", 
                         level="WARNING", category="setup")
            continue
        
        # Get model type for logging
        model_type = "VAE" if model_info.category == "vae" else "DiT"
        
        # Check if file exists in any registered path first
        existing_filepath = find_model_file(filename, fallback_dir=cache_dir)
        
        # Use existing file path if it exists, otherwise download to cache_dir
        if os.path.exists(existing_filepath):
            filepath = existing_filepath
            # Debug log: Model found
            if debug:
                debug.log(f"{model_type} model found: {filepath}", category="setup")
        else:
            filepath = os.path.join(cache_dir, filename)
            # Debug log: Model not found, will need to download
            if debug:
                searched_paths = get_all_model_paths()
                debug.log(f"{model_type} model not found: {filename}", category="setup")
                debug.log(f"Searched in {len(searched_paths)} location(s):", category="setup")
                for i, path in enumerate(searched_paths, 1):
                    debug.log(f"[{i}] {path}", category="setup", indent_level=1)
            
        expected_hash = model_info.sha256
        repo = model_info.repo
        
        ## Quick cache check first
        if is_file_validated_cached(filepath, expected_hash, cache_dir):
            # Debug log: Model already validated (using cache)
            if debug:
                debug.log(f"{model_type} model already validated (cache): {filepath}", category="setup")
            continue
        
        # File exists - validate it
        if os.path.exists(filepath):
            if debug:
                debug.log(f"Validating {filename}...", category="setup", force=True)
            
            validation = validate_file_status(filepath, expected_hash, cache_dir)
            if validation is FileValidation.VALID:
                # Debug log: Model validated successfully
                if debug:
                    debug.log(f"{model_type} model validated successfully: {filepath}", category="setup")
                continue
            elif validation is FileValidation.CORRUPT:
                # File is corrupted
                if debug:
                    debug.log(f"File corrupted: {filename}, re-downloading...", 
                            level="WARNING", category="download", force=True)
                try:
                    unlink_regular_file_nofollow(filepath)
                except (OSError, RuntimeError):
                    return False
                # Clear from cache
                cache = load_validation_cache(cache_dir)
                cache_key = os.path.abspath(filepath)
                if cache_key in cache:
                    del cache[cache_key]
                    save_validation_cache(cache, cache_dir)
            else:
                if debug:
                    debug.log(
                        f"Unsafe model path rejected without mutation: {filename}",
                        level="ERROR", category="download", force=True,
                    )
                return False
        
        # Download file
        url = HUGGINGFACE_BASE_URL.format(repo=repo, filename=filename)
        temp_file = f"{filepath}.download"
        
        if os.path.exists(temp_file) and debug:
            size_gb = os.path.getsize(temp_file) / (1024**3)
            debug.log(f"Resuming {filepath} from {size_gb:.2f}GB (source: {url})", 
                     category="download", force=True)
        elif debug:
            debug.log(f"Downloading {filepath} from {url}...", 
                     category="download", force=True)
        
        # Download with retries
        success = False
        for attempt in range(DOWNLOAD_MAX_RETRIES):
            if attempt > 0:
                time.sleep(DOWNLOAD_RETRY_DELAY * attempt)
                if debug:
                    debug.log(f"Retry {attempt}/{DOWNLOAD_MAX_RETRIES}", 
                             category="download", force=True)
            
            if download_with_resume(url, filepath, debug):
                # Validate downloaded file
                validation = validate_file_status(filepath, expected_hash, cache_dir)
                if validation is FileValidation.VALID:
                    if debug:
                        debug.log(f"Downloaded and validated: {filename}", 
                                 category="success", force=True)
                    success = True
                    break
                elif validation is FileValidation.CORRUPT:
                    # Remove corrupted download
                    for f in [filepath, temp_file]:
                        try:
                            unlink_regular_file_nofollow(f)
                        except (OSError, RuntimeError):
                            return False
                    if debug:
                        debug.log(f"Downloaded file failed validation, retrying...", 
                                 level="WARNING", category="download", force=True)
                else:
                    if debug:
                        debug.log(
                            f"Downloaded model path became unsafe; refusing cleanup: {filename}",
                            level="ERROR", category="download", force=True,
                        )
                    return False
        
        if not success:
            if debug:
                debug.log(f"Failed to download {filename} after {DOWNLOAD_MAX_RETRIES} attempts", 
                         level="ERROR", category="download", force=True)
                debug.log(f"Manual download: https://huggingface.co/{repo}/blob/main/{filename}", 
                         category="info", force=True)
                debug.log(f"Save to: {filepath}", category="info", force=True)
            return False
    
    return True
