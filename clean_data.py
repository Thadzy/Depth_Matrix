import os
import shutil
from pathlib import Path

def clean_realsense_data(source_path: str, target_path: str, min_size_mb: float = 1.0):
    """
    Filters out small/corrupted RealSense files and organizes valid data into a new directory.
    """
    source_dir = Path(source_path)
    target_dir = Path(target_path)
    
    target_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[*] Scanning {source_dir} for valid data...")
    print(f"[*] Threshold: > {min_size_mb} MB")
    print("-" * 50)
    
    valid_count = 0
    skipped_count = 0
    
    for file_path in source_dir.rglob('*'):
        if file_path.suffix.lower() in ['.bag', '.mp4']:
            # Skip if it's already in the target directory (to avoid recursion)
            if target_dir in file_path.parents:
                continue
                
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
            
            if file_size_mb > min_size_mb:
                dest_file = target_dir / file_path.name
                
                if dest_file.exists():
                    suffix = 1
                    while (target_dir / f"{file_path.stem}_{suffix}{file_path.suffix}").exists():
                        suffix += 1
                    dest_file = target_dir / f"{file_path.stem}_{suffix}{file_path.suffix}"
                
                shutil.copy2(file_path, dest_file)
                print(f"[OK] {file_path.name:<40} | {file_size_mb:>8.2f} MB")
                valid_count += 1
            else:
                skipped_count += 1
                
    print("-" * 50)
    print(f"[SUCCESS] Cleaning Complete!")
    print(f" - Valid files saved to: {target_dir}")
    print(f" - Files processed: {valid_count}")
    print(f" - Junk files skipped: {skipped_count}")

if __name__ == "__main__":
    clean_realsense_data("Raw_Data", "Clean_Data", 1.0)
