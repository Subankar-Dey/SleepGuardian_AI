"""Audit posture pseudo-labels from SLP and IEEE VIP datasets.

This script creates contact sheets showing representative examples from each
posture class to verify the pseudo-label assignment based on dataset organization.

DO NOT modify dataset files or retrain the model.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def collect_slp_samples(
    slp_root: Path,
    samples_per_class: int = 12,
) -> dict[str, list[dict]]:
    """Collect representative samples from SLP dataset.
    
    SLP organization assumption:
    - First 15 sequences: Supine
    - Next 15 sequences: Left Side
    - Last 15 sequences: Right Side
    
    Args:
        slp_root: Path to SLP dataset root
        samples_per_class: Number of samples per posture class
    
    Returns:
        Dictionary mapping posture class to list of sample info dicts
    """
    samples = {
        "Supine": [],
        "Left Side": [],
        "Right Side": [],
    }

    if not slp_root.exists():
        print(f"Warning: SLP root not found: {slp_root}")
        return samples

    # SLP dataset structure: depthmaps/, IR/, RGB/
    ir_dir = slp_root / "IR"
    
    if not ir_dir.exists():
        print(f"Warning: SLP IR directory not found: {ir_dir}")
        return samples

    # Collect all sequence directories
    sequences = sorted([d for d in ir_dir.iterdir() if d.is_dir()])
    
    if len(sequences) < 45:
        print(f"Warning: Expected 45 SLP sequences, found {len(sequences)}")

    # Assign postures based on documented 15/15/15 organization
    posture_ranges = {
        "Supine": sequences[:15],
        "Left Side": sequences[15:30],
        "Right Side": sequences[30:45],
    }

    for posture, seq_dirs in posture_ranges.items():
        for seq_dir in seq_dirs:
            # Get all IR images in this sequence
            images = sorted(seq_dir.glob("*.png"))
            
            if not images:
                continue
            
            # Sample a few images from this sequence
            num_to_sample = min(2, len(images))
            sampled = random.sample(images, num_to_sample)
            
            for img_path in sampled:
                samples[posture].append({
                    "path": img_path,
                    "dataset": "SLP",
                    "sequence": seq_dir.name,
                    "posture": posture,
                })
    
    # Limit to requested number per class
    for posture in samples:
        if len(samples[posture]) > samples_per_class:
            samples[posture] = random.sample(
                samples[posture],
                samples_per_class,
            )
    
    return samples


def collect_vip_samples(
    vip_root: Path,
    samples_per_class: int = 12,
) -> dict[str, list[dict]]:
    """Collect representative samples from IEEE VIP dataset.
    
    VIP organization assumption:
    - Subdirectories named with posture indicators
    - Map directory names to posture classes
    
    Args:
        vip_root: Path to IEEE VIP dataset root
        samples_per_class: Number of samples per posture class
    
    Returns:
        Dictionary mapping posture class to list of sample info dicts
    """
    samples = {
        "Supine": [],
        "Left Side": [],
        "Right Side": [],
    }

    if not vip_root.exists():
        print(f"Warning: VIP root not found: {vip_root}")
        return samples

    # VIP posture directory mapping (adjust based on actual structure)
    posture_keywords = {
        "Supine": ["supine", "back", "face_up"],
        "Left Side": ["left", "left_side"],
        "Right Side": ["right", "right_side"],
    }

    # Scan for subdirectories
    for subdir in vip_root.iterdir():
        if not subdir.is_dir():
            continue
        
        dir_name_lower = subdir.name.lower()
        
        # Determine posture from directory name
        matched_posture = None
        for posture, keywords in posture_keywords.items():
            if any(kw in dir_name_lower for kw in keywords):
                matched_posture = posture
                break
        
        if matched_posture is None:
            continue
        
        # Collect images from this directory
        images = list(subdir.glob("*.png")) + list(subdir.glob("*.jpg"))
        
        if not images:
            continue
        
        # Sample images
        num_to_sample = min(3, len(images))
        sampled = random.sample(images, num_to_sample)
        
        for img_path in sampled:
            samples[matched_posture].append({
                "path": img_path,
                "dataset": "IEEE VIP",
                "sequence": subdir.name,
                "posture": matched_posture,
            })
    
    # Limit to requested number per class
    for posture in samples:
        if len(samples[posture]) > samples_per_class:
            samples[posture] = random.sample(
                samples[posture],
                samples_per_class,
            )
    
    return samples


def create_contact_sheet(
    samples: list[dict],
    output_path: Path,
    title: str,
    grid_cols: int = 4,
    thumb_size: int = 200,
) -> None:
    """Create a contact sheet from sample images.
    
    Args:
        samples: List of sample info dicts with 'path' key
        output_path: Where to save the contact sheet
        title: Title for the contact sheet
        grid_cols: Number of columns in the grid
        thumb_size: Size of each thumbnail in pixels
    """
    if not samples:
        print(f"No samples for {title}, skipping contact sheet.")
        return
    
    grid_rows = (len(samples) + grid_cols - 1) // grid_cols
    
    # Create canvas
    margin = 20
    label_height = 60
    title_height = 80
    
    canvas_width = grid_cols * thumb_size + (grid_cols + 1) * margin
    canvas_height = (
        title_height
        + grid_rows * (thumb_size + label_height)
        + (grid_rows + 1) * margin
    )
    
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    
    # Try to load a font
    try:
        title_font = ImageFont.truetype("arial.ttf", 32)
        label_font = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        title_font = ImageFont.load_default()
        label_font = ImageFont.load_default()
    
    # Draw title
    draw.text(
        (canvas_width // 2, title_height // 2),
        title,
        fill="black",
        font=title_font,
        anchor="mm",
    )
    
    # Place thumbnails
    for idx, sample in enumerate(samples):
        row = idx // grid_cols
        col = idx % grid_cols
        
        x = margin + col * (thumb_size + margin)
        y = title_height + margin + row * (thumb_size + label_height + margin)
        
        # Load and resize image
        try:
            img = cv2.imread(str(sample["path"]))
            if img is None:
                continue
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize maintaining aspect ratio
            h, w = img.shape[:2]
            scale = min(thumb_size / w, thumb_size / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            img_resized = cv2.resize(
                img,
                (new_w, new_h),
                interpolation=cv2.INTER_AREA,
            )
            
            # Convert to PIL
            pil_img = Image.fromarray(img_resized)
            
            # Center the thumbnail
            thumb_x = x + (thumb_size - new_w) // 2
            thumb_y = y
            
            canvas.paste(pil_img, (thumb_x, thumb_y))
            
            # Draw label
            label_y = y + thumb_size + 5
            label_text = (
                f"{sample['dataset']}\n"
                f"{sample['sequence']}\n"
                f"{sample['path'].name}"
            )
            
            draw.text(
                (x + thumb_size // 2, label_y),
                label_text,
                fill="black",
                font=label_font,
                anchor="mt",
            )
        
        except Exception as e:
            print(f"Error processing {sample['path']}: {e}")
            continue
    
    # Save contact sheet
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"Saved contact sheet: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit posture pseudo-labels from datasets"
    )
    parser.add_argument(
        "--slp-root",
        type=Path,
        help="Path to SLP dataset root",
    )
    parser.add_argument(
        "--vip-root",
        type=Path,
        help="Path to IEEE VIP dataset root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/posture_label_audit"),
        help="Output directory for contact sheets",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=12,
        help="Number of samples per posture class",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    print("SleepGuardian-AI Posture Label Audit")
    print("=" * 50)
    print()
    print("This utility audits pseudo-label assignment based on")
    print("dataset organization assumptions.")
    print()
    print("It does NOT modify datasets or retrain the model.")
    print()
    
    all_samples = {
        "Supine": [],
        "Left Side": [],
        "Right Side": [],
    }
    
    # Collect SLP samples
    if args.slp_root:
        print(f"Collecting SLP samples from: {args.slp_root}")
        slp_samples = collect_slp_samples(
            args.slp_root,
            args.samples_per_class,
        )
        for posture in all_samples:
            all_samples[posture].extend(slp_samples[posture])
        print(f"  Supine: {len(slp_samples['Supine'])} samples")
        print(f"  Left Side: {len(slp_samples['Left Side'])} samples")
        print(f"  Right Side: {len(slp_samples['Right Side'])} samples")
        print()
    
    # Collect VIP samples
    if args.vip_root:
        print(f"Collecting IEEE VIP samples from: {args.vip_root}")
        vip_samples = collect_vip_samples(
            args.vip_root,
            args.samples_per_class,
        )
        for posture in all_samples:
            all_samples[posture].extend(vip_samples[posture])
        print(f"  Supine: {len(vip_samples['Supine'])} samples")
        print(f"  Left Side: {len(vip_samples['Left Side'])} samples")
        print(f"  Right Side: {len(vip_samples['Right Side'])} samples")
        print()
    
    # Create contact sheets
    print(f"Creating contact sheets in: {args.output_dir}")
    print()
    
    for posture, samples in all_samples.items():
        if not samples:
            print(f"No samples for {posture}, skipping.")
            continue
        
        output_path = args.output_dir / f"{posture.replace(' ', '_').lower()}_samples.png"
        
        create_contact_sheet(
            samples,
            output_path,
            f"Posture Class: {posture}",
            grid_cols=4,
            thumb_size=200,
        )
    
    print()
    print("Audit complete.")
    print()
    print("Review the contact sheets to verify that the pseudo-label")
    print("assignment matches the expected posture classes.")
    print()
    print("Remember: These labels are based on dataset organization")
    print("assumptions, not independently verified ground truth.")


if __name__ == "__main__":
    main()