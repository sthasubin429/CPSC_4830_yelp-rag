#!/usr/bin/env python3
"""
Yelp Dataset Sampling Script

Efficiently samples a percentage of the Yelp dataset by:
1. Randomly sampling reviews
2. Extracting all related businesses and users
3. Optionally including related tips and check-ins

Usage:
    python sample_yelp_data.py --percent 10
    python sample_yelp_data.py --percent 1 --no-tips --no-checkins
    python sample_yelp_data.py --percent 5 --input-dir archive --output-dir data
"""

import json
import random
import argparse
import os
import sys
from pathlib import Path
from typing import Set, Dict, List
from collections import defaultdict


class YelpDataSampler:
    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        percent: float,
        include_tips: bool = True,
        include_checkins: bool = True,
    ):
        """
        Initialize the Yelp data sampler/Users/subin/projects/yelp-rag.

        Args:
            input_dir: Directory containing the original Yelp JSON files
            output_dir: Directory where sampled files will be saved
            percent: Percentage of reviews to sample (0-100)
            include_tips: Whether to include related tips
            include_checkins: Whether to include related check-ins
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.percent = percent
        self.include_tips = include_tips
        self.include_checkins = include_checkins

        # File paths
        self.review_file = self.input_dir / "yelp_academic_dataset_review.json"
        self.business_file = self.input_dir / "yelp_academic_dataset_business.json"
        self.user_file = self.input_dir / "yelp_academic_dataset_user.json"
        self.tip_file = self.input_dir / "yelp_academic_dataset_tip.json"
        self.checkin_file = self.input_dir / "yelp_academic_dataset_checkin.json"

        # Output file paths
        self.output_review_file = self.output_dir / "yelp_academic_dataset_review.json"
        self.output_business_file = (
            self.output_dir / "yelp_academic_dataset_business.json"
        )
        self.output_user_file = self.output_dir / "yelp_academic_dataset_user.json"
        self.output_tip_file = self.output_dir / "yelp_academic_dataset_tip.json"
        self.output_checkin_file = (
            self.output_dir / "yelp_academic_dataset_checkin.json"
        )

        # Statistics
        self.stats = {
            "reviews_sampled": 0,
            "businesses_extracted": 0,
            "users_extracted": 0,
            "tips_extracted": 0,
            "checkins_extracted": 0,
            "total_reviews": 0,
        }

    def count_lines(self, filepath: Path) -> int:
        """Count total lines in a file efficiently."""
        print(f"Counting records in {filepath.name}...", flush=True)
        count = 0
        with open(filepath, "r", encoding="utf-8") as f:
            for _ in f:
                count += 1
        return count

    def sample_reviews(self) -> tuple[List[Dict], Set[str], Set[str]]:
        """
        Sample reviews using reservoir sampling for memory efficiency.
        Returns sampled reviews, business_ids, and user_ids.
        """
        print(f"\n{'='*60}")
        print(f"STEP 1: Sampling {self.percent}% of reviews")
        print(f"{'='*60}\n")

        # Count total reviews first
        total_reviews = self.count_lines(self.review_file)
        self.stats["total_reviews"] = total_reviews

        sample_size = int(total_reviews * self.percent / 100)
        print(f"Total reviews: {total_reviews:,}")
        print(f"Target sample size: {sample_size:,}\n")

        # Reservoir sampling
        sampled_reviews = []
        business_ids = set()
        user_ids = set()

        print("Sampling reviews (streaming)...")
        with open(self.review_file, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                review = json.loads(line.strip())

                if i <= sample_size:
                    # Fill reservoir
                    sampled_reviews.append(review)
                else:
                    # Random replacement
                    j = random.randint(0, i - 1)
                    if j < sample_size:
                        sampled_reviews[j] = review

                # Progress indicator
                if i % 100000 == 0:
                    print(f"  Processed {i:,} reviews...", flush=True)

        print(f"✓ Sampled {len(sampled_reviews):,} reviews\n")

        # Extract unique business_ids and user_ids
        print("Extracting unique business and user IDs...")
        for review in sampled_reviews:
            business_ids.add(review["business_id"])
            user_ids.add(review["user_id"])

        print(f"✓ Found {len(business_ids):,} unique businesses")
        print(f"✓ Found {len(user_ids):,} unique users\n")

        self.stats["reviews_sampled"] = len(sampled_reviews)

        return sampled_reviews, business_ids, user_ids

    def extract_businesses(self, business_ids: Set[str]) -> None:
        """Extract businesses matching the given IDs."""
        print(f"{'='*60}")
        print(f"STEP 2: Extracting related businesses")
        print(f"{'='*60}\n")

        extracted = 0
        print("Streaming through business file...")

        with open(self.business_file, "r", encoding="utf-8") as infile, open(
            self.output_business_file, "w", encoding="utf-8"
        ) as outfile:

            for i, line in enumerate(infile, 1):
                business = json.loads(line.strip())

                if business["business_id"] in business_ids:
                    outfile.write(json.dumps(business) + "\n")
                    extracted += 1

                # Progress indicator
                if i % 50000 == 0:
                    print(
                        f"  Processed {i:,} businesses, extracted {extracted:,}...",
                        flush=True,
                    )

        print(f"✓ Extracted {extracted:,} businesses\n")
        self.stats["businesses_extracted"] = extracted

    def extract_users(self, user_ids: Set[str]) -> None:
        """Extract users matching the given IDs."""
        print(f"{'='*60}")
        print(f"STEP 3: Extracting related users")
        print(f"{'='*60}\n")

        extracted = 0
        print("Streaming through user file...")

        with open(self.user_file, "r", encoding="utf-8") as infile, open(
            self.output_user_file, "w", encoding="utf-8"
        ) as outfile:

            for i, line in enumerate(infile, 1):
                user = json.loads(line.strip())

                if user["user_id"] in user_ids:
                    outfile.write(json.dumps(user) + "\n")
                    extracted += 1

                # Progress indicator
                if i % 100000 == 0:
                    print(
                        f"  Processed {i:,} users, extracted {extracted:,}...",
                        flush=True,
                    )

        print(f"✓ Extracted {extracted:,} users\n")
        self.stats["users_extracted"] = extracted

    def extract_tips(self, business_ids: Set[str], user_ids: Set[str]) -> None:
        """Extract tips matching the given business and user IDs."""
        if not self.include_tips:
            print("Skipping tips (--no-tips flag)\n")
            return

        print(f"{'='*60}")
        print(f"STEP 4: Extracting related tips")
        print(f"{'='*60}\n")

        extracted = 0
        print("Streaming through tip file...")

        with open(self.tip_file, "r", encoding="utf-8") as infile, open(
            self.output_tip_file, "w", encoding="utf-8"
        ) as outfile:

            for i, line in enumerate(infile, 1):
                tip = json.loads(line.strip())

                # Include tip if both business and user are in our sample
                if tip["business_id"] in business_ids and tip["user_id"] in user_ids:
                    outfile.write(json.dumps(tip) + "\n")
                    extracted += 1

                # Progress indicator
                if i % 100000 == 0:
                    print(
                        f"  Processed {i:,} tips, extracted {extracted:,}...",
                        flush=True,
                    )

        print(f"✓ Extracted {extracted:,} tips\n")
        self.stats["tips_extracted"] = extracted

    def extract_checkins(self, business_ids: Set[str]) -> None:
        """Extract check-ins matching the given business IDs."""
        if not self.include_checkins:
            print("Skipping check-ins (--no-checkins flag)\n")
            return

        print(f"{'='*60}")
        print(f"STEP 5: Extracting related check-ins")
        print(f"{'='*60}\n")

        extracted = 0
        print("Streaming through check-in file...")

        with open(self.checkin_file, "r", encoding="utf-8") as infile, open(
            self.output_checkin_file, "w", encoding="utf-8"
        ) as outfile:

            for i, line in enumerate(infile, 1):
                checkin = json.loads(line.strip())

                if checkin["business_id"] in business_ids:
                    outfile.write(json.dumps(checkin) + "\n")
                    extracted += 1

                # Progress indicator
                if i % 50000 == 0:
                    print(
                        f"  Processed {i:,} check-ins, extracted {extracted:,}...",
                        flush=True,
                    )

        print(f"✓ Extracted {extracted:,} check-ins\n")
        self.stats["checkins_extracted"] = extracted

    def save_reviews(self, reviews: List[Dict]) -> None:
        """Save sampled reviews to output file."""
        print("Saving sampled reviews...")
        with open(self.output_review_file, "w", encoding="utf-8") as outfile:
            for review in reviews:
                outfile.write(json.dumps(review) + "\n")
        print(f"✓ Saved {len(reviews):,} reviews\n")

    def print_summary(self) -> None:
        """Print summary statistics."""
        print(f"\n{'='*60}")
        print(f"SAMPLING COMPLETE!")
        print(f"{'='*60}\n")

        print(f"Input directory:  {self.input_dir}")
        print(f"Output directory: {self.output_dir}\n")

        print(f"Sampling Statistics:")
        print(f"  • Original reviews:   {self.stats['total_reviews']:>10,}")
        print(
            f"  • Sampled reviews:    {self.stats['reviews_sampled']:>10,} ({self.percent}%)"
        )
        print(f"  • Businesses:         {self.stats['businesses_extracted']:>10,}")
        print(f"  • Users:              {self.stats['users_extracted']:>10,}")

        if self.include_tips:
            print(f"  • Tips:               {self.stats['tips_extracted']:>10,}")
        if self.include_checkins:
            print(f"  • Check-ins:          {self.stats['checkins_extracted']:>10,}")

        print(f"\nOutput files:")
        for file in self.output_dir.glob("*.json"):
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"  • {file.name:45s} ({size_mb:>7.2f} MB)")

        print(f"\n{'='*60}\n")

    def validate_input_files(self) -> None:
        """Check if all required input files exist."""
        required_files = [self.review_file, self.business_file, self.user_file]

        if self.include_tips:
            required_files.append(self.tip_file)
        if self.include_checkins:
            required_files.append(self.checkin_file)

        missing_files = [f for f in required_files if not f.exists()]

        if missing_files:
            print("ERROR: Missing required input files:", file=sys.stderr)
            for f in missing_files:
                print(f"  - {f}", file=sys.stderr)
            sys.exit(1)

    def run(self) -> None:
        """Execute the full sampling pipeline."""
        print(f"\n{'='*60}")
        print(f"Yelp Dataset Sampler")
        print(f"{'='*60}\n")
        print(f"Configuration:")
        print(f"  • Sample percentage:  {self.percent}%")
        print(f"  • Input directory:    {self.input_dir}")
        print(f"  • Output directory:   {self.output_dir}")
        print(f"  • Include tips:       {self.include_tips}")
        print(f"  • Include check-ins:  {self.include_checkins}")
        print()

        # Validate input
        self.validate_input_files()

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created output directory: {self.output_dir}\n")

        # Sample reviews and extract IDs
        sampled_reviews, business_ids, user_ids = self.sample_reviews()

        # Save reviews
        self.save_reviews(sampled_reviews)

        # Extract related data
        self.extract_businesses(business_ids)
        self.extract_users(user_ids)
        self.extract_tips(business_ids, user_ids)
        self.extract_checkins(business_ids)

        # Print summary
        self.print_summary()


def main():
    parser = argparse.ArgumentParser(
        description="Sample a percentage of the Yelp dataset with related data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Sample 10% of the dataset
  python sample_yelp_data.py --percent 10

  # Sample 1% without tips and check-ins
  python sample_yelp_data.py --percent 1 --no-tips --no-checkins

  # Sample 5% with custom input/output directories
  python sample_yelp_data.py --percent 5 --input-dir archive --output-dir data/sampled

  # Sample 0.1% for quick testing
  python sample_yelp_data.py --percent 0.1
        """,
    )

    parser.add_argument(
        "--percent",
        type=float,
        required=True,
        help="Percentage of reviews to sample (e.g., 10 for 10%%)",
    )

    parser.add_argument(
        "--input-dir",
        type=str,
        default="archive",
        help="Directory containing original Yelp JSON files (default: archive)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: sampled_Xpct where X is the percentage)",
    )

    parser.add_argument(
        "--no-tips", action="store_true", help="Exclude tips from the sample"
    )

    parser.add_argument(
        "--no-checkins", action="store_true", help="Exclude check-ins from the sample"
    )

    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    # Validate percentage
    if args.percent <= 0 or args.percent > 100:
        parser.error("Percentage must be between 0 and 100")

    # Set random seed if provided
    if args.seed is not None:
        random.seed(args.seed)
        print(f"Using random seed: {args.seed}")

    # Determine output directory
    if args.output_dir is None:
        # Format percentage nicely (remove trailing zeros)
        pct_str = f"{args.percent:.10g}".replace(".", "_")
        args.output_dir = f"sampled_{pct_str}pct"

    # Create sampler and run
    sampler = YelpDataSampler(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        percent=args.percent,
        include_tips=not args.no_tips,
        include_checkins=not args.no_checkins,
    )

    try:
        sampler.run()
    except KeyboardInterrupt:
        print("\n\nSampling interrupted by user.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n\nERROR: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
