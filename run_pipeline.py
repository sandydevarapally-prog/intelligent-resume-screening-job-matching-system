"""CLI entry point for full resume screening pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import ResumeScreeningPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run intelligent resume screening pipeline")
    parser.add_argument("--resume_dir", type=str, required=True, help="Directory containing resumes")
    parser.add_argument("--job_id", type=str, required=True, help="Job ID")
    parser.add_argument("--job_title", type=str, required=True, help="Job title")
    parser.add_argument("--job_description_file", type=str, required=True, help="Path to JD text file")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()

    jd_text = Path(args.job_description_file).read_text(encoding="utf-8")

    pipeline = ResumeScreeningPipeline()
    results = pipeline.run(
        resume_dir=args.resume_dir,
        job_id=args.job_id,
        job_title=args.job_title,
        job_description_text=jd_text,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ranking_path = output_dir / f"{args.job_id}_ranking.csv"
    llm_path = output_dir / f"{args.job_id}_llm_outputs.csv"

    results["ranking"].to_csv(ranking_path, index=False)
    results["llm_outputs"].to_csv(llm_path, index=False)

    print(f"Pipeline completed. Ranking saved to: {ranking_path}")
    print(f"LLM insights saved to: {llm_path}")


if __name__ == "__main__":
    main()
