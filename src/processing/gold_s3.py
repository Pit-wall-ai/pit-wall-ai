"""Build and publish a season's Gold feature matrix from S3 Silver."""

import argparse
import json
import os
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from processing.features import KEYS, build_features
from processing.schema_lap_state import read_lap_state_csv


def publish_season(s3, bucket, year, *, silver_key=None):
    """Publish from a pinned Silver object or the season's current manifest."""
    year = str(year)
    if len(year) != 4 or not year.isascii() or not year.isdigit():
        raise ValueError("Expected a four-digit season")
    season = int(year)
    silver_prefix = f"silver/openf1/{year}/"
    gold_prefix = f"gold/openf1/{year}/"
    if silver_key is None:
        response = s3.get_object(Bucket=bucket, Key=f"{silver_prefix}latest.json")
        with response["Body"] as body:
            silver_key = json.load(body)["files"]["lap_state.csv"]
    if not silver_key.startswith(silver_prefix) or not silver_key.endswith("/lap_state.csv"):
        raise ValueError(f"Expected a Silver lap_state.csv key for season {year}")

    with TemporaryDirectory(prefix="pitwall-gold-") as directory:
        source = Path(directory) / "lap_state.csv"
        s3.download_file(bucket, silver_key, str(source))
        features = build_features(read_lap_state_csv(source))
        if features.empty:
            raise ValueError("Gold feature matrix is empty")
        if not features["season"].eq(season).fillna(False).all():
            raise ValueError(f"Gold feature matrix contains rows outside season {year}")
        if features.duplicated(subset=KEYS).any():
            raise ValueError("Gold feature matrix contains duplicate lap keys")

        output = Path(directory) / "features_matrix.csv"
        features.to_csv(output, index=False)
        with output.open("rb") as csv_file:
            digest = file_digest(csv_file, "sha256").hexdigest()
        gold_key = f"{gold_prefix}runs/{digest}/{output.name}"
        s3.upload_file(str(output), bucket, gold_key, ExtraArgs={"ContentType": "text/csv"})

    manifest_key = f"{gold_prefix}latest.json"
    s3.put_object(
        Bucket=bucket, Key=manifest_key, ContentType="application/json",
        Body=json.dumps({
            "season": season,
            "silver_lap_state_key": silver_key,
            "row_count": len(features),
            "files": {output.name: gold_key},
        }).encode(),
    )
    location = f"s3://{bucket}/{manifest_key}"
    print(f"Published {len(features)} Gold rows for {year}: {location}")
    return location


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year")
    parser.add_argument("--bucket", default=os.environ.get("PITWALL_S3_BUCKET"))
    parser.add_argument("--silver-key", help="Use this Silver lap_state.csv object key")
    args = parser.parse_args()
    if not args.bucket:
        parser.error("set PITWALL_S3_BUCKET or pass --bucket")
    publish_season(boto3.client("s3"), args.bucket, args.year, silver_key=args.silver_key)


if __name__ == "__main__":
    main()
