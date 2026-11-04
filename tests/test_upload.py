from pipeline.upload import replaced


def test_a_version_replaces_the_files_of_the_repo_but_not_the_reviews() -> None:
    existing = [
        ".gitattributes",
        "README.md",
        "manifest.json",
        "tiles/train-00000.parquet",
        "tiles/old-00000.parquet",
        "review/votes/erik.jsonl",
        "review/findings/v1.0.jsonl",
    ]
    added = ["README.md", "manifest.json", "tiles/train-00000.parquet", "ignore.parquet"]
    assert replaced(existing, added) == [
        "tiles/old-00000.parquet"
    ]  # the old tile file goes; the .gitattributes and the votes and findings stay
