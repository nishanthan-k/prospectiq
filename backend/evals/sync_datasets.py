import argparse

from app.core.logger import log
from app.observability import get_langfuse_client, shutdown_langfuse
from evals.fixtures import load_dataset


def sync_datasets_to_langfuse(
    *,
    dataset_prefix: str = "prospectiq-v1",
    suite: str = "all",
    dry_run: bool = False,
) -> dict[str, int]:
    """Idempotently upsert versioned Git JSONL golden cases into Langfuse Datasets."""
    cases = load_dataset(suite)
    grouped: dict[str, list] = {}
    for case in cases:
        grouped.setdefault(case.suite, []).append(case)

    counts: dict[str, int] = {}
    if dry_run:
        for s_name, items in grouped.items():
            dataset_name = f"{dataset_prefix}-{s_name}"
            log.info(
                f"[dry-run] Would sync {len(items)} items to Langfuse dataset '{dataset_name}'"
            )
            counts[dataset_name] = len(items)
        return counts

    client = get_langfuse_client()
    if client is None:
        raise RuntimeError(
            "Langfuse client is unavailable. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY "
            "or pass --dry-run."
        )

    try:
        for s_name, items in grouped.items():
            dataset_name = f"{dataset_prefix}-{s_name}"
            try:
                client.create_dataset(
                    name=dataset_name,
                    description=f"ProspectIQ Level 6 golden suite ({s_name})",
                    metadata={"suite": s_name, "version": "v1"},
                )
            except Exception:
                # Dataset already exists; proceed with idempotent item upsert
                client.get_dataset(dataset_name)

            for case in items:
                item_id = f"{dataset_name}:{case.id}"
                client.create_dataset_item(
                    dataset_name=dataset_name,
                    id=item_id,
                    input=case.input,
                    expected_output=case.expected_output.model_dump(),
                    metadata={
                        "case_id": case.id,
                        "suite": case.suite,
                        "fixture_id": case.fixture_id,
                        "follow_up_actions": [a.model_dump() for a in case.follow_up_actions],
                        "tags": case.tags,
                    },
                )
            counts[dataset_name] = len(items)
            log.info(f"Synced {len(items)} items to Langfuse dataset '{dataset_name}'")
    finally:
        shutdown_langfuse()

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Git JSONL datasets to Langfuse Datasets")
    parser.add_argument("--dataset-prefix", default="prospectiq-v1")
    parser.add_argument(
        "--suite",
        default="all",
        choices=["all", "research", "qualification", "outreach_hitl", "adversarial"],
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = sync_datasets_to_langfuse(
        dataset_prefix=args.dataset_prefix,
        suite=args.suite,
        dry_run=args.dry_run,
    )
    print(f"Synced datasets: {summary}")


if __name__ == "__main__":
    main()
