"""Task listing: ``list-envs``."""

from __future__ import annotations

from walkbaby.tasks import task_ids


def main(argv: list[str] | None = None) -> int:
    for task_id in task_ids():
        print(task_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
