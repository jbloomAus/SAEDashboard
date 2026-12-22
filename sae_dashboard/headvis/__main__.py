"""python -m sae_dashboard.headvis {compute,run-all,load-metrics,load-sequences} ..."""

import sys
from typing import Callable, Dict, List, Optional

USAGE = (
    "usage: python -m sae_dashboard.headvis {compute,run-all,load-metrics,load-sequences} ...\n"
    "Each command takes --help."
)


def _commands() -> Dict[str, Callable[[Optional[List[str]]], None]]:
    def compute(argv: Optional[List[str]]) -> None:
        from sae_dashboard.headvis.compute import main

        main(argv)

    def run_all(argv: Optional[List[str]]) -> None:
        from sae_dashboard.headvis.run_all import main

        main(argv)

    def load_metrics(argv: Optional[List[str]]) -> None:
        from sae_dashboard.headvis.load_metrics import main

        main(argv)

    def load_sequences(argv: Optional[List[str]]) -> None:
        from sae_dashboard.headvis.load_sequences import main

        main(argv)

    return {
        "compute": compute,
        "run-all": run_all,
        "load-metrics": load_metrics,
        "load-sequences": load_sequences,
    }


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = _commands()
    if not argv or argv[0] not in commands:
        print(USAGE, file=sys.stderr)
        return 2
    if argv[0].startswith("load-"):
        from sae_dashboard.neuronpedia.pipeline.cli import load_dotenv_files

        load_dotenv_files([".env"])
    commands[argv[0]](argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
