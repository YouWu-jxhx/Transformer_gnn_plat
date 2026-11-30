"""Import a signed AC-CFM control and intervention and record their consequence."""

import argparse
from pathlib import Path

from gridml.accfm import AcCfmAdapter
from gridml.data import DatasetStore
from gridml.research_labels import (
    ConsequenceProtocol,
    accfm_intervention_pair,
    paired_criticality,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("intervention", type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--frequency", required=True, type=float)
    parser.add_argument(
        "--outcome", choices=("ls_total", "cascade_size"), default="ls_total"
    )
    args = parser.parse_args()

    store = DatasetStore(args.workspace)
    source = store.ingest(
        [args.control, args.intervention],
        AcCfmAdapter(args.frequency),
        {"selection": "one matched AC-CFM intervention pair"},
    )
    samples = store.load(source)
    by_mode = {
        s.simulation.configuration.get("intervention", {}).get("mode"): s
        for s in samples
    }
    if set(by_mode) != {"open", "control"}:
        parser.error("both the frozen control and opening trials are required")
    pair = accfm_intervention_pair(by_mode["control"], by_mode["open"])
    protocol = ConsequenceProtocol(
        id=f"accfm-post-protection-terminal-{args.outcome}",
        axis="journal_step",
        outcome=args.outcome,
    )
    labels = paired_criticality(samples, [pair], protocol)
    version = store.save(
        labels, config={"source_dataset": source, "protocol": protocol.model_dump()}
    )
    print(f"trials {source}")
    print(f"labels {version}")
    print(
        f"{pair.branch_id} {args.outcome} difference {labels[0].labels['criticality'][pair.branch_id]:.12g}"
    )


if __name__ == "__main__":
    main()
