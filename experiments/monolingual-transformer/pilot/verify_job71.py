"""Revalidate the original Reboot job 71 artifacts without running training."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from comparison_schedule import create_schedule, load_schedule
from run_pilot import load_tokens

ARCHIVE = "e1b15b2f2aa78a7704944cc9b5a639700925e8e064b6cc9f46d543da6f10babb"
RECEIPT = "2d09ab33c6d2e34c001ee40728b832413dd0fdefa0a8faff359123850bb9fa85"
SCHEDULE = "7cccf136164d428af069c96364e502857cda019df18a74a78adce7f86c439772"
REPORT = "77421dae11400fa939dcc0605596328fe401ad3789a71273b596be499c3dfb7b"
CHECKPOINT = "8e4f3b2d2ab6f3dcb9e14213f1a68a17a4543a5337b04fbbd118093dc6d3b04a"
MEMBERS = {
    "corpus/approved-manifest.json", "corpus/train.jsonl", "corpus/dev.jsonl",
    "corpus/attribution.json", "corpus/family-topics.json", "corpus/review-record.json",
    "prepared/tokenizer.model", "prepared/train.u16", "prepared/dev.u16", "prepared/pilot-receipt.json",
    "prepared/tokenizer-input/input.txt", "prepared/tokenizer-input/receipt.json", "schedule.json",
}


def verify(archive_path, report_path, reference, checkpoint=None):
    raw_report = report_path.read_bytes()
    if sha256(raw_report).hexdigest() != REPORT:
        raise ValueError("Job 71 report does not match the recorded artifact")
    report = json.loads(raw_report)
    if (report["status"], report["steps_completed"], report["train_tokens"], report["dev_tokens"],
        report["receipt_sha256"], report["schedule_sha256"], report["checkpoint_sha256"]) != (
        "completed", 128, 131072, 16384, RECEIPT, SCHEDULE, CHECKPOINT
    ):
        raise ValueError("Job 71 recorded run metadata disagrees with its inputs")
    if checkpoint is not None:
        with checkpoint.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != CHECKPOINT:
                raise ValueError("Job 71 checkpoint digest mismatch")
    with archive_path.open("rb") as stream, TemporaryDirectory() as temporary:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE:
            raise ValueError("Job 71 archive does not match the recorded artifact")
        stream.seek(0)
        root = Path(temporary)
        with ZipFile(stream) as archive:
            names = archive.namelist()
            if len(names) != len(MEMBERS) or set(names) != MEMBERS:
                raise ValueError("Unexpected job 71 archive members")
            archive.extractall(root, members=sorted(MEMBERS))
        receipt = (root / "prepared/pilot-receipt.json").read_bytes()
        if sha256(receipt).hexdigest() != RECEIPT:
            raise ValueError("Job 71 input receipt digest mismatch")
        tokens = load_tokens(root / "prepared", json.loads(receipt))
        load_schedule(root / "schedule.json", RECEIPT, len(tokens["train"]), len(tokens["dev"]),
                      expected_sha256=SCHEDULE)
        result = create_schedule(root / "corpus/approved-manifest.json", reference, root / "prepared",
                                 root / "corpus/family-topics.json", root / "regenerated.json")
        if (root / "regenerated.json").read_bytes() != (root / "schedule.json").read_bytes():
            raise ValueError("Regenerated schedule differs from the recorded schedule")
        return {"train_tokens": len(tokens["train"]), "dev_tokens": len(tokens["dev"]),
                "available_blocks": result["available_blocks"], "exact_schedule_sha256": SCHEDULE,
                "verified_report_sha256": REPORT, "checkpoint_bytes_verified": checkpoint is not None}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--language-reference", type=Path,
                        default=Path(__file__).with_name("language-screen-reference.jsonl"))
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.report, args.language_reference, args.checkpoint), indent=2))
