"""GestureFlow - Merge Dataset Version 7.

Merge raw V7 alphabet CSVs per user into 122 ordered features and one label.
The preceding 162-column V7 schema is accepted and projected to 122.
Prompt for the number of users and their V7 user-folder paths.
Write one Username_merged.csv per user to merged_dataset.
Original datasets, videos, and snapshots are never modified.

Uses the shared canonical CSV schema.
"""

import argparse
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pandas as pd


PROJECT_FOLDER = Path(__file__).resolve().parent
OUTPUT_FOLDER = PROJECT_FOLDER / "merged_dataset"
DATASET_SUFFIX = "_Dataset"
ALPHABET_CSV = re.compile(r"^[A-Z]\.csv$", flags=re.IGNORECASE)


LEFT_EXTRA_COLUMNS = ("TILx", "TILy", "LD45x", "LD45y", "LD46x", "LD46y")
RIGHT_EXTRA_COLUMNS = ("TIRx", "TIRy", "RD45x", "RD45y", "RD46x", "RD46y")
CROSS_HAND_COLUMNS = (
    "DBTTx", "DBTTy", "DBIIx", "DBIIy", "DBMMx", "DBMMy",
    "DBRRx", "DBRRy", "DBLLx", "DBLLy",
)


def get_csv_columns():
    columns = []
    for side, name, extra_columns in (
        ("L", "Left", LEFT_EXTRA_COLUMNS),
        ("R", "Right", RIGHT_EXTRA_COLUMNS),
    ):
        for index in range(21):
            columns.extend([f"{side}x{index}", f"{side}y{index}"])
        columns.extend(extra_columns)
        columns.extend([
            f"{side}T", f"{side}I", f"{side}M", f"{side}R", f"{side}L",
            f"{name}_Orientation", f"{name}_Hand_Position",
        ])
    columns.extend(["Wx", "Wy"])
    columns.extend(CROSS_HAND_COLUMNS)
    return columns


FEATURE_COLUMNS = get_csv_columns()
LEGACY_FINGERTIP_PAIRS = ("TI", "TM", "TR", "TL", "IM", "IR", "IL", "MR", "ML", "RL")


def archived_v7_columns():
    columns = []
    for column in FEATURE_COLUMNS:
        columns.append(column)
        if column in {"LD46y", "RD46y"}:
            side = column[0]
            columns.extend(
                f"{side}D{pair}{axis}"
                for pair in LEGACY_FINGERTIP_PAIRS
                for axis in "xy"
            )
    return columns


ARCHIVED_V7_COLUMNS = archived_v7_columns()


def ask_number_of_users():
    while True:
        raw = input("How many user datasets do you want to merge? ").strip()
        try:
            count = int(raw)
        except ValueError:
            print("Enter a positive whole number, such as 2.")
            continue
        if count < 1:
            print("Enter a number greater than zero.")
            continue
        return count


def find_user_dataset(path_text):
    """Accept a V7 user directory or its nested Username_Dataset directory."""
    cleaned = path_text.strip().strip('"').strip("'").strip()
    if not cleaned:
        raise ValueError("No folder path was entered.")

    folder = Path(cleaned).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"Folder not found: {folder}")

    if folder.name.endswith(DATASET_SUFFIX):
        dataset_folder = folder
    else:
        expected = folder / f"{folder.name}{DATASET_SUFFIX}"
        if expected.is_dir():
            dataset_folder = expected
        else:
            matches = [p for p in folder.iterdir()
                       if p.is_dir() and p.name.endswith(DATASET_SUFFIX)]
            if len(matches) != 1:
                raise ValueError(
                    "Cannot uniquely locate Username_Dataset in that folder. "
                    "Provide the user folder created by Collection V7 "
                    r"(e.g. L:\Github\GestureFlow\Sayandeep)."
                )
            dataset_folder = matches[0]

    username = dataset_folder.name[:-len(DATASET_SUFFIX)]
    if not username:
        raise ValueError("Dataset folder does not contain a valid username.")
    if any(char in username for char in '<>:"/\\|?*'):
        raise ValueError("Unsafe username in dataset folder name.")
    return username, dataset_folder.resolve()


def alphabet_csv_files(dataset_folder):
    """Only A.csv ... Z.csv; ignore snapshots, backups, and unrelated files."""
    files = sorted(
        (p for p in dataset_folder.iterdir() if p.is_file() and ALPHABET_CSV.fullmatch(p.name)),
        key=lambda p: p.name.upper(),
    )
    letters = set()
    for p in files:
        label = p.stem.upper()
        if label in letters:
            raise ValueError(f"Duplicate CSV alphabet {label} in {dataset_folder}")
        letters.add(label)
    return files


def ask_user_folders(count):
    users = []
    seen_dirs = set()
    seen_names = set()
    for index in range(1, count + 1):
        while True:
            raw = input(f"Enter V7 USER folder path for user {index}/{count}: ")
            try:
                username, dataset_folder = find_user_dataset(raw)
                if not alphabet_csv_files(dataset_folder):
                    raise ValueError(f"No A.csv-Z.csv files inside {dataset_folder}")
                if dataset_folder in seen_dirs or username.casefold() in seen_names:
                    raise ValueError("This user has already been selected.")
            except (OSError, ValueError) as exc:
                print(f"Cannot use that folder: {exc}\nPlease try again.\n")
                continue
            users.append((username, dataset_folder))
            seen_dirs.add(dataset_folder)
            seen_names.add(username.casefold())
            print(f"Found: {username} -> {dataset_folder}\n")
            break
    return users


def merge_one_user(username, dataset_folder):
    """Validate and merge in memory; source CSVs remain unchanged."""
    print("=" * 70)
    print(f"User: {username}\nDataset: {dataset_folder}")
    frames = []
    counts = {}

    for path in alphabet_csv_files(dataset_folder):
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        except (OSError, UnicodeError, pd.errors.ParserError) as exc:
            raise ValueError(f"Cannot read {path}: {exc}") from exc
        if frame.empty:
            print(f"  {path.name}: empty, skipped")
            continue
        if "label" in frame.columns:
            raise ValueError(
                f"{path} already has a 'label' column. "
                "Expected a raw A.csv-Z.csv from Collection V7."
            )

        if list(frame.columns) not in (FEATURE_COLUMNS, ARCHIVED_V7_COLUMNS):
            raise ValueError(
                f"Unsupported headers in {path}. Expected the 122-column collection "
                "schema or the preceding 162-column V7 schema, in order."
            )
        frame = frame.loc[:, FEATURE_COLUMNS].copy()
        frame["label"] = path.stem.upper()
        frames.append(frame)
        counts[path.stem.upper()] = len(frame)
        print(f"  {path.name}: {len(frame)} rows -> label {path.stem.upper()}")

    if not frames:
        raise ValueError(f"No nonempty alphabet CSVs were found for {username}.")
    merged = pd.concat(frames, ignore_index=True)
    return merged, counts


def write_merged_csv(frame, output_path, *, replace_existing):
    if not replace_existing:
        with output_path.open("x", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False, na_rep="NA")
        return

    # Stage the complete CSV before replacing the previous merge.
    # If serialization fails, the existing result is still available.
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output_path.parent,
            prefix=f".{output_path.stem}_", suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            frame.to_csv(handle, index=False, na_rep="NA")
        temp_path.replace(output_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main(*, replace_existing=False):
    print("=" * 70)
    print("GESTUREFLOW - MERGE DATASET VERSION 7")
    print("One CSV per user; no Timestamp; alphabet label in the last column.")
    print("=" * 70)

    count = ask_number_of_users()
    users = ask_user_folders(count)

    # Validate all requested users before creating an output folder.
    prepared = []
    for username, dataset_folder in users:
        merged, counts = merge_one_user(username, dataset_folder)
        prepared.append((username, merged, counts))

    folder = OUTPUT_FOLDER
    outputs = [folder / f"{username}_merged.csv" for username, _, _ in prepared]
    if not replace_existing:
        for output_path in outputs:
            if output_path.exists():
                raise FileExistsError(
                    f"Merge output already exists: {output_path}. "
                    "Use --replace-existing to refresh it from the source CSVs."
                )
    folder.mkdir(exist_ok=True)
    print(f"Output folder: {folder}\n")
    for (_, merged, counts), output_path in zip(prepared, outputs):
        write_merged_csv(merged, output_path, replace_existing=replace_existing)
        print(f"Saved: {output_path}")
        print(f"  {len(merged)} samples; {len(merged.columns)} columns")
        print("  Per alphabet: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    print("\nDONE. All original videos, snapshots and alphabet CSVs remain unchanged.")
    print(f"Result folder: {folder}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge GestureFlow alphabet CSVs by user.")
    parser.add_argument(
        "--replace-existing", action="store_true",
        help="Refresh selected users' merged CSVs after re-collecting their data.",
    )
    args = parser.parse_args()
    try:
        main(replace_existing=args.replace_existing)
    except (OSError, ValueError) as exc:
        print(f"\nMERGE FAILED: {exc}")
        raise SystemExit(1)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        raise SystemExit(1)
