from pathlib import Path
import shutil
import argparse
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description="Create an isolated copy for the original flat-directory scripts")
parser.add_argument("folder",help="Name for a new directory in runs/")
name=parser.parse_args().folder
if not name or Path(name).name!=name or name in (".","..") or ":" in name:
    parser.error("Use a single directory name")
dest=root/"runs"/name
dest.mkdir(parents=True,exist_ok=False)
for folder in ("src","results","checkpoints","data","logs","checksums"):
    for p in (root/folder).rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            if (dest/p.name).exists():raise FileExistsError(p.name)
            shutil.copy2(p,dest/p.name)
print(dest)
