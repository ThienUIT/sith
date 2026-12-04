"""Build the recorded native NNLS implementation in the current run directory."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    target = Path(sys.argv[1]).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("coordinate_descent.c")
    if os.name == "nt":
        if not shutil.which("cl"):
            program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            vcvars = sorted((program_files / "Microsoft Visual Studio").glob("*/**/VC/Auxiliary/Build/vcvars64.bat"))
            if not vcvars:
                raise SystemExit("MSVC cl.exe is required. Use an x64 Visual Studio Developer Command Prompt.")
            subprocess.run(f'call "{vcvars[-1]}" && cl /nologo /O2 /fp:precise /LD "{source}" /link /OUT:"{target}"',
                           cwd=target.parent, shell=True, check=True)
            return
        command = ["cl", "/nologo", "/O2", "/fp:precise", "/LD", str(source), "/link", f"/OUT:{target}"]
    else:
        command = ["cc", "-O2", "-fPIC", "-shared", str(source), "-o", str(target), "-lm"]
    subprocess.run(command, cwd=target.parent, check=True)


if __name__ == "__main__":
    main()
