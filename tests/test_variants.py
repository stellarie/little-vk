"""shaders/variants.txt is what shaders/gen_variants.py writes now, so the table and the file cannot drift."""
import shutil
import subprocess
import sys
from pathlib import Path

SHADERS = Path(__file__).resolve().parents[1] / "shaders"


def test_variants_txt_matches_gen_variants(tmp_path):
    # The script writes next to itself, so a copy in tmp_path leaves the real file alone.
    script = Path(shutil.copy(SHADERS / "gen_variants.py", tmp_path))
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    # read_text folds CRLF and LF, which differ between a Windows checkout and the repository.
    assert (tmp_path / "variants.txt").read_text() == (SHADERS / "variants.txt").read_text()
