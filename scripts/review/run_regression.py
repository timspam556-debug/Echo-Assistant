"""Run the supported non-training test collection in isolated subprocesses."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]

def main():
    failed = []
    with tempfile.TemporaryDirectory() as directory:
        env = os.environ.copy()
        env.update(QT_QPA_PLATFORM='offscreen',
                   ECHO_AI_GUI_SETTINGS=str(Path(directory)/'settings.ini'),
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        for folder in ('review', 'data', 'echo_dataset_editor'):
            tests = sorted((ROOT/'scripts'/folder).glob('test_*.py'))
            if not tests:
                failed.append(f'No test modules in scripts/{folder}')
                continue
            for test in tests:
                name = str(test.relative_to(ROOT))
                print('RUN', name, flush=True)
                try:
                    rc = subprocess.run([sys.executable, str(test)], cwd=ROOT,
                                        env=env, timeout=180).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
                print('RESULT', rc, name, flush=True)
                if rc:
                    failed.append(name)
    print('FAILED:', failed, flush=True)
    return bool(failed)

if __name__ == '__main__':
    sys.exit(main())
