"""
main.py
=======
One-command pipeline runner:
  python main.py

Runs preprocessing → model training → visualization in sequence.
"""

import subprocess, sys, time

steps = [
    ("Data Preprocessing",  "data_preprocessing.py"),
    ("Model Training",       "train_models.py"),
    ("Visualization",        "visualize.py"),
]

print("=" * 55)
print("  Predictive Analytics Pipeline")
print("=" * 55)

for i, (label, script) in enumerate(steps, 1):
    print(f"\n[{i}/{len(steps)}] Running: {label} …")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"  ❌  {script} failed (exit code {result.returncode})")
        sys.exit(1)
    print(f"  ⏱  Done in {elapsed:.1f}s")

print("\n" + "=" * 55)
print("  ✅  Pipeline complete!")
print("  📁  Outputs saved to: outputs/")
print("=" * 55)
