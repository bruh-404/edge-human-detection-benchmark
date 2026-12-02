import subprocess
import sys
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parent

PLOT_SCRIPTS = [
    "plot_dataset_stats.py",
    "plot_pr_curves.py",
    "plot_pretrained_vs_retrained.py",
    "plot_f1_confidence.py",
    "plot_fp_analysis.py",
    "plot_detection_outcomes.py",
    "plot_speed_accuracy_pareto.py",
    "plot_fps_heatmap.py",
    "plot_qualitative_samples.py",
    "plot_top_fp_audit.py",
]


def main():
    for script_name in PLOT_SCRIPTS:
        script_path = SCRIPTS_DIR / script_name
        print(f"Running {script_name} ...", flush=True)
        subprocess.run([sys.executable, str(script_path)], check=True)
    print("All plots generated successfully.", flush=True)


if __name__ == "__main__":
    main()
