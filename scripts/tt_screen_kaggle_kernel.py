"""Kaggle CPU kernel for scripts/tt_screen.py: one fold, both seeds, one partition and plan. Same code commit, same
plan and the same fixed noise draws as the VM (the draw is keyed on clip and stress only)."""
import glob, json, os, subprocess, sys, shutil
FOLD, PARTITION, PLAN, TAKES = int("__FOLD__"), "__PARTITION__", "__PLAN__", "__TAKES__"
def find(test, depth=6):
    for top, folders, files in os.walk("/kaggle/input", followlinks=True):
        if top.count(os.sep) - 2 > depth:
            folders[:] = []
            continue
        hit = test(top, folders, files)
        if hit:
            return hit
for top, folders, files in os.walk("/kaggle/input", followlinks=True):
    if top.count(os.sep) <= 5:
        print("mounted:", top, folders[:5], files[:5], flush=True)
root = find(lambda top, folders, files: top if "psl_sentence_bank.jsonl" in files and "code" in folders else None)
pose_root = find(lambda top, folders, files: top if os.path.basename(top) == "psl" and "signer01" in folders else None)
pose_root = os.path.dirname(pose_root)
print("bundle", root, "poses", pose_root, "code commit c91393d (bundle version 2)", flush=True)
work = "/kaggle/working"
shutil.copytree(f"{root}/code", f"{work}/code", dirs_exist_ok=True)
jobs = []
if PLAN == "choice:all":                             # test step: plain and the frozen winner only, clean (all clips) and stresses (2 takes)
    choice = json.load(open(f"{root}/tt_screen_choice.json"))
    fixes = ["plain"] + ([choice["winner"]] if choice["winner"] != "plain" else [])
    print("frozen winner", choice["winner"], flush=True)
    stresses = ["jitter_0.03", "keep_1_of_2", "keep_1_of_3", "rotate_10", "rotate_-10", "rotate_15", "rotate_-15"]
    jobs.append((",".join(f"clean:{f}" for f in fixes), "clean", "all"))
    jobs.append((",".join(f"{s}:{f}" for s in stresses for f in fixes), "stress", "2"))
else:
    jobs.append((PLAN, PLAN, TAKES))
runs = {f"seed{s}_fold{FOLD}": {"seed": s, "fold": FOLD, "run_folder": f"{root}/runs/seed{s}_fold{FOLD}",
                                "rule_file": f"{root}/rules/rejection_calibration_stable_seed{s}_fold{FOLD}.json"} for s in (1, 2)}
json.dump({"runs": runs}, open(f"{work}/runs.json", "w"), indent=1)
import torch; print("torch", torch.__version__, "cpus", os.cpu_count(), "jobs", jobs, flush=True)
for plan, tag, takes in jobs:
    command = [sys.executable, "scripts/tt_screen.py", "run", "--runs", f"{work}/runs.json", "--partition", PARTITION, "--plan", plan,
               "--tag", f"{tag}_fold{FOLD}", "--manifest", f"{root}/psl_previous.jsonl", "--sentence-bank", f"{root}/psl_sentence_bank.jsonl",
               "--pose-root", pose_root, "--output", f"{work}/out", "--workers", str(os.cpu_count() or 4)]
    if takes != "all":
        command += ["--takes-per-sentence", takes]
    subprocess.run(command, cwd=f"{work}/code", check=True)
shutil.rmtree(f"{work}/code")
print("DONE", flush=True)
