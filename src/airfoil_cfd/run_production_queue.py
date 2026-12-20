import subprocess
from cases import ALL_CASES
import sys

def main():
    cases = list(ALL_CASES.keys())
    print(f"Starting production queue for cases: {cases}")
    
    for case_id in cases:
        print(f"==================================================")
        print(f"Running Case: {case_id} on medium grid")
        print(f"==================================================")
        
        # We DO NOT use --dev because this is the production queue
        cmd = ["python3", "main.py", "--case", case_id, "--grid", "medium"]
        
        try:
            # We use check=False so that if one case fails (e.g. divergence), we still run the others.
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                print(f"Case {case_id} exited with code {result.returncode}. (Expected due to divergence)")
        except Exception as e:
            print(f"Error running {case_id}: {e}")

if __name__ == "__main__":
    main()
