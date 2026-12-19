# Halden Credit: Complaint Desk Triage

## Setup

Windows PowerShell with the verified compatible runtime:

```powershell
py -3.10 -m venv .venv310
.\\.venv310\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

Set a Google AI Studio key only in the environment:

```powershell
$env:GOOGLE_API_KEY = "your-key"
$env:GOOGLE_MODEL = "gemini-3.5-flash-lite"
```

## Run

```powershell
python halden_data_pack/make_eval40.py halden_data_pack/eval_pool.csv "rkshaw2796@gmail.com" eval40.csv
python halden_project.py
python grouped_analysis.py
python llm_router.py eval40.csv
python llm_router.py eval40.csv --rescore
python llm_router.py eval40.csv --replies-only
python llm_router.py eval40.csv --gate 8441342
python hybrid_router.py
python submission_check.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

The classical pipeline is offline. The LLM commands require `GOOGLE_API_KEY`.
LLM requests are paced below Google's 15-requests-per-minute free-tier limit; a full run can take several minutes.
If routing and attacks have already run, use `--replies-only` to rerun only the JSON reply step using the saved predicted desks. `--gate` records the exact original/corrected prompt and responses for one eval-40 complaint. Do not rerun the full LLM command unless you intend to spend the full call budget again.
`--rescore` recalculates the saved LLM metrics and attack success scores without making provider calls.
`hybrid_router.py` (bonus) makes no provider calls: it reuses the saved eval-40 LLM answers and sends a complaint to the LLM only when the classical router's top probability is below 0.7.
