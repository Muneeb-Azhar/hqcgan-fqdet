# Runs every pre-registered step in order (PROTOCOL Sections 7-8). Each step is resumable; a failed step stops the chain.
$ErrorActionPreference = "Continue"
function Step($name, $cmd) {
    "`n===== $name  $(Get-Date -Format o)" | Out-File chain.log -Append -Encoding utf8
    Invoke-Expression "$cmd *>> chain.log"
    if ($LASTEXITCODE -ne 0) { "STEP FAILED: $name (exit $LASTEXITCODE)" | Out-File chain.log -Append -Encoding utf8; exit 1 }
}
Step "main experiment, seeds 0-9"       "python -u run.py --size 128 --n 4 --heads Q C Qnoent LP"
Step "qubit study n=2"                  "python -u run.py --size 128 --n 2 --heads Q C"
Step "qubit study n=6"                  "python -u run.py --size 128 --n 6 --heads Q C"
Step "qubit study n=8"                  "python -u run.py --size 128 --n 8 --heads Q C"
Step "training-set-size study"          "python -u run.py --size 128 --n 4 --heads Q C LP --k 16 64 256 1024"
Step "64-px feature extraction"         "python -u extract.py --size 64"
Step "image-size study (64 px)"         "python -u run.py --size 64 --n 4 --heads Q C LP"
"`n===== ALL STEPS DONE  $(Get-Date -Format o)" | Out-File chain.log -Append -Encoding utf8
