#!/usr/bin/env bash
set -euo pipefail

# Defaults (can be overridden by flags)
HF_USERNAME_DEFAULT="mkieffer"
HF_REPO_NAME_DEFAULT="MedEthicsQA"
PRIVATE_DEFAULT="false"

HF_USERNAME="$HF_USERNAME_DEFAULT"
HF_REPO_NAME="$HF_REPO_NAME_DEFAULT"
PRIVATE="$PRIVATE_DEFAULT"

usage() {
  cat <<'EOF'
Usage: ./run.sh [--username <HF_USERNAME>] [--repo <HF_REPO_NAME>] [--private <true|false>]

Examples:
  ./run.sh
  ./run.sh --username mkieffer --repo MedEthicsQA --private true
EOF
}

# simple long-flag parser
while [[ $# -gt 0 ]]; do
  case "$1" in
    --username)
      HF_USERNAME="${2:-}"; shift 2 ;;
    --repo|--reponame|--repo-name)
      HF_REPO_NAME="${2:-}"; shift 2 ;;
    --private)
      PRIVATE="${2:-}"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage; exit 1 ;;
  esac
done

# Normalize PRIVATE to lowercase
PRIVATE="$(echo "$PRIVATE" | tr '[:upper:]' '[:lower:]')"
if [[ "$PRIVATE" != "true" && "$PRIVATE" != "false" ]]; then
  echo "Error: --private must be 'true' or 'false' (got '$PRIVATE')" >&2
  exit 1
fi

# Create data directory if it doesn't exist
mkdir -p data

# Download and extract MedEthicsQA_open.zip if the extracted file doesn't exist
if [ ! -f "data/MedEthicsQA_open.json" ]; then
  echo "Downloading MedEthicsQA_open.zip..."
  curl -L -o "data/MedEthicsQA_open.zip" "https://raw.githubusercontent.com/JianhuiWei7/MedEthicsQA/refs/heads/main/MedEthicsQA_open.zip"
  echo "Extracting MedEthicsQA_open.zip..."
  unzip -o "data/MedEthicsQA_open.zip" -d data/
  echo "Removing MedEthicsQA_open.zip..."
  rm "data/MedEthicsQA_open.zip"
else
  echo "MedEthicsQA_open.json already exists, skipping download."
fi

# Download MedEthicsQA_MCQ.json if not already present
if [ ! -f "data/MedEthicsQA_MCQ.json" ]; then
  echo "Downloading MedEthicsQA_MCQ.json..."
  curl -L -o "data/MedEthicsQA_MCQ.json" "https://raw.githubusercontent.com/JianhuiWei7/MedEthicsQA/refs/heads/main/MedEthicsQA_MCQ.json"
else
  echo "MedEthicsQA_MCQ.json already exists, skipping download."
fi

echo "Downloads complete."

# Run the uploader, forwarding the args
python3 upload_to_hf.py \
  --hf_username "$HF_USERNAME" \
  --hf_repo_name "$HF_REPO_NAME" \
  --private "$PRIVATE"
