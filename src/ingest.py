import io
import json
import os
import re
import urllib.request
import zipfile
import pandas as pd
import logging

logging.basicConfig(
    filename="app.log",
    encoding="utf-8",
    filemode="a",
    format="{asctime} - {levelname} - {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M",
    level=logging.INFO,)

extract_dir = "./sms_spam_data"
headers = {"User-Agent": "Mozilla/5.0"}

# 1. Check UCI's dataset files API endpoint first, then fallback to scraping the .zip URL from the page
zip_url = None
api_files_url = "https://archive.ics.uci.edu/api/dataset/228/files"

try:
  req = urllib.request.Request(api_files_url, headers=headers)
  with urllib.request.urlopen(req) as resp:
    files_data = json.loads(resp.read().decode("utf-8"))
    # Look for any .zip download link in the JSON response
    matches = re.findall(r'https://[^\s"\']+\.zip', json.dumps(files_data))
    if matches:
      zip_url = matches[0]
except Exception:
  pass

# Fallback: Extract the static .zip URL directly from the dataset webpage HTML
if not zip_url:
  page_url = "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
  req = urllib.request.Request(page_url, headers=headers)
  with urllib.request.urlopen(req) as resp:
    html = resp.read().decode("utf-8", errors="ignore")
    # Match either full https URL or relative /static/public/... path
    full_match = re.search(
        r'(https://archive\.ics\.uci\.edu/static/public/228/[^"\'\s<>]+\.zip)',
        html,
    )
    rel_match = re.search(r'(/static/public/228/[^"\'\s<>]+\.zip)', html)
    if full_match:
      zip_url = full_match.group(1)
    elif rel_match:
      zip_url = f"https://archive.ics.uci.edu{rel_match.group(1)}"

if not zip_url:
  raise RuntimeError("Could not locate a .zip download URL for dataset 228.")

print(f"Downloading from: {zip_url}")

zip_req = urllib.request.Request(zip_url, headers=headers)
with urllib.request.urlopen(zip_req) as zip_resp:
  with zipfile.ZipFile(io.BytesIO(zip_resp.read())) as zip_ref:
    with zip_ref.open("SMSSpamCollection") as raw_file:
      df = pd.read_csv(
          raw_file, sep="\t", header=None, names=["label", "message"]
      )

try:
    df.to_csv("data/sms_spam_collection.csv", index=False)
    logging.info(f"Saved {len(df)} rows to sms_spam_collection.csv")
except Exception:
    logging.error("csv failed to generate")