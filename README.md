# DoH threat detection (CSC 466)
Compare benign and tunneling-like DoH flows using observable metadata, without DNS decryption.

## Setup
Python 3.10+ recommended. From this directory:

```sh
python -m pip install -r requirements.txt
python experiment.py --demo --out demo_results
python report.py --results demo_results --output demo_report.pdf
```

The demo creates synthetic data. It is a software validation, not evidence about real DoH.

## Real experiment
1. Download CIRA-CIC-DoHBrw-2020 from https://www.unb.ca/cic/datasets/dohbrw-2020.html. Extract the Layer 2 CSV files into `data/` (not Layer 1 or PCAP files).
2. Run (adjust filenames to match your download):

```sh
python experiment.py --data data/l2-benign.csv data/l2-malicious.csv --out results
python report.py --results results --output final_report.pdf
```

A combined Layer 2 CSV can also be passed as the sole `--data` argument. CSV files must include `Label` with Benign/Malicious values and the four byte/rate fields. Optional features are selected from the explicit allowlist in experiment.py. The official CSV schema has not been tested here. Do not relabel non-DoH data as benign. Keep real data out of Git unless you have checked the dataset license and included required attribution.

## Design
A stratified 75/25 split follows exact feature-vector deduplication. Medians and thresholds are learned from training only. The baseline uses the 99th percentile of benign training bytes/rates. The decision tree and random forest have bounded depths and balanced class weights. Metrics include accuracy, precision, recall, false positive rate, confusion counts, and median batch prediction time per flow. Outputs include input hashes, features, class counts, thresholds, predictions, metrics, feature medians, and figures. The PDF generator reads these outputs rather than hardcoding results. Timing is machine-dependent and excludes extraction and preprocessing. Random flow splitting is not a guarantee of independent capture sessions.

## Files
- `experiment.py`: loading, preprocessing, models, evaluation and plotting
- `report.py`: generate a PDF from a completed experiment
- `test_experiment.py`: small automated checks
- `demo_results/`: measured synthetic validation artifacts
- `requirements.txt`: dependencies

## References
- Hoffman and McManus, RFC 8484 (2018), https://www.rfc-editor.org/rfc/rfc8484
- Canadian Institute for Cybersecurity, CIRA-CIC-DoHBrw-2020 (official dataset page above), including DoHMeter feature extractor.
- MontazeriShatoori et al., Detection of DoH Tunnels Using Time-Series Classification of Encrypted Traffic (2020), DOI: 10.1109/DASC-PICOM-CBDCOM-CYBERSCITECH49142.2020.00026.
