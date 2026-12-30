# Dataset Documentation

## Verified datasets

| Dataset | File format | Local row count | Binary label |
|---|---|---:|---|
| BoT-IoT | Parquet | 7,509,984 | `attack` |
| CIC-DDoS2019 | CSV | 431,371 | `Class` |
| CIC-IDS2017 | Three CSV files | 587,144 | `Label` |
| CICIOT2023 | Three Parquet splits | 1,342,314 | `label` |
| CSE-CIC-IDS2018 | CSV | 3,155,891 | `label` |
| ToN-IoT | CSV | 211,043 | `label` |

## Dataset identity

Local schema evidence supports the named dataset folders. Dataset descriptions and official source pages:

- [CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html)
- [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html)
- [BoT-IoT](https://research.unsw.edu.au/projects/bot-iot-dataset)
- [ToN-IoT](https://research.unsw.edu.au/projects/toniot-datasets)
- [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html)

The local files have not been independently matched to official release manifests or checksums. The current workspace has one CIC-DDoS2019 CSV, three CIC-IDS2017 CSVs, and one CSE-CIC-IDS2018 CSV; these may be subsets or consolidated variants of the upstream distributions. Exact release provenance and the source pages' redistribution terms must be confirmed before public redistribution.

## Common BoT-IoT and CIC-DDoS2019 features

The project uses ten semantically aligned features:

`flow_duration`, `forward_packets`, `backward_packets`, `total_packets`,
`forward_bytes`, `backward_bytes`, `total_bytes`, `packet_rate`,
`byte_rate`, and `protocol`.

Units are converted where source and target fields differ. For example, CIC-DDoS2019 flow duration is converted from microseconds to seconds.

## Data integrity

- Raw datasets are read-only.
- Missing, infinite, duplicate, and invalid values are recorded.
- CIC-IDS2017 CSV files contain missing and infinite values.
- CSE-CIC-IDS2018 and CICIOT2023 contain substantial exact duplicate records within their source files.
- Duplicate records were not silently removed from raw files.
