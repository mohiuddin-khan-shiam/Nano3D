# Datasets & VAD-Binary Benchmark

All constituent public datasets and the unified class-balanced **VAD-Binary** benchmark (4,534 clips: 2,267 Normal, 2,267 Anomaly) are hosted on Kaggle for direct cloud reproducibility:

| Dataset | Kaggle Link | Raw Videos | Primary Scenario |
| :--- | :--- | :---: | :--- |
| **VAD-Binary (Unified)** | [smmohiuddinkhanshiam/vad-binary](https://www.kaggle.com/datasets/smmohiuddinkhanshiam/vad-binary) | 4,534 (balanced) | Unified multi-domain binary benchmark |
| **UCF-Crime** | [smmohiuddinkhanshiam/ucf-crime](https://www.kaggle.com/datasets/smmohiuddinkhanshiam/ucf-crime) | 1,900 | Real-world surveillance crimes |
| **XD-Violence** | [smmohiuddinkhanshiam/xd-violence](https://www.kaggle.com/datasets/smmohiuddinkhanshiam/xd-violence) | 3,330 (4,754 orig.) | Multi-scene violence detection |
| **RWF-2000** | [smmohiuddinkhanshiam/rwf-2000](https://www.kaggle.com/datasets/smmohiuddinkhanshiam/rwf-2000) | 2,000 | Real-world fight surveillance |
| **UBI-Fights** | [smmohiuddinkhanshiam/ubi-fights](https://www.kaggle.com/datasets/smmohiuddinkhanshiam/ubi-fights) | 1,000 | Outdoor fight scenarios |
| **SCVD** | [smmohiuddinkhanshiam/scvd-dataset](https://www.kaggle.com/datasets/smmohiuddinkhanshiam/scvd-dataset) | 481 | Campus violence detection |

## Curation Pipeline (`create_vad_binary.ipynb`)
1. **Content Deduplication:** 1-MB MD5 hash probing removes exact byte duplicates across repositories.
2. **Stream Integrity Validation:** Filters unreadable or truncated clips with fewer than 16 decodable frames.
3. **Provenance-Preserving Standardization:** Uniform ASCII naming (`MD_Binary_<Class>_<SourceTag>_<Index>`).
4. **Class Balancing & Partitioning:** Stratified balancing (seed = 42) into 2,267 Normal and 2,267 Anomaly clips, partitioned 80% train / 10% validation / 10% test.
5. **Clip Representation:** 16 uniformly sampled RGB frames resized to `224 x 224` and normalized to `[0, 1]`.
