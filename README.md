# AIS Trajectory Analysis

利用大規模 AIS 船舶軌跡資料進行非監督式異常偵測，從大量航行軌跡中找出具有不尋常動態行為的 trajectory segments。

目前版本以 **NOAA 2018-01-01 AIS 資料**完成完整流程，Final model 為：

**Dynamic Behavior Anomaly Detection V3**

模型主要分析船舶的速度變化、加速度、航向變化、轉向速率，以及 AIS 回報速度與位置推算速度之間的差異，再結合 Isolation Forest 與 Local Outlier Factor 進行 anomaly ranking。

---

## 專題目前做到什麼？

目前已完成從原始 AIS 資料到 Final V3 異常排名與實驗驗證的完整流程：

```text
Raw NOAA AIS
      ↓
Data Cleaning
      ↓
Vessel Selection
      ↓
Trajectory Construction
      ↓
Trajectory Segmentation
      ↓
Dynamic Feature Engineering
      ↓
Isolation Forest + LOF
      ↓
Ensemble Anomaly Ranking
      ↓
Sensitivity Analysis
      ↓
Blinded Review
```

目前使用單日資料作為完整實驗版本，後續再評估擴充到第二天或多日 AIS 資料。

---

## Dataset

本次實驗使用 2018 年 1 月 1 日的 NOAA AIS Vessel Traffic Data。

| 處理階段                     |       資料量 |
| ------------------------ | --------: |
| Raw NOAA AIS records     | 7,241,776 |
| Candidate MMSI           |     9,736 |
| Cleaned AIS records      | 7,049,999 |
| Research vessels         |     9,688 |
| Research trajectory rows | 7,022,412 |
| Trajectory segments      |    20,981 |
| Model-eligible segments  |    13,035 |

最後共有 **13,035 個 trajectory segments** 進入 Final V3 anomaly detection。

![AIS data processing](reports/figures/final_v3/01_pipeline_point_counts.png)

---

## Final V3

Final V3 的重點不是直接看船「跑多快」，而是分析一段軌跡中的**動態變化**。

共使用 13 個 features，主要分成：

* SOG change
* acceleration
* course change
* turn rate
* SOG variability
* implied speed variability
* reported / implied speed disagreement

### Feature preprocessing

```text
13 Dynamic Features
        ↓
log1p
        ↓
Median Imputation
        ↓
RobustScaler
```

AIS Class A 與 Class B 分開建模：

| AIS Class | Segments |
| --------- | -------: |
| Class A   |    9,163 |
| Class B   |    3,872 |
| Total     |   13,035 |

### Anomaly detection

Final V3 同時使用：

* Isolation Forest
* Local Outlier Factor（LOF）

Isolation Forest 使用：

```text
n_estimators = 500
random_state = 42
```

LOF 最後使用：

```text
n_neighbors = 100
```

兩個模型各自在 AIS class 內產生 anomaly percentile，再取平均：

```text
ensemble_anomaly_percentile
=
(IF percentile + LOF percentile) / 2
```

因此模型輸出是 **anomaly ranking**，而不是直接將船舶分類為正常或異常。

---

## 為什麼 LOF 最後使用 k = 100？

本專題另外測試：

```text
k = 35
k = 100
k = 200
```

並比較全部 13,035 個 segments 的排名相關性，以及 Top-20 / Top-100 anomaly candidates 的重疊程度。

| 比較                 |   Spearman | Top-20 overlap | Top-100 overlap |
| ------------------ | ---------: | -------------: | --------------: |
| k=35 vs k=100      |     0.8675 |         5 / 20 |        35 / 100 |
| **k=100 vs k=200** | **0.9293** |    **18 / 20** |    **84 / 100** |
| k=35 vs k=200      |     0.7859 |         5 / 20 |        26 / 100 |

k=100 與 k=200 的 anomaly ranking 已經有較高的一致性，因此 Final V3 保留 **k=100**。

這裡的結果代表排名穩定度，不代表 k=100 被證明具有最高的 anomaly detection accuracy。

---

## V1 → V2 → V3

模型開發過程共整理成三個版本：

### V1 — Baseline

先建立完整 anomaly detection baseline，確認多船 trajectory segments 可以進行 Isolation Forest + LOF ranking。

### V2 — Behavior Model

開始調整與船舶行為相關的特徵，希望降低只因絕對速度、距離等數值特殊而產生的高排名案例。

### V3 — Dynamic Behavior Model

Final V3 將重點轉到：

> 船舶的運動狀態如何隨時間改變。

包括速度變化、加速度、航向變化、turn rate 與 reported / implied speed disagreement。

---

## V1 / V2 / V3 Ranking Comparison

Final V3 與前兩個版本的 Top-N anomaly ranking 差異如下：

| 比較       | Top-20 overlap | Top-100 overlap |
| -------- | -------------: | --------------: |
| V1 vs V3 |         1 / 20 |        21 / 100 |
| V2 vs V3 |         0 / 20 |        17 / 100 |

可以看到 V3 對排名前段的內容產生了明顯改變。

![V1 V2 V3 overlap](reports/figures/final_v3/05_v1_v2_v3_topn_overlap.png)

---

## Known False-Positive-Like Cases

開發 V1 / V2 時曾保留 6 個高排名但需要進一步檢查的案例，並追蹤它們在 V3 中的排名變化：

| Segment ID       | V1 |  V2 | Final V3 |
| ---------------- | -: | --: | -------: |
| `249324000_0008` |  3 |   1 |     5295 |
| `367098340_0001` |  2 |   5 |     1013 |
| `366943960_0001` | 11 |   6 |      285 |
| `367101920_0001` |  6 | 176 |      552 |
| `367719710_0001` | 23 |   2 |     2341 |
| `367719710_0002` | 41 |   4 |       45 |

其中 5 個案例在 V3 中明顯往排名後段移動，但仍有 1 個案例保持相對高排名。

因此 Final V3 降低了部分前面版本觀察到的問題案例，但並沒有完全消除 false-positive-like behavior。

![Known false positive rank shift](reports/figures/final_v3/04_known_false_positive_rank_shift.png)

---

## Dynamic Blinded Review

Final V3 另外完成 60-case dynamic blinded review。

案例分別取自：

* high anomaly-ranking region：20 cases
* middle ranking region：20 cases
* low anomaly-ranking region：20 cases

review 過程不直接顯示 anomaly group、anomaly score、MMSI、船名或 vessel type。

判讀時除了軌跡之外，也檢查：

* reported SOG
* implied speed
* SOG change
* acceleration
* course change
* turn rate

### Review results

| Group  | IRREGULAR | PLAUSIBLE |   NORMAL |
| ------ | --------: | --------: | -------: |
| TOP    |   **70%** |       25% |       5% |
| MIDDLE |       25% |       20% |      55% |
| BOTTOM |        0% |        0% | **100%** |

資料品質：

| Group  |   CLEAN | ARTIFACT |
| ------ | ------: | -------: |
| TOP    | **90%** |      10% |
| MIDDLE |     45% |      55% |
| BOTTOM |      0% | **100%** |

![Dynamic behavior blinded review](reports/figures/final_v3/02_dynamic_behavior_review.png)

這項結果顯示 Final V3 的高 anomaly-ranking 區域較集中出現具有不尋常動態行為的案例，而低排名區域在本次 review 中全部被判讀為 normal。

> **注意：這是 AI-assisted blinded qualitative review，不是人工建立的 ground-truth dataset，因此不能將 70% IRREGULAR 解讀為 70% detection accuracy。**

---

## Project Structure

```text
AIS_Trajectory_Analysis/
│
├── configs/
├── data/
├── docs/
│   └── methods_results_v3.md
│
├── models/
├── notebooks/
├── outputs/
├── reports/
│   ├── figures/
│   │   └── final_v3/
│   └── tables/
│
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   ├── models/
│   ├── utils/
│   └── visualization/
│
├── tests/
├── environment.yml
└── README.md
```

比較完整的方法、實驗設計與結果整理放在：

```text
docs/methods_results_v3.md
```

---

## Environment

目前開發環境：

```text
Python 3.11
Conda environment: ais-project
```

主要套件包括：

* pandas
* NumPy
* SciPy
* scikit-learn
* matplotlib
* Plotly
* PyArrow
* GeoPandas
* Shapely
* PyProj
* Folium

建立環境：

```bash
conda env create -f environment.yml
conda activate ais-project
```

---

## Reproduce Final Evaluation

重新產生 Final V3 Results figures / tables：

```bash
python src/evaluation/final_results_v3.py
```

重新計算 LOF sensitivity results：

```bash
python src/evaluation/lof_sensitivity_v3.py
```

輸出主要位於：

```text
reports/figures/final_v3/
reports/tables/
```

---

## Current Limitations

目前版本仍有幾個限制：

1. 完整實驗目前只使用 2018-01-01 單日 AIS 資料。
2. 沒有正式 ground-truth trajectory anomaly labels。
3. blinded review 為 AI-assisted review，不能取代人工專家標註。
4. AIS 資料品質問題仍可能影響 dynamic features。
5. anomaly score 代表與一般運動行為的差異，不代表危險、違法或真實海事事件。

因此目前 Final V3 的定位是：

> **Large-scale AIS trajectory anomaly candidate ranking system**

而不是自動判定真實異常事件的分類器。

---

## Next Steps

目前模型本身先不繼續修改，下一階段會以專題展示與驗證為主：

* Professor demonstration version
* Final project report
* Results / methodology visualization
* Multi-day AIS validation
* Cross-day ranking stability analysis

之後再利用第二天或多日 AIS 資料測試 Final V3 在不同日期上的穩定性。
