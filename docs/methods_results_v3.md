# AIS 船舶軌跡分析

## Final V3 方法與實驗結果

## 1. 專題目標

這個專題主要利用自動識別系統（Automatic Identification System, AIS）的船舶軌跡資料，分析船舶在航行過程中的行為，並嘗試從大量軌跡資料中找出比較不尋常的航行片段。

AIS 資料本身沒有直接標示哪些軌跡屬於「正常」或「異常」，因此這個專題沒有採用一般監督式分類的方式，而是使用非監督式異常偵測（unsupervised anomaly detection）。模型根據每一段船舶軌跡的運動特徵計算異常程度，再依照結果進行 anomaly ranking。

因此，目前系統的目標並不是直接判定某一艘船是否真的發生異常事件，而是從大量 AIS 軌跡中先篩選出值得進一步查看的 trajectory segments。

模型輸出的結果應解讀為：

**異常候選軌跡的優先排序**

而不是：

**正常／異常事件的二元分類結果**

模型開發過程共經過 V1、V2 與 V3 三個主要版本。目前最後保留的版本為：

**Dynamic Behavior Anomaly Detection V3**

V3 的主要方向是不再只注意船速、距離或軌跡長度等絕對數值，而是改成分析船舶在一段時間內的速度變化、加速度、航向變化、轉向速率，以及 AIS 回報速度與位置推算速度之間的差異。

---

## 2. AIS 資料來源

本專題目前使用 NOAA 提供的歷史 AIS Vessel Traffic Data，實驗日期為：

**2018 年 1 月 1 日**

NOAA Digital Coast 的 Vessel Traffic Data 主要來自美國海岸防衛隊（U.S. Coast Guard）的 Automatic Identification System。AIS 會記錄船舶的位置、時間、航速、航向與部分船舶資訊，可用來重建船舶在一段時間內的航行軌跡。

本次使用的原始資料共有：

**7,241,776 筆 AIS records**

由於原始 AIS 資料並不是每一筆都適合直接拿來做軌跡分析，因此後續還經過資料清理、船舶篩選、軌跡建立、trajectory segmentation 與 model eligibility filtering。

目前這個階段先使用單日資料完成整套模型與驗證流程。等單日版本的模型、報告與展示整理完成後，再評估擴充第二天或多日 AIS 資料，測試模型在不同日期上的穩定性。

---

## 3. 資料處理流程

原始 AIS 資料不能直接送進異常偵測模型，因此整體前處理流程分成：

```text
Raw AIS Data
      ↓
Data Cleaning
      ↓
Vessel Selection
      ↓
Trajectory Construction
      ↓
Trajectory Segmentation
      ↓
Model Eligibility Filtering
      ↓
Dynamic Feature Engineering
      ↓
Anomaly Detection
```

### 3.1 原始 AIS 資料

2018 年 1 月 1 日的原始 NOAA AIS 資料共有：

**7,241,776 筆資料**

資料中包含大量不同船舶的 AIS messages，因此首先依照 MMSI 與 timestamp 進行整理，使同一艘船的紀錄依時間順序排列。

### 3.2 資料清理

原始 AIS 資料中可能存在缺漏值、不合理座標或其他無法直接用於軌跡分析的紀錄，因此先進行基本資料清理。

完成清理後剩下：

**7,049,999 筆 AIS records**

相較於原始的 7,241,776 筆資料，大部分 AIS records 仍被保留下來。

### 3.3 船舶篩選

資料清理之後，再依照專題設定的條件建立候選船舶資料集。

一開始共有：

**9,736 個 Candidate MMSI**

完成研究船舶篩選後，最後保留：

**9,688 艘 Research vessels**

這些船舶所包含的 AIS trajectory data 共有：

**7,022,412 筆 Research trajectory rows**

後續的 trajectory construction、segmentation 與 anomaly detection 都以這一批資料作為主要研究資料集。

### 3.4 軌跡建立與切分

同一艘船在一天內不一定只會形成一段完整且連續的軌跡。

如果兩筆 AIS messages 之間的時間差過大，直接把兩個位置連接成同一段軌跡，可能會造成不合理的距離、速度或航行狀態。

因此在建立軌跡後，還需要依照資料連續性進行 trajectory segmentation。

完成切分後，共得到：

**20,981 個 trajectory segments**

後續的 feature engineering 與 anomaly detection 都是以 trajectory segment 為基本單位，而不是直接針對單一 AIS point 做異常判斷。

### 3.5 Model Eligibility

不是所有 trajectory segments 都具有足夠的資訊計算 dynamic features。

例如 segment point 數不足，或有效 SOG、COG、時間間隔資訊不足時，即使可以建立軌跡，也不適合計算速度變化、加速度與轉向等統計量。

因此在進入 Final V3 前，再進行 model eligibility filtering。

最後符合模型條件的共有：

**13,035 個 trajectory segments**

目前完整的資料量變化如下：

| 處理階段                     |       資料量 |
| ------------------------ | --------: |
| Raw NOAA AIS records     | 7,241,776 |
| Candidate MMSI           |     9,736 |
| Cleaned AIS records      | 7,049,999 |
| Research vessels         |     9,688 |
| Research trajectory rows | 7,022,412 |
| Trajectory segments      |    20,981 |
| Model-eligible segments  |    13,035 |

因此 Final V3 最後實際分析的是：

**13,035 個 trajectory segments**

---

## 4. Dynamic Behavior 特徵設計

Final V3 共使用 **13 個 dynamic behavior features**。

這個版本的主要想法是：

> 不只看船「跑多快」，而是看一段軌跡中的運動狀態「怎麼改變」。

13 個 features 可以分成速度、加速度、航向、轉向速率、推算速度變異，以及 AIS 回報速度與位置推算速度差異等幾類。

### 4.1 航速變化

AIS 中的 SOG（Speed Over Ground）表示船舶對地速度。

為了觀察一段軌跡中速度是否穩定，計算相鄰 AIS points 之間的 SOG change。

使用：

* `median_abs_sog_change_knots`
* `p95_abs_sog_change_knots`
* `sog_iqr_knots`

`median_abs_sog_change_knots` 用來表示一般情況下相鄰 AIS points 的速度變化程度。

`p95_abs_sog_change_knots` 則比較容易反映少數較大的速度變化。

`sog_iqr_knots` 使用 interquartile range（IQR）描述整段 segment 內 SOG 的離散程度。

### 4.2 加速度

如果只比較兩個 AIS points 的速度差，並沒有考慮兩筆資料相隔多久。

因此另外將速度變化加入 elapsed time，建立 acceleration-related features：

* `median_abs_acceleration_knots_per_min`
* `p95_abs_acceleration_knots_per_min`

這兩項特徵可以幫助模型觀察船舶是否在短時間內出現較大的速度變化。

### 4.3 航向變化

除了速度之外，船舶的轉向行為也是重要的動態資訊。

利用 COG（Course Over Ground）計算相鄰 AIS points 的最小角度差，建立：

* `median_course_change_deg`
* `p95_course_change_deg`
* `course_change_iqr_deg`

這些特徵分別描述一般轉向程度、較大的轉向變化，以及整段軌跡中 course change 的離散程度。

### 4.4 Turn Rate

只看轉了多少度仍不足以完整描述轉向行為。

例如同樣轉向 30 度，如果一艘船在很短的時間內完成，而另一艘船經過很長時間才完成，兩者的航行狀態並不相同。

因此另外建立：

* `median_turn_rate_deg_per_min`
* `p95_turn_rate_deg_per_min`

也就是把 course change 加入時間因素，表示每分鐘的轉向程度。

### 4.5 Implied Speed Variability

除了 AIS 本身回報的 SOG，也可以利用相鄰 AIS positions 的距離與時間差推算 implied speed。

使用：

* `implied_speed_iqr_knots`

這個 feature 主要描述一段 trajectory segment 中，由位置變化推算出的速度是否穩定。

### 4.6 Reported / Implied Speed Disagreement

AIS message 中已經有 reported SOG，但也可以利用座標和 elapsed time 重新計算 implied speed。

如果兩者之間出現較大的落差，可能代表船舶運動狀態比較特殊，也有可能受到 AIS data quality 影響。

因此 Final V3 加入：

* `median_speed_disagreement_knots`
* `p95_speed_disagreement_knots`

完整的 13 個 Final V3 model features 為：

```text
median_abs_sog_change_knots
p95_abs_sog_change_knots
sog_iqr_knots
median_abs_acceleration_knots_per_min
p95_abs_acceleration_knots_per_min
median_course_change_deg
p95_course_change_deg
course_change_iqr_deg
median_turn_rate_deg_per_min
p95_turn_rate_deg_per_min
implied_speed_iqr_knots
median_speed_disagreement_knots
p95_speed_disagreement_knots
```

Final V3 不會因為其中某一個 feature 很大，就直接將該 segment 判定為異常，而是將 13 個特徵一起送進後續 anomaly detection model。

---

## 5. Final V3 異常偵測方法

### 5.1 Feature Preprocessing

13 個 dynamic features 的單位與分布並不相同，因此在進入 anomaly detection model 前先進行 preprocessing。

目前 Final V3 的處理順序為：

```text
13 Dynamic Features
        ↓
log1p
        ↓
Median Imputation
        ↓
RobustScaler
```

首先對 dynamic magnitude features 使用 `log1p` transformation，降低少數極端大值對特徵分布的影響。

接著使用 median imputation 補足缺失 feature values。

最後再使用 `RobustScaler` 進行尺度調整，使不同單位的特徵能在較接近的尺度下送入模型。

### 5.2 Class A 與 Class B 分開建模

AIS Class A 與 Class B transceiver 的回報特性並不完全相同，因此 Final V3 沒有直接把兩種類別混在同一個模型中比較。

13,035 個 model-eligible segments 中：

| AIS Class | Segments |
| --------- | -------: |
| Class A   |    9,163 |
| Class B   |    3,872 |
| Total     |   13,035 |

兩種類別分別執行 anomaly detection，再將 anomaly score 轉換為各自 class 內的 percentile ranking。

這樣可以減少不同 transceiver class 的資料特性直接影響異常排名。

### 5.3 Isolation Forest

Final V3 的第一個 anomaly detector 為 Isolation Forest（IF）。

本專題設定：

```text
n_estimators = 500
max_samples = "auto"
contamination = "auto"
random_state = 42
n_jobs = -1
```

Isolation Forest 的主要概念是透過隨機選擇 feature 與 split value 反覆切分資料。比較容易被少量切分就隔離出的 observation，通常具有較高的異常程度。

在 Final V3 中，不直接使用 Isolation Forest 輸出的 binary prediction，而是利用 anomaly score 建立 class 內的 percentile ranking。

### 5.4 Local Outlier Factor

第二個 anomaly detector 為 Local Outlier Factor（LOF）。

LOF 主要比較一個 observation 與其鄰近資料的 local density。如果某個 observation 的 local density 明顯低於附近 samples，就會得到較高的 outlier 程度。`n_neighbors` 決定計算 local density 時使用多少鄰近樣本。

本專題另外測試：

* k = 35
* k = 100
* k = 200

最後 Final V3 使用：

**LOF `n_neighbors = 100`**

參數選擇依據會在 LOF sensitivity analysis 中進一步說明。

### 5.5 Ensemble Anomaly Ranking

Isolation Forest 與 LOF 會分別得到 anomaly score。

由於兩種方法的原始 score 尺度不同，因此先把它們轉成同一 AIS class 內的 percentile：

```text
dynamic_iforest_percentile
dynamic_lof_percentile
```

最後計算：

```text
ensemble_anomaly_percentile
=
(
    dynamic_iforest_percentile
    +
    dynamic_lof_percentile
)
/ 2
```

`ensemble_anomaly_percentile` 越高，代表該 trajectory segment 在 Final V3 中的 anomaly ranking 越前面。

這個分數代表：

**和同類 AIS segments 相比，動態行為較不尋常**

而不是：

**已經被證實為真實異常事件**

Final V3 另外建立：

```text
top_5pct_anomaly_review
top_1pct_anomaly_review
iforest_lof_agree_top5
```

這些欄位主要作為後續 research review 與模型分析使用，不是 ground-truth labels。

---

## 6. 模型版本演進

Final V3 並不是一開始就直接決定的版本，而是在前面幾次實驗中逐步修改而來。

目前主要整理成：

* Baseline V1
* Behavior V2
* Dynamic Behavior V3

### 6.1 Baseline V1

V1 是最初建立的 anomaly detection baseline。

主要目的先確認完整流程可以從 trajectory segment features，一路完成 Isolation Forest、LOF、ensemble anomaly score 與 ranking。

V1 成功建立了基本的 anomaly detection pipeline，不過實際查看排名較前面的 trajectory segments 後，發現部分高分案例不一定具有明顯的異常航行行為。

有些 segment 可能只是因為速度、距離、軌跡長度或其他絕對數值比較特殊，就被模型排到前面。

也就是說：

**統計上比較少見的軌跡，不一定代表動態行為真的比較特殊。**

### 6.2 Behavior V2

V2 開始調整 feature design，希望降低 V1 過度受到單一絕對數值影響的問題。

這個版本加入更多與 vessel behavior 有關的資訊，並嘗試利用 context 調整 anomaly ranking。

不過實際比較 V2 ranking 後，仍然發現部分先前觀察到的 false-positive-like cases 被排在非常前面。

因此後續又重新思考：

> 模型應該關注「船本身的狀態」，還是「船的運動狀態如何改變」？

最後進一步發展成 V3。

### 6.3 Dynamic Behavior V3

V3 最主要的改變，是把 feature design 的重點轉向：

**movement change and consistency**

例如：

* SOG 是否突然變動
* acceleration 是否不穩定
* COG 是否出現較大變化
* turn rate 是否特殊
* implied speed 是否不穩定
* reported SOG 與 implied speed 是否長時間不一致

因此 V3 不再把船跑得快、航程長或 trajectory geometry 特殊直接當成主要 anomaly evidence。

目前最後保留：

**Dynamic Behavior Anomaly Detection V3**

作為本專題 Final model。

---

## 7. 實驗與驗證方式

目前沒有 AIS trajectory anomaly 的正式 ground-truth labels，因此無法像一般 supervised classification 一樣直接使用 accuracy、precision、recall 或 F1-score 評估模型。

因此本專題主要從以下幾個方向檢查模型：

1. V1 / V2 / V3 ranking comparison
2. known false-positive-like case rank shift
3. LOF neighborhood sensitivity analysis
4. spatial blinded review
5. dynamic blinded review

這些分析的目的主要是了解：

* 模型修改是否真的改變排名
* 已知問題案例是否改善
* hyperparameter 改變是否造成排名不穩定
* 排名前段是否較常出現值得檢查的動態行為

而不是計算分類準確率。

### 7.1 V1 / V2 / V3 Ranking Comparison

首先比較 V1、V2 與 Final V3 的 anomaly ranking。

主要觀察：

* Top-20 overlap
* Top-100 overlap

如果三個版本的高排名案例完全相同，代表修改 feature design 對結果影響有限。

如果 ranking 出現明顯變化，則代表 V3 的 dynamic feature design 確實改變模型所關注的 anomaly pattern。

### 7.2 Known False-Positive-Like Cases

開發 V1 與 V2 時，曾經保留 6 個排名很前面、但經過軌跡檢查後不希望持續出現在最高 anomaly region 的 cases。

後續追蹤這 6 個 segments 在：

* V1
* V2
* Final V3

中的 anomaly rank。

這裡使用 `false-positive-like cases`，而不是直接稱為 false positives。

原因是這些案例並沒有正式 ground-truth labels，因此只能說是先前人工／視覺檢查後認為需要重新評估的高排名案例。

### 7.3 LOF Neighborhood Sensitivity Analysis

LOF 的 `n_neighbors` 會影響 local density 的估計範圍，因此另外測試：

```text
k = 35
k = 100
k = 200
```

三次實驗使用相同的：

* 13,035 trajectory segments
* 13 dynamic features
* preprocessing procedure
* Isolation Forest configuration
* random state

主要改變 LOF 的 `n_neighbors`。

比較指標包括：

1. 全部 13,035 segments anomaly ranking 的 Spearman correlation
2. Top-20 overlap
3. Top-100 overlap

這個實驗主要測試 ranking stability，而不是比較 detection accuracy。

### 7.4 Spatial Blinded Review

除了 ranking-based analysis 外，也建立 spatial blinded review 流程，避免 reviewer 在觀看 trajectory geometry 前先知道 model rank。

這一階段主要用來檢查 trajectory geometry 與 model ranking 之間的關係，也協助後續設計 dynamic blinded review。

### 7.5 Dynamic Blinded Review

Final V3 進一步完成 60-case dynamic blinded review。

案例分成三個 anomaly-ranking region：

* TOP：20 cases
* MIDDLE：20 cases
* BOTTOM：20 cases

review package 會先將 cases 隨機化並重新編成：

```text
CASE_001
CASE_002
...
CASE_060
```

reviewer 在觀看 panel 時不直接看到：

* review group
* anomaly score
* MMSI
* vessel name
* vessel type

Dynamic Review 會一起觀察：

1. trajectory geometry
2. reported SOG 與 implied speed
3. SOG change 與 acceleration
4. course change 與 turn rate

行為判讀分成：

```text
IRREGULAR
PLAUSIBLE
NORMAL
```

資料品質另外分成：

```text
CLEAN
ARTIFACT
```

Final review set 後續也重新和 canonical k=100 V3 output 做 consistency check。

結果為：

```text
Matched cases = 60 / 60
Exact score matches = 60 / 60
Maximum absolute score difference = 0.0
```

因此目前 60-case review set 與 Final V3 k=100 anomaly output 可以確認為同一版本。

需要特別說明的是，本次 review 為：

**AI-assisted blinded qualitative review**

並且：

**Human confirmed = False**

所以它只能作為 anomaly ranking 的輔助分析，不能當成人工 ground-truth validation。

---

## 8. 實驗結果

### 8.1 Dataset Processing Results

本次實驗從：

**7,241,776 筆原始 NOAA AIS records**

開始。

經過資料清理後剩下：

**7,049,999 筆**

研究船舶資料共有：

**9,688 艘 vessels**

Research trajectory dataset 包含：

**7,022,412 筆 AIS records**

完成 trajectory segmentation 後得到：

**20,981 個 trajectory segments**

其中：

**13,035 個 segments**

符合 Final V3 model eligibility。

因此模型最後並不是直接對 700 多萬個 AIS points 個別進行 anomaly detection，而是先整理成具有連續航行意義的 trajectory segments，再以 segment 為單位分析。

### 8.2 Final V3 Model Results

Final V3 共分析：

**13,035 個 trajectory segments**

其中：

```text
Class A = 9,163
Class B = 3,872
```

Final configuration：

```text
Dynamic Behavior Features = 13
Isolation Forest Trees = 500
LOF n_neighbors = 100
Random State = 42
```

以 Final k=100 run 計算：

```text
Top 5% review flag = 243 segments
Top 1% review flag = 33 segments
IF + LOF agree Top 5% = 145 segments
```

這些值代表模型建立的 research review flags，不能解讀為真實 anomaly 數量。

### 8.3 V1 / V2 / Final V3 Ranking Comparison

Final V3 與前兩個版本的 Top-N overlap 為：

| 比較       | Top-20 overlap | Top-100 overlap |
| -------- | -------------: | --------------: |
| V1 vs V3 |         1 / 20 |        21 / 100 |
| V2 vs V3 |         0 / 20 |        17 / 100 |

在排名最前面的 20 個 segments 中：

* V1 與 Final V3 只有 1 個相同 case
* V2 與 Final V3 沒有相同 case

Top-100 的 overlap 同樣不高。

這表示 Dynamic V3 的 feature design 確實明顯改變了 anomaly ranking，尤其是在 ranking 最前面的區域。

不過 ranking 改變本身不能證明 V3 的 detection accuracy 比 V1 或 V2 高。

### 8.4 Known False-Positive-Like Case Rank Shift

6 個先前保留的 false-positive-like cases 排名如下：

| Segment ID       | V1 Rank | V2 Rank | Final V3 Rank |
| ---------------- | ------: | ------: | ------------: |
| `249324000_0008` |       3 |       1 |          5295 |
| `367098340_0001` |       2 |       5 |          1013 |
| `366943960_0001` |      11 |       6 |           285 |
| `367101920_0001` |       6 |     176 |           552 |
| `367719710_0001` |      23 |       2 |          2341 |
| `367719710_0002` |      41 |       4 |            45 |

其中前 5 個案例在 Final V3 中都明顯往後移。

例如：

```text
249324000_0008

V1 Rank = 3
V2 Rank = 1
Final V3 Rank = 5295
```

表示這個在前兩版中長期位於最高 anomaly ranking region 的案例，在 Dynamic V3 中被大幅降低優先順序。

不過：

```text
367719710_0002
```

在 Final V3 中仍然排名第 45。

因此比較合理的結論是：

**Dynamic V3 降低了多數先前觀察到的高排名問題案例，但沒有完全消除 false-positive-like behavior。**

不能寫成 V3 已經完全解決 false positives。

### 8.5 LOF Sensitivity Results

k=35、100、200 的 sensitivity analysis 結果如下：

| 比較             | Spearman Correlation | Top-20 Overlap | Top-100 Overlap |
| -------------- | -------------------: | -------------: | --------------: |
| k=35 vs k=100  |               0.8675 |         5 / 20 |        35 / 100 |
| k=100 vs k=200 |           **0.9293** |    **18 / 20** |    **84 / 100** |
| k=35 vs k=200  |               0.7859 |         5 / 20 |        26 / 100 |

k=35 與 k=100 的整體 Spearman rank correlation 約為：

**0.8675**

但 Top-20 只有：

**5 / 20**

相同。

相比之下，k=100 與 k=200 的 Spearman correlation 為：

**0.9293**

Top-20 overlap：

**18 / 20**

Top-100 overlap：

**84 / 100**

表示 `n_neighbors` 從 100 增加到 200 時，ranking 已經具有較高的一致性。

因此 Final V3 最後保留：

**LOF `n_neighbors = 100`**

這個結果不能解讀成 k=100 的 accuracy 最高。

比較準確的說法是：

> 在目前測試的三組 neighborhood sizes 中，k=100 與較大的 k=200 已呈現較高 ranking stability，而 k=35 與另外兩個設定的 ranking 差異較大，因此選擇 k=100 作為 Final V3 configuration。

### 8.6 Dynamic Blinded Review Results

Final V3 Dynamic Blind Review 結果如下：

| Review Group | IRREGULAR | PLAUSIBLE | NORMAL |
| ------------ | --------: | --------: | -----: |
| TOP          |       70% |       25% |     5% |
| MIDDLE       |       25% |       20% |    55% |
| BOTTOM       |        0% |        0% |   100% |

資料品質結果：

| Review Group | CLEAN | ARTIFACT |
| ------------ | ----: | -------: |
| TOP          |   90% |      10% |
| MIDDLE       |   45% |      55% |
| BOTTOM       |    0% |     100% |

#### TOP Group

20 個 cases 中：

```text
IRREGULAR = 14 / 20 = 70%
PLAUSIBLE = 5 / 20 = 25%
NORMAL = 1 / 20 = 5%
```

Data quality：

```text
CLEAN = 18 / 20 = 90%
ARTIFACT = 2 / 20 = 10%
```

#### MIDDLE Group

```text
IRREGULAR = 5 / 20 = 25%
PLAUSIBLE = 4 / 20 = 20%
NORMAL = 11 / 20 = 55%
```

Data quality：

```text
CLEAN = 9 / 20 = 45%
ARTIFACT = 11 / 20 = 55%
```

#### BOTTOM Group

```text
IRREGULAR = 0 / 20 = 0%
PLAUSIBLE = 0 / 20 = 0%
NORMAL = 20 / 20 = 100%
```

Data quality：

```text
CLEAN = 0 / 20 = 0%
ARTIFACT = 20 / 20 = 100%
```

從這次 review 可以看到，Final V3 ranking 前段與後段的行為組成有明顯差異。

TOP ranking region 中較常出現具有 irregular 或 plausible dynamic behavior 的案例，而 BOTTOM region 在本次 review 中全部被判讀為 NORMAL。

同時，TOP group 多數屬於 CLEAN trajectory，而 BOTTOM group 則全部被判讀具有 ARTIFACT characteristics。

不過需要再次強調：

**這不是 ground-truth accuracy。**

不能寫成：

```text
Final V3 anomaly detection accuracy = 70%
```

比較適合的描述是：

> 在本次 AI-assisted blinded qualitative review 中，高 anomaly-ranking region 較集中出現具有不尋常動態行為的 trajectory segments，而低 ranking region 的案例皆被判讀為正常行為。

---

## 9. 討論

### 9.1 Final V3 最主要的改變

從 V1、V2 到 V3，最大的改變其實不是換成更複雜的 anomaly detection algorithm，而是重新調整模型使用的 features。

V1 與 V2 的實驗顯示，如果模型過度受到 absolute speed、distance、trajectory length 或其他絕對數值影響，一些數值比較特殊、但航行動態未必真的特殊的軌跡也可能被排到很前面。

V3 因此把重點轉向：

* speed change
* acceleration
* course change
* turn rate
* movement variability
* reported / implied speed disagreement

從 V1/V2/V3 ranking comparison、known false-positive-like case rank shift 與 dynamic blinded review 可以看到，這個修改確實改變了模型 ranking 的內容。

### 9.2 IF 與 LOF Ensemble

Final V3 沒有只依靠單一 anomaly detector，而是同時使用 Isolation Forest 與 LOF。

Isolation Forest 主要透過隨機 partitioning 觀察資料是否容易被隔離，而 LOF 著重樣本相對於 local neighborhood 的 density difference。

Final V3 沒有直接平均兩種模型的原始 anomaly scores，而是先轉成 class 內 percentile，再取平均。

這樣可以降低兩種模型原始 score scale 不同造成的影響。

### 9.3 LOF Parameter Stability

LOF sensitivity analysis 顯示 k=35、100、200 並不是完全產生相同的 ranking。

尤其 k=35 與 k=100 的 Top-20 overlap 只有 5 / 20，代表排名前端對 neighborhood size 仍有一定敏感度。

不過 k=100 與 k=200 的：

```text
Spearman = 0.9293
Top-20 = 18 / 20
Top-100 = 84 / 100
```

表示較大的兩個 neighborhood settings 已經出現較穩定的 ranking。

因此目前選擇 k=100，是在現有 sensitivity results 下保留一個較合理且排名已相對穩定的設定，而不是宣稱它是唯一最佳解。

### 9.4 Remaining False-Positive-Like Cases

Final V3 沒有讓所有舊問題案例都掉到 ranking 後段。

其中：

```text
367719710_0002
```

仍排在第 45 名。

這表示目前 13 個 dynamic features 還不能處理所有可能造成高 anomaly score 的情況。

因此現階段 Final V3 比較適合定位為：

**anomaly candidate ranking system**

而不是：

**automatic anomaly event classifier**

### 9.5 AIS Data Quality

AIS data 本身可能存在：

* reporting interval 不一致
* position jump
* SOG 與 implied speed 不一致
* 資料缺漏
* 重複或不連續回報

這些現象有時可能是真實的 vessel behavior，也可能只是 data artifact。

因此 dynamic blinded review 除了判斷：

```text
IRREGULAR
PLAUSIBLE
NORMAL
```

之外，也另外建立：

```text
CLEAN
ARTIFACT
```

作為 data quality 判讀。

這也是目前模型仍需要注意的問題：高 anomaly score 並不一定代表真實船舶行為異常，也有可能來自 AIS data quality。

---

## 10. 目前限制

目前這個專題仍有幾個主要限制。

### 10.1 單日資料

目前完整 Final V3 experiment 只使用：

**2018 年 1 月 1 日**

單日 AIS data。

雖然單日 raw data 已經超過 700 萬筆，但仍不能確定相同模型在其他日期是否會產生類似的 anomaly ranking。

因此後續仍需要使用不同日期進行 cross-day validation。

### 10.2 沒有 Ground-Truth Anomaly Labels

目前沒有正式的 AIS trajectory anomaly ground truth。

因此不能使用：

* accuracy
* precision
* recall
* F1-score

直接比較 V1、V2 與 V3。

目前主要使用 ranking stability、case study 與 blinded qualitative review 進行模型分析。

### 10.3 Blinded Review 不是人工 Ground Truth

目前 Final Dynamic Blind Review 為：

**AI-assisted blinded review**

而且：

**Human confirmed = False**

因此這些結果只能作為 ranking interpretation，不能當成專家標註資料集。

### 10.4 AIS 異常不等於真實事件

Final V3 找到的是：

**與一般 movement behavior 相比較少見的 trajectory segment**

這不代表該船：

* 發生事故
* 違法
* 遭遇危險
* 一定具有惡意行為

如果未來需要進一步判斷真實事件，仍需要結合其他資料來源或人工專業判讀。

---

## 11. 目前結論

目前專題已完成從 NOAA AIS raw data 到 multi-vessel trajectory anomaly ranking 的完整流程。

2018 年 1 月 1 日共有：

**7,241,776 筆 raw AIS records**

經過 cleaning、vessel selection、trajectory construction 與 segmentation 後，共建立：

**20,981 個 trajectory segments**

其中：

**13,035 個 segments**

符合 Final V3 的模型使用條件。

Final V3 使用 13 個 dynamic behavior features，並結合：

* Isolation Forest
* Local Outlier Factor

產生 ensemble anomaly ranking。

LOF sensitivity analysis 顯示：

```text
k=100 vs k=200

Spearman = 0.9293
Top-20 overlap = 18 / 20
Top-100 overlap = 84 / 100
```

因此最後保留：

**LOF n_neighbors = 100**

作為 Final V3 configuration。

V1 / V2 / V3 comparison 顯示 Dynamic V3 明顯改變了 ranking 前段的案例組成。

6 個先前追蹤的 false-positive-like cases 中，有 5 個在 Final V3 中明顯往 ranking 後段移動，但仍有 1 個保持較高排名，表示 V3 有改善，但並沒有完全消除問題案例。

在 60-case Dynamic Blind Review 中：

```text
TOP group:
70% IRREGULAR
25% PLAUSIBLE
5% NORMAL

BOTTOM group:
100% NORMAL
```

顯示 Final V3 的高 anomaly-ranking region 在本次 qualitative review 中較常出現具有不尋常 dynamic behavior 的 trajectory segments。

不過由於目前沒有正式 ground-truth anomaly labels，因此這些結果仍應解讀為：

**anomaly candidate ranking performance**

而不是：

**anomaly detection accuracy**

---

## 12. 後續工作

目前 Final V3 模型本身先不繼續修改。

接下來會先完成目前單日實驗的專題展示、GitHub repository 與正式報告。

模型後續最重要的擴充方向是加入第二天或多日 AIS data。

多日實驗可以進一步檢查：

* Final V3 ranking 是否具有 cross-day stability
* LOF k=100 在其他日期是否仍然適用
* 不同日期的 high-ranking cases 是否具有類似 dynamic behavior
* AIS traffic pattern 改變是否會影響 anomaly distribution
* Class A / Class B ranking 是否維持類似特性

如果不同日期仍能得到相似的 ranking behavior，才能更進一步支持目前 Final V3 方法具有一定程度的穩定性。

除此之外，未來也可以考慮：

* 增加人工專家 review
* 建立較可靠的 labeled evaluation set
* 加強 AIS artifact filtering
* 結合 vessel type 或航行環境資訊做後續 interpretation
* 擴充多日甚至更長時間的 AIS trajectory analysis

目前專題則先以 Final V3 單日完整實驗作為第一個正式版本。
