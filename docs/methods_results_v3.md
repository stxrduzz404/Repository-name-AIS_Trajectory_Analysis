# AIS 船舶軌跡分析

## Final V3 方法與實驗結果

## 1. 專題目標

這個專題主要利用自動識別系統（Automatic Identification System, AIS）的船舶軌跡資料，分析船舶在航行過程中的行為，並嘗試從大量軌跡中找出比較不尋常的航行片段。

AIS 資料量很大，但資料本身並沒有直接標示哪些船舶行為屬於「正常」或「異常」，因此這個專題沒有採用一般監督式分類的做法，而是使用非監督式異常偵測（unsupervised anomaly detection），讓模型根據船舶軌跡的運動特徵計算異常程度，再依照分數進行排序。

這裡的目標不是直接判定某一艘船一定發生異常事件，而是先從大量 AIS 軌跡中篩出值得進一步查看的片段。模型輸出的結果因此以 anomaly ranking 為主，而不是正常／異常的二元分類結果。

前面的模型開發過程曾經做過 V1、V2 與 V3 三個版本。最後保留的版本為 Dynamic Behavior Anomaly Detection V3。V3 不再把重點放在船速本身有多快、航程有多長或軌跡形狀有多特殊，而是改為分析船舶在一段時間內的速度變化、加速度、轉向與其他動態行為。

---

## 2. AIS 資料來源

本專題目前使用 NOAA 提供的歷史 AIS Vessel Traffic Data，實驗資料日期為 **2018 年 1 月 1 日**。

AIS 是船舶航行時使用的自動識別系統，資料中可以取得船舶的位置、時間、航速、航向以及部分船舶基本資訊。這些資料可以依照同一艘船的 MMSI 與時間順序重新排列，進一步建立船舶的航行軌跡。

本次下載的原始 NOAA AIS 資料共有：

**7,241,776 筆 AIS records**

由於原始資料中並不是每一筆紀錄都適合直接拿來分析，因此後續還需要經過資料清理、船舶篩選、軌跡切分與模型條件篩選。

目前這個階段先以單日資料完成整套方法與實驗流程，之後如果需要驗證模型在不同日期的穩定性，再擴充到第二天或多日 AIS 資料。

---

## 3. 資料處理流程

原始 AIS 資料不能直接送進異常偵測模型，因此前處理分成幾個階段。整體流程如下：

**原始 AIS 資料 → 資料清理 → 船舶篩選 → 軌跡建立 → 軌跡切分 → 模型條件篩選 → 異常偵測**

### 3.1 原始 AIS 資料

2018 年 1 月 1 日的原始 NOAA AIS 資料共有：

**7,241,776 筆資料**

這些資料包含不同船舶在不同時間回報的位置與航行資訊，因此首先需要依照船舶 MMSI 與時間進行整理。

### 3.2 資料清理

原始 AIS 資料中可能存在缺漏值、不合理座標或其他不適合用於軌跡分析的紀錄，因此先進行基本資料清理。

清理完成後剩下：

**7,049,999 筆 AIS 資料**

相較於原始的 7,241,776 筆資料，大部分紀錄仍被保留下來，代表資料清理主要是在排除明顯無效或無法使用的紀錄，而不是大量刪除資料。

### 3.3 船舶篩選

完成基本清理之後，再依照專題設定的條件篩選可用船舶。

一開始共有：

**9,736 個 Candidate MMSI**

完成研究船舶篩選後，最後保留：

**9,688 艘 Research vessels**

這些船舶所包含的 AIS 軌跡資料共有：

**7,022,412 筆 Research trajectory rows**

後續的軌跡建立與異常分析都以這一批資料為主要研究資料集。

### 3.4 軌跡切分

同一艘船在一天內不一定只會形成一段連續軌跡。如果兩筆 AIS 訊息之間的時間間隔過大，直接把它們接成同一段軌跡可能會產生不合理的距離與速度，因此需要將完整船舶資料切分成較連續的 trajectory segments。

完成切分後，共得到：

**20,981 個 trajectory segments**

之後的特徵計算與異常偵測都是以 segment 為基本單位，而不是直接以單一 AIS point 做判斷。

### 3.5 模型條件篩選

並不是所有 trajectory segment 都適合計算動態特徵。

例如點數太少或有效航行資訊不足的 segment，即使可以建立軌跡，也不一定能穩定計算速度變化、加速度或轉向等統計量。因此在送入模型之前，再進行一次 model eligibility 篩選。

最後符合模型條件的共有：

**13,035 個 trajectory segments**

這 13,035 個 segments 就是 Final V3 實際進行異常偵測的資料。

目前完整的資料量變化如下：

| 處理階段                     |       資料量 |
| ------------------------ | --------: |
| 原始 NOAA AIS records      | 7,241,776 |
| Candidate MMSI           |     9,736 |
| 清理後 AIS records          | 7,049,999 |
| Research vessels         |     9,688 |
| Research trajectory rows | 7,022,412 |
| Trajectory segments      |    20,981 |
| Model-eligible segments  |    13,035 |

---

## 4. Dynamic Behavior 特徵設計

Final V3 使用 13 個動態行為特徵。

這一版的主要想法是：**不只看一艘船「跑多快」，而是看它在一段軌跡裡「怎麼變化」。**

因此特徵主要分成以下幾類：

### 4.1 航速變化

觀察相鄰 AIS points 之間的 SOG（Speed Over Ground）變化，用來描述一段軌跡中的速度是否穩定。

使用的特徵包括：

* `median_abs_sog_change_knots`
* `p95_abs_sog_change_knots`
* `sog_iqr_knots`

median 用來表示一般情況下的速度變化程度；p95 比較偏向捕捉少數較大的速度變化；IQR 則用來描述整段軌跡的速度離散程度。

### 4.2 加速度變化

如果只看相鄰兩點的速度差，沒有考慮兩筆 AIS 訊息相隔多久，因此另外將速度變化除以時間差，得到加速度相關特徵。

使用：

* `median_abs_acceleration_knots_per_min`
* `p95_abs_acceleration_knots_per_min`

這兩個特徵可以幫助模型找出短時間內出現明顯速度改變的軌跡。

### 4.3 航向變化

除了速度之外，船舶轉向也是重要的動態行為。

這部分使用相鄰 AIS points 的 COG（Course Over Ground）計算最小角度差，並建立：

* `median_course_change_deg`
* `p95_course_change_deg`
* `course_change_iqr_deg`

這些特徵用來表示一段軌跡中的一般轉向程度、較大的轉向行為，以及整體航向變化的離散程度。

### 4.4 轉向速率

單純轉了幾度還不足以描述轉向行為。

例如同樣轉 30 度，一艘船在幾秒內完成，和另一艘船花很長時間完成，代表的運動狀態並不相同。

因此另外計算：

* `median_turn_rate_deg_per_min`
* `p95_turn_rate_deg_per_min`

也就是將航向變化加入時間因素，描述每分鐘的轉向程度。

### 4.5 推算速度的變異

除了 AIS 訊息中的 SOG，也可以利用相鄰位置的實際距離與時間差推算船舶速度。

使用的特徵為：

* `implied_speed_iqr_knots`

這個值主要反映一段軌跡中，由位置變化推算出的速度是否穩定。

### 4.6 回報速度與推算速度的差異

AIS 本身有回報 SOG，但也可以由座標與時間重新推算 implied speed。

如果兩者長時間存在很大的落差，可能代表該段軌跡具有特殊運動狀況，也可能受到 AIS 資料品質影響。

因此加入：

* `median_speed_disagreement_knots`
* `p95_speed_disagreement_knots`

Final V3 並不會因為單一特徵很大就直接把某段軌跡判定為異常，而是將這 13 個特徵一起交給後續的異常偵測模型進行比較。

---

## 5. Final V3 異常偵測方法

### 5.1 特徵前處理

13 個動態特徵的數值範圍與分布並不完全相同，因此在進入模型前先做前處理。

目前 Final V3 的處理順序為：

**log1p → median imputation → RobustScaler**

首先對 13 個 dynamic magnitude features 使用 `log1p`，降低少數極端大值對整體分布的影響。

如果某些特徵存在缺值，則使用該特徵的中位數進行補值。

最後使用 `RobustScaler` 進行尺度調整，使不同單位的特徵可以在較接近的尺度下進入模型。

### 5.2 Class A 與 Class B 分開建模

AIS Class A 與 Class B transceiver 的資料特性並不完全相同，因此 Final V3 沒有將兩種類別全部混在同一個模型中比較。

13,035 個 model-eligible segments 中：

* Class A：9,163 segments
* Class B：3,872 segments

兩種類別分開執行異常偵測，最後再利用各自類別中的 percentile ranking 進行比較。

### 5.3 Isolation Forest

Final V3 的第一個異常偵測方法為 Isolation Forest（IF）。

本專題設定：

* `n_estimators = 500`
* `max_samples = "auto"`
* `contamination = "auto"`
* `random_state = 42`

Isolation Forest 會透過多棵隨機切分的樹找出比較容易和其他資料分離的樣本。

在這個專題中，不直接把 Isolation Forest 的輸出當成最終正常／異常分類，而是將 anomaly score 轉成同一 AIS class 內的 percentile ranking。

### 5.4 Local Outlier Factor

第二個模型使用 Local Outlier Factor（LOF）。

LOF 比較一個 segment 與附近其他樣本的局部密度。如果某個 segment 所在區域的密度與鄰近資料差異很大，它的異常程度就會提高。

LOF 的 `n_neighbors` 會影響「附近樣本」的範圍，因此本專題另外測試：

* k = 35
* k = 100
* k = 200

最後 Final V3 使用：

**LOF n_neighbors = 100**

參數選擇的依據會在後面的 sensitivity analysis 說明。

### 5.5 Ensemble anomaly ranking

Isolation Forest 與 LOF 分別會得到自己的 anomaly score。

為了避免兩種模型原始分數尺度不同，先將各自的 anomaly score 轉換成同一 AIS class 內的 percentile：

* `dynamic_iforest_percentile`
* `dynamic_lof_percentile`

最後計算：

`ensemble_anomaly_percentile = (IF percentile + LOF percentile) / 2`

得到 Final V3 的最終異常排名分數。

因此 `ensemble_anomaly_percentile` 越高，只代表這段軌跡在目前模型下的異常排名越前面，不代表它已經被證實是真實異常事件。
## 6. 模型版本演進

Final V3 並不是一開始就直接決定的版本，而是在前面幾次實驗中逐步修改而來。模型開發過程主要分成 V1、V2 與 V3 三個階段。

### 6.1 Baseline V1

V1 是最初建立的異常偵測 baseline，主要目的是先確認完整流程可以從 trajectory segment 特徵一路做到異常分數與排名。

這個版本成功建立了基本的 Isolation Forest 與 LOF 異常偵測流程，不過實際查看排名前面的軌跡之後，發現部分高分案例不一定具有明顯異常行為。

有些案例可能只是因為速度、距離、軌跡長度或其他絕對數值比較突出，就被模型排到很前面。換句話說，V1 可以找出統計上比較少見的軌跡，但「數值少見」不一定等於「船舶動態行為不尋常」。

### 6.2 Behavior V2

V2 的方向是減少 V1 過度受到單一絕對數值影響的問題，加入更多和船舶行為有關的資訊。

實驗後雖然部分排名有所改善，但仍發現一些原本已知的 false-positive-like cases 被排在非常前面，因此後續又進一步修改特徵設計。

### 6.3 Dynamic Behavior V3

V3 最主要的改動，是把模型重點轉到「航行狀態的變化」。

例如：

* 速度是否突然改變
* 加速度是否不穩定
* 航向是否頻繁變動
* 是否出現快速轉向
* AIS 回報速度和位置推算速度是否存在明顯落差

因此 V3 不再把船跑得快、航程長或軌跡形狀特殊直接當成主要異常依據，而是希望找出動態行為本身和其他軌跡差異較大的 segment。

最後保留 Dynamic Behavior Anomaly Detection V3 作為本專題目前的 Final model。

---

## 7. 實驗與驗證方式

由於目前沒有 AIS trajectory anomaly 的 ground-truth labels，因此不能直接使用一般分類問題中的 accuracy、precision 或 recall 評估模型。

本專題改用幾種不同方式觀察模型結果，包括版本間排名比較、已知問題案例的排名變化、LOF 參數敏感度分析，以及 blinded review。

這些實驗的目的主要是確認模型排名是否合理，以及不同設定下的結果是否穩定，而不是宣稱模型已經具有某個百分比的異常辨識準確率。

### 7.1 V1、V2 與 V3 排名比較

首先比較三個版本排名最前面的 trajectory segments。

如果 V3 和 V1、V2 的高排名案例完全相同，代表修改 dynamic features 對模型結果幾乎沒有影響；如果排名出現明顯改變，則表示 V3 確實改變了模型判斷異常的方式。

比較範圍包括：

* Top 20
* Top 100

### 7.2 已知 false-positive-like cases 排名變化

前面查看 V1 與 V2 結果時，曾找到數個排名很高、但實際觀看軌跡後不希望持續出現在最高異常區域的案例。

因此保留 6 個案例，比較它們在 V1、V2 與 V3 中的 anomaly rank。

這裡使用「false-positive-like」而不是直接稱為 false positive，是因為這些案例同樣沒有正式的 ground-truth label。

### 7.3 LOF 鄰居數敏感度分析

LOF 的結果會受到 `n_neighbors` 影響，因此另外測試：

* k = 35
* k = 100
* k = 200

三組實驗使用相同的：

* 13,035 個 trajectory segments
* 13 個 dynamic features
* preprocessing
* Isolation Forest 設定

唯一主要變動的是 LOF 的 `n_neighbors`。

比較方式包括：

1. 全部 13,035 個 segments 的 Spearman rank correlation
2. Top-20 anomaly segments overlap
3. Top-100 anomaly segments overlap

最後再根據排名穩定度決定 Final V3 使用的 LOF 參數。

### 7.4 Blinded Review

除了直接比較數值之外，本專題也建立 blinded review 流程。

review cases 在進行判讀時不直接顯示原本的 anomaly ranking group、anomaly score、MMSI、船名與 vessel type，避免在觀看軌跡以前就先受到模型結果影響。

目前完成過 spatial review 與 dynamic review。

其中 dynamic review 除了軌跡位置之外，也一起查看：

* trajectory geometry
* reported SOG
* implied speed
* SOG change
* acceleration
* course change
* turn rate

Final Dynamic Blind Review 共使用 60 個 cases，分成高、中、低 anomaly-ranking 區域，各 20 個案例。

行為判讀使用：

* `IRREGULAR`
* `PLAUSIBLE`
* `NORMAL`

另外再判斷資料本身屬於：

* `CLEAN`
* `ARTIFACT`

需要特別說明的是，目前這項 review 為 **AI-assisted blinded review**，並不是人工建立的 ground-truth dataset，因此結果只能作為模型 ranking 的輔助分析。

---

## 8. 實驗結果

### 8.1 資料處理結果

本次實驗從 7,241,776 筆原始 NOAA AIS records 開始。

經過資料清理後剩下 7,049,999 筆資料，最後建立的 research trajectory dataset 包含 7,022,412 筆 AIS records。

軌跡切分後共有 20,981 個 segments，其中 13,035 個符合 Final V3 的模型使用條件。

也就是說，模型最後並不是直接對 700 多萬筆 AIS points 個別進行異常判斷，而是先整理成有連續航行意義的 trajectory segments，再以 segment 為單位進行分析。

### 8.2 V1、V2 與 Final V3 排名差異

以 Final V3（LOF k=100）重新計算後，三個版本的 Top-N overlap 如下：

| 比較       | Top-20 overlap | Top-100 overlap |
| -------- | -------------: | --------------: |
| V1 vs V3 |         1 / 20 |        21 / 100 |
| V2 vs V3 |         0 / 20 |        17 / 100 |

可以看到，在排名最前面的 20 個 segments 中，V1 和 Final V3 只有 1 個相同案例，V2 和 Final V3 則沒有相同案例。

Top-100 的重疊程度也不高。

這代表 V3 的 dynamic feature design 確實對 anomaly ranking 產生了明顯影響，尤其是排名最前面的區域。

不過這個結果只能說明三個版本的排序差異很大，不能單獨證明 V3 的準確度比 V1 或 V2 高。

### 8.3 已知問題案例的排名變化

6 個先前觀察到的 false-positive-like cases，其排名如下：

| Segment ID       | V1 rank | V2 rank | Final V3 rank |
| ---------------- | ------: | ------: | ------------: |
| `249324000_0008` |       3 |       1 |          5295 |
| `367098340_0001` |       2 |       5 |          1013 |
| `366943960_0001` |      11 |       6 |           285 |
| `367101920_0001` |       6 |     176 |           552 |
| `367719710_0001` |      23 |       2 |          2341 |
| `367719710_0002` |      41 |       4 |            45 |

其中前 5 個案例在 V3 中都明顯往後移。

例如 `249324000_0008` 在 V1 為第 3 名、V2 為第 1 名，但在 Final V3 中下降到第 5295 名。

不過 `367719710_0002` 在 V3 中仍為第 45 名，並沒有被明顯降到後段。

因此目前比較合理的說法是：V3 減少了多數前面版本中觀察到的高排名問題案例，但沒有完全消除這類情況。

### 8.4 LOF sensitivity analysis

三組 LOF 設定的結果如下：

| 比較             | Spearman correlation | Top-20 overlap | Top-100 overlap |
| -------------- | -------------------: | -------------: | --------------: |
| k=35 vs k=100  |               0.8675 |         5 / 20 |        35 / 100 |
| k=100 vs k=200 |               0.9293 |        18 / 20 |        84 / 100 |
| k=35 vs k=200  |               0.7859 |         5 / 20 |        26 / 100 |

k=35 與 k=100 的整體排名相關性為 0.8675，但是 Top-20 只有 5 個案例相同。

相較之下，k=100 與 k=200 的 Spearman correlation 提高到 0.9293，Top-20 有 18 個案例相同，Top-100 則有 84 個相同。

這表示當 `n_neighbors` 從 100 增加到 200 時，整體 anomaly ranking 已經相對穩定；相較之下，k=35 的排名與另外兩組差異較大。

因此 Final V3 最後保留：

**LOF n_neighbors = 100**

這個結果不是代表 k=100 被證明具有最高準確率，而是表示在目前測試的三組參數中，k=100 已經和較大的 k=200 呈現相對穩定的排名結果，因此選擇 k=100 作為最後設定。

### 8.5 Dynamic Blind Review

Final V3 的 dynamic blinded review 結果如下：

| Review group | IRREGULAR | PLAUSIBLE | NORMAL | CLEAN | ARTIFACT |
| ------------ | --------: | --------: | -----: | ----: | -------: |
| TOP          |       70% |       25% |     5% |   90% |      10% |
| MIDDLE       |       25% |       20% |    55% |   45% |      55% |
| BOTTOM       |        0% |        0% |   100% |    0% |     100% |

在高 anomaly-ranking 區域的 20 個案例中：

* 14 個被判讀為 `IRREGULAR`
* 5 個為 `PLAUSIBLE`
* 1 個為 `NORMAL`

也就是 70% 屬於 irregular behavior，另外 25% 具有一定程度的 plausible unusual behavior。

而低 anomaly-ranking 區域的 20 個案例全部被判讀為 `NORMAL`。

從資料品質來看，高排名 group 有 90% 被判定為 `CLEAN`；相反地，低排名 group 的 20 個案例全部被標示為 `ARTIFACT`。

這個結果顯示 Final V3 排名前段與後段的行為組成確實存在明顯差異。高排名區域較常出現值得進一步查看的動態行為，而低排名區域在這次 review 中全部屬於正常行為。

不過這 60 個案例不是人工標註的 ground truth，因此不能把 70% `IRREGULAR` 解讀為模型具有 70% accuracy。

這項實驗比較適合用來說明：模型的高 anomaly-ranking 區域確實集中出現較多具有不尋常動態行為的案例。

---

## 9. 討論

### 9.1 Final V3 的主要改變

從 V1、V2 到 V3，最大的差異不是換成更複雜的異常偵測演算法，而是重新思考模型到底應該看哪些特徵。

V1 與 V2 的實驗顯示，如果模型過度依賴速度、距離或其他絕對數值，一些數值比較極端但航行行為未必特殊的軌跡也可能得到很高的 anomaly rank。

V3 因此改成觀察速度、加速度與航向隨時間的變化。

從 false-positive-like case 的排名變化以及 blinded review 的結果來看，這個修改確實改變了排名內容。

### 9.2 仍然存在的問題案例

Final V3 並沒有把所有先前觀察到的問題案例都移到排名後段。

例如 `367719710_0002` 在 V3 中仍排在第 45 名。

這表示單靠目前 13 個 dynamic features，仍無法完全處理所有可能造成高 anomaly score 的情況。

因此目前比較適合把 Final V3 當成「異常候選排序工具」，而不是自動判定船舶是否真的發生異常的分類器。

### 9.3 AIS 資料品質的影響

AIS 資料本身可能存在回報間隔不一致、位置跳動、SOG 與位置推算速度不一致等情況。

這些現象有時可能是真實的船舶動態，但也可能只是資料品質問題。

這也是為什麼 dynamic blind review 除了判斷行為之外，另外加入 `CLEAN` 與 `ARTIFACT` 的資料品質標記。

未來如果要進一步提高模型的可靠度，除了修改 anomaly model 之外，也需要繼續處理 AIS data quality 問題。

### 9.4 目前限制

目前這個階段有幾個主要限制。

第一，目前完整實驗只使用 **2018 年 1 月 1 日單日 AIS 資料**。雖然資料量已經超過 700 萬筆，但還不能確定相同設定在其他日期是否會得到類似結果。

第二，目前沒有正式的 ground-truth anomaly labels，因此無法用 accuracy、precision、recall 或 F1-score 直接比較 V1、V2 與 V3。

第三，目前 blinded review 為 AI-assisted review，不能取代人工專家標註。

第四，AIS 中出現的不尋常行為不一定代表危險、違法或真實事件。模型目前只能指出「和一般動態行為不同」的 trajectory segment。

---

## 10. 目前結論

本專題目前已經完成從 NOAA AIS 原始資料到多船軌跡異常排名的完整流程。

2018 年 1 月 1 日的 7,241,776 筆 AIS records 經過資料清理、船舶篩選與軌跡切分後，共產生 20,981 個 trajectory segments，其中 13,035 個 segments 符合 Final V3 的模型條件。

Final V3 使用 13 個 dynamic behavior features，並結合 Isolation Forest 與 Local Outlier Factor 產生 anomaly ranking。

LOF sensitivity analysis 顯示，k=100 與 k=200 的排名結果已有較高一致性，因此最後保留 k=100 作為 Final V3 設定。

在 60-case dynamic blinded review 中，高 anomaly-ranking group 有 70% 的案例被判讀為 `IRREGULAR`，而低 anomaly-ranking group 的 20 個案例全部為 `NORMAL`。

這些結果表示 Final V3 的排名具有一定的行為區分效果，但由於目前沒有 ground-truth labels，因此結果仍應解讀為 anomaly candidate ranking，而不是異常事件分類準確率。

---

## 11. 後續工作

目前模型本身先不再繼續修改。

下一階段會先完成：

1. GitHub README 與專案展示
2. 教授展示版本
3. 最終專題報告整理
4. 圖表與方法流程圖整理

完成目前單日實驗的展示與文件之後，再評估加入第二天或多日 AIS 資料。

如果後續加入不同日期的資料，可以進一步確認目前 Final V3 的：

* anomaly ranking 是否穩定
* LOF k=100 是否仍適用
* 高排名案例的行為組成是否類似
* 不同日期或船流狀況是否會改變模型結果

多日資料的目的會以驗證模型泛化與穩定性為主，而不是重新設計 Final V3。
