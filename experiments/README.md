# 研究實驗

`python looped_transformer.py`：需要 PyTorch。共享 Transformer block，隨機採樣訓練深度，記錄推論 state delta。隨機資料僅為 smoke test，不是推理能力 benchmark。程式尚未在此環境執行驗證。

```mermaid
flowchart TD
 A[Token + Position Embedding] --> B[Shared Causal Transformer Block]
 B --> C{Loop budget reached?}
 C -- No --> B
 C -- Yes --> D[LayerNorm and LM Head]
```

比較實驗：使用可驗證的多步任務，控制訓練資料與計算預算，分別建立 parameter-matched 與 compute-matched baseline。記錄每個難度分層的準確率、loop count、latency、peak memory。
