# Confirmation and locked test plan

Search ended at 27 unique runs. Context and losses each reached the four-miss plateau in wave two. Adaptation reached 12 variants. Each study advanced its highest-AUC non-reference model. The shared sentence-only reference and the three challengers were replicated with seeds 17 and 73 alongside seed 42.

On 50,005 confirmation sentences (1,966 marked, 1,173 works), the arithmetic means over the three checkpoints were as follows.

|Model|ROC-AUC|AP|Recall|FPR|
|---|---:|---:|---:|---:|
|context-focus|0.775184|0.160328|0.275856|0.047177|
|adapters-last6|0.757250|0.140124|0.237538|0.047489|
|context-solo|0.756648|0.140887|0.235843|0.047579|
|losses-gentle|0.754745|0.138506|0.235165|0.047815|

Focus leads for all three seeds. No recipe reached the targets. The primary comparison is exploratory, focus versus solo. Execute a single joint test in the following order, retaining original seed-42 search thresholds (shown rounded).

|Model|Cutoff|
|---|---:|
|context-solo-42|−1.659180|
|context-focus-42|−1.061523|
|losses-gentle-42|−1.109375|
|adapters-last6-42|−1.639648|

Confirmation lock SHA-256 is `dbcde83030fa8e4709218f7a1623de5ad6e0a838f2a8465ae79ef9f5f5c44f4e`. Each reloaded checkpoint reproduced all 40,030 development logits within the specified tolerance. The test worker must accept the same hashes before scoring.
