# ProLoRA · IEEE MSN 2024

[**ProLoRA: Resource-Efficient Personalized Federated Learning for Sensor Based Human Activity Recognition**](https://doi.org/10.1109/MSN63567.2024.00144)

**Abdoul Fatakhou Ba**, Yingchi Mao, Hamza Djigal and Abdullahi Uwaisu Muhammad<br>
20th International Conference on Mobility, Sensing and Networking · December 2024 · pp. 1047–1054

[Paper and DOI](https://doi.org/10.1109/MSN63567.2024.00144) · [BibTeX](CITATION.bib) · [Model](prolora/model.py) · [2024 source history](PROVENANCE.md)

## How much of a classifier needs to change for one person?

Wearable sensors record the same activity differently for different people. ProLoRA lets each device adapt a shared activity recognition model while keeping the three full-rank classifier layers frozen. Each device trains the convolutional layers and learns a small, rank-two update for each classifier layer.

For the HAR architecture, the three classifier matrices contain **2,231,296 weights**. The rank-two adapters contain **9,484 trainable parameters**. These counts follow directly from the layer dimensions and exclude biases and convolutional layers.

> **Implementation status**<br>
> This 2026 PyTorch reconstruction draws on the original 2024 source files and paper. It has been reviewed by inspection only. The tests and training runs have not been executed, and the repository makes no claim of reproducing the published results.

## One federated round

1. The [server](prolora/server.py) sends the current full-rank model to each participating device.
2. The [client](prolora/client.py) trains on its own sensor windows and evaluates its personalized model. It uploads the convolutional parameters and two compact factors for each classifier update.
3. The server reconstructs each update from its own factor pair, averages the updates and evaluates the new global model across all subjects.

The [adapter](prolora/model.py) uses the reduced singular value decompositions of two trainable matrices, A and B. For a layer with input width d, output width k and rank r, Equation 7 gives

```text
L = U_A diag(s_A) / (d + k + sqrt(d + k))    [d, r]
R = diag(s_B) V_Bᵀ                            [r, k]
y = linear(x, W₀, b₀) + (x L) R
```

## Paper settings

| Dataset | Clients | Activities | Channels × locations × time steps | Classifier input |
| --- | ---: | ---: | --- | ---: |
| HAR | 30 | 6 | 9 × 1 × 128 | 1,664 |
| PAMAP2 | 9 | 12 | 9 × 3 × 256 | 3,712 |

The defaults follow Section 5.2 of the paper. Each subject contributes 75% of their windows to training and 25% to testing. Training uses 70 global rounds, one local epoch, rank 2, batch size 10, a learning rate of 0.005 and full participation. The HAR participation study in Section 5.6.3 uses `--participation 0.2` and `--participation 0.7`.

## Using the code

Use Python 3.10 or later. The [synthetic tests](tests/test_prolora.py) require no sensor data.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

For training, supply numeric NumPy archives for each subject. The [loader](prolora/data.py) expects `x` with a leading sample dimension followed by the three dimensions above, and `y` with one zero-based integer class per sample. Use consecutive client IDs beginning at zero. Each training split contains the floor of 75% of the subject's total windows.

```text
data/har/train/0.npz
data/har/test/0.npz
data/pamap/train/0.npz
data/pamap/test/0.npz
```

Use a new output directory for each run.

```sh
python -m prolora --dataset har --data-root ./data --output runs/har-r2
python -m prolora --dataset pamap --data-root ./data --output runs/pamap-r2
```

Each run writes the configuration to `config.json`, counts and accuracies to `rounds.jsonl`, and the final global model weights to `global.pt`. Round zero measures the initial model. Later records separate personalized accuracy on participating subjects from global accuracy on all subjects. Micro accuracy weights examples equally. Macro accuracy weights subjects equally.

## Attribution

This implementation adapts [PFLlib](https://github.com/TsingZ0/PFLlib) under [GPL v2 or later](LICENSE). The [source history](PROVENANCE.md) documents the archived code and the assumptions behind the reconstruction.
