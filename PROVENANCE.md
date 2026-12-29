# From the 2024 research to the public implementation

Abdoul Fatakhou Ba, Yingchi Mao, Hamza Djigal and Abdullahi Uwaisu Muhammad published [ProLoRA at IEEE MSN 2024](https://doi.org/10.1109/MSN63567.2024.00144). The public implementation was reconstructed in December 2026 from the paper and the authors' archived source files.

## Original development

The research checkout used [PFLlib revision 73727be](https://github.com/TsingZ0/PFLlib/commit/73727bea1942762662c75f6163e9f49a4d783308). The three ProLoRA files were staged in that checkout. The working copies matched the staged source files byte for byte.

| Recorded modification date (UTC+08) | Original source | Public module |
| --- | --- | --- |
| 2024-09-01 | `system/flcore/clients/clientprolora.py` | [Client](prolora/client.py) |
| 2024-09-01 | `system/flcore/trainmodel/models_r.py` | [Model](prolora/model.py) |
| 2024-12-29 | `system/flcore/servers/serverprolora.py` | [Server](prolora/server.py) |

These dates describe the surviving files. The archive contains no corresponding author commits, and the exact revision used for the published experiments remains unknown. The public Git history starts with the reconstruction.

## Implementation decisions

| Design choice | Basis |
| --- | --- |
| Adapter placement | A fresh local copy wraps all three linear layers of HARCNN directly. Its full-rank classifier weights and biases stay frozen. |
| Rank and normalization | Equations 6 and 7 determine the multiplication order and normalization. The implementation retains the configured rank and uses PyTorch's right singular vectors as rows of Vh. |
| Initialization | Section 4.4 specifies Kaiming initialization for both factors. This implementation uses the normal, fan-in variant. Each retained singular vector is oriented so that its largest-magnitude entry is positive. |
| Local training | The archived client used Adam. Each participant starts a round with fresh factors and optimizer state. The paper leaves the random seed unspecified. The default is 1. |
| Aggregation | Equation 2 gives each participating client equal weight. The optional `--weighting samples` follows PFLlib's training-count weighting. The server averages the effective low-rank updates along with the convolutional parameters. |
| Evaluation | Round zero is evaluation only. Global accuracy covers all subjects after aggregation. Personalized accuracy covers each participating subject immediately after local training. |
| Participation | The number of participants is the floor of the selected fraction times the population, with a minimum of one client. |

The protocol splits windows within each subject. Neighboring windows may overlap across training and testing. Evaluating generalization to unseen people would require a separate subject-level split.
