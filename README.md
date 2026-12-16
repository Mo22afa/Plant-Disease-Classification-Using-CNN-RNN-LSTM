<div align="center">

![Plant Disease Classification — research overview](assets/banner.svg)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)

</div>

## Research question

Can recurrent neural networks learn discriminative visual representations without convolutional layers?

This project compares three approaches: CNN + SimpleRNN, CNN + LSTM, and a deep residual bidirectional RNN operating directly on image patches.

## Key findings

- **CNN + LSTM** achieved the highest test accuracy and macro F1.
- The convolution-free BiRNN exceeded the CNN + SimpleRNN baseline by **2.69 percentage points** in test accuracy.
- CNN + LSTM exceeded CNN + SimpleRNN by **4.46 percentage points**.
- The recurrent-only experiment demonstrates a viable alternative on this dataset, not a claim of general superiority over CNNs.

A comparative study of convolutional and recurrent neural networks for classifying plant diseases from RGB images using TensorFlow and Keras.

## Dataset

[Plant Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/mostafaabdalwhab/plant-disease): 55,448 images, 39 classes, including healthy plants and background images.

Stratified split: 44,358 training, 5,545 validation and 5,545 test images. Images are resized to 128 × 128 and normalized to [0, 1].

## Experimental results

![Comparison of held-out test accuracy and macro F1](assets/performance.svg)

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Test loss |
|---|---:|---:|---:|---:|---:|
| CNN + SimpleRNN | 94.66% | 93.18% | 92.43% | 92.67% | 0.1824 |
| **CNN + LSTM** | **99.12%** | **98.57%** | **98.75%** | **98.65%** | **0.0315** |
| Residual 8-layer BiRNN (no CNN) | 97.35% | 96.63% | 96.41% | 96.48% | 0.0985 |

## Training dynamics

![Training and validation accuracy and loss for all three models](assets/learning-curves.svg)

| Model | Selected epoch | Validation accuracy | Validation loss |
|---|---:|---:|---:|
| CNN + SimpleRNN | 37 | 95.28% | 0.1718 |
| CNN + LSTM | 24 | 99.13% | 0.0303 |
| Residual BiRNN | 39 | 97.66% | 0.0781 |

Curves use the recorded epoch-end metrics. Checkpoints are selected by validation loss. BiRNN epochs 36–37 are missing from the parsed logs and are not interpolated.

## Experimental workflow

![Experimental workflow from dataset loading to model evaluation](assets/workflow.svg)

## Convolution-free architecture

![Visual architecture of the residual bidirectional RNN](assets/architecture.svg)

<details>
<summary>Detailed architecture flowchart</summary>

```mermaid
flowchart TD
    A["RGB image: 128 × 128 × 3"] --> B["64 patches: 16 × 16 × 3"]
    B --> C["Dense patch embedding: 64 × 256"]
    C --> D["8 residual bidirectional SimpleRNN blocks"]
    D --> E["Global average + max pooling"]
    E --> F["Dense classifier + softmax: 39 classes"]
```

</details>

The recurrent model uses bidirectional SimpleRNN layers, residual connections, layer normalization, dropout and a learned patch embedding without convolution layers.

## Reproduce

1. Open the notebook in Kaggle and attach the dataset linked above.
2. Enable a GPU accelerator and verify the dataset path.
3. Run the cells in order. Checkpoints are saved in /kaggle/working/.

The original notebook includes training curves, test reports and example predictions. Dataset images and model checkpoints are not bundled.

## Limitations

Results are from a single image-level split. Cross-split duplicate and near-duplicate checks and external field-image validation have not been documented. Individual architectural changes have not been isolated through ablation studies. Pure LSTM and GRU experiments are not included in this notebook.


## Future research

- Evaluate duplicate-aware splits and external field images.
- Isolate the contribution of residual connections, bidirectionality, and depth through ablation studies.
- Compare model size, inference latency and computational cost.
- Benchmark against pure LSTM, GRU and vision transformer architectures.

## Author

GitHub: [Mo22afa](https://github.com/Mo22afa)
