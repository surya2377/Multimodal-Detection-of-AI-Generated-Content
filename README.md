# Multimodal Detection of AI-Generated Content

MSc dissertation project, School of Computer Science, University of Leeds.
A unified system that detects AI-generated text and images behind a single interface.

**Author:** Surya Prasath Sivakumar Karthika  
**Supervisor:** Dr Mohammad Ammar Alsalka

## What this is

Three detectors were trained and the two strongest were deployed together:

| Model | Architecture | Held-out accuracy |
|---|---|---|
| Text | BERT-base, fine-tuned | 97.49% |
| Image v2 | ConvNeXt-Tiny, fine-tuned end to end | 75.12% |
| Image v3 | CLIP ViT-L/14 frozen + trained head | **86.28%** |

The text detector and image v3 sit behind a routing interface that accepts either
content type and returns a verdict, a probability, and the decision threshold applied.

## Main finding

A frozen general-purpose encoder generalises to unseen image generators far better than
a fully fine-tuned network, while training 70x fewer parameters. On familiar data the two
architectures differ by 2.10 accuracy points; on generators excluded from training they
differ by 11.16. On FLUX.2-Klein the fine-tuned model scored 19.4%, worse than chance.

## Notebooks

| Notebook | Contents |
|---|---|
| `01_Text_Detector_HC3` | Data retrieval, training and evaluation of the BERT text detector, including the out-of-distribution probe |
| `02_Image_Detector_V2` | ConvNeXt-Tiny: streaming data pipeline, two-phase training, evaluation across three conditions |
| `03_Image_Detector_V3` | Frozen CLIP: feature extraction, head training, evaluation across three conditions |
| `04_Unified_Detector_Application` | Routing layer and Gradio web interface |
| `05_Figures` | Code generating every chart in Chapter 4 |


## Datasets

- **HC3**  2,916 balanced human and ChatGPT answers ([paper](https://arxiv.org/abs/2301.07597))
- **OpenFake** real photographs against ~70 generators, with entire generators held out
  of the test split ([paper](https://arxiv.org/abs/2509.09495))

Both are public. Notebooks 01–03 download them automatically.

## Reproducing the results

Model checkpoints are not included in this repository. To reproduce:

1. Run `01`, `02` and `03` in Colab with a GPU runtime. Each saves its own checkpoint.
2. Run `04` and upload the checkpoints from steps 1 and 3 when prompted. The final cell
   launches a Gradio interface with a public link.

Seeds are fixed at 42 throughout, so results should match those reported.

