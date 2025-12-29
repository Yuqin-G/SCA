# Statistics Caching Test-Time Adaptation for Vision-Language Models


## Introduction
This repository is the official implementation of the NeurIPS 2025 paper "Statistics Caching Test-Time Adaptation for Vision-Language Models"

## Setup

#### 1. Environment
`pip install -r requirements.txt`.
#### 2. Dataset
To set up all required datasets, kindly refer to the guidance in [DATASETS.md](docs/DATASETS.md), which incorporates steps for installing two benchmarks.

## Usage
See `test.sh`.

## Acknowledgements

Our codebase is adapted from [CLIP](https://github.com/openai/CLIP/tree/main/clip), [TDA](https://github.com/kdiAAA/TDA), [TPT](https://github.com/azshue/TPT), [CuPL](https://github.com/sarahpratt/CuPL) and [DPE](https://github.com/zhangce01/DPE-CLIP). We thank the authors for releasing their code!

## BibTeX & Citation

If you find this code useful, please consider citing our work:

```bibtex
@inproceedings{guanstatistics,
  title={Statistics Caching Test-Time Adaptation for Vision-Language Models},
  author={Guan, Zenghao and Yucan, Zhou and Liu, Wu and Gu, Xiaoyan},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems}
}
```