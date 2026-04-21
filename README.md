<p align="center">
  <h1 align="center"><em>RevTrack</em>: Identifying Money Laundering Subgraphs on the Blockchain</h1>
  <p align="center">
    Kiwhan Song<sup>*</sup>
    &nbsp;·&nbsp;
    Mohamed Ali Dhraief<sup>*</sup>
    &nbsp;·&nbsp;
    Muhua Xu <br/>
    Locke Cai
    &nbsp;·&nbsp;
    Xuhao Chen
    &nbsp;·&nbsp;
    Arvind
    &nbsp;·&nbsp;
    Jie Chen<br/><br/>
    MIT
    &nbsp;·&nbsp;
    MIT-IBM Watson AI Lab
    &nbsp;·&nbsp;
    IBM
    &nbsp;·&nbsp;
    IBM Research
  </p>
  <h3 align="center">ICAIF 2024 Oral</h3>
  <h3 align="center"><a href="https://arxiv.org/abs/2410.08394">Paper</a> | <a href="https://github.com/MITIBMxGraph/RevTrack/tree/main/checkpoints/RevTrack">Pretrained Models</a> </h3>
</p>

This is the official repository for the paper [**_Identifying Money Laundering Subgraphs on the Blockchain_**](https://arxiv.org/abs/2410.08394). We provide the code for _RevTrack_ and _RevClassify_, together with the code for the experiments in the paper and model checkpoints. See the instructions below.

![plot](figures/RevTrack.png)

```
@inproceedings{song2024revtrack,
 title={Identifying Money Laundering Subgraphs on the Blockchain},
 author={Kiwhan Song and Mohamed Ali Dhraief and Muhua Xu and Locke Cai and Xuhao Chen and Arvind and Jie Chen},
 booktitle={Proceedings of the Fifth ACM International Conference on AI in Finance},
 year={2024},
}
```

## Setup

### Requirements

**Create a new conda environment and install the required packages**:

```bash
conda create python=3.10 -n revtrack
conda activate revtrack
pip install -r requirements.txt
```

### Wandb

We use **[Weights & Biases](https://wandb.ai/site)** for logging and checkpointing. Sign up for a wandb account, run `wandb login` to login, and modify the wandb entity and project in `configurations/config.yaml` to your wandb account and desired project name.

### Dataset

The original [Elliptic2](https://arxiv.org/abs/2404.19109) dataset is available [here](https://www.kaggle.com/datasets/ellipticco/elliptic2-data-set). For the convenience of the users, **we provide a preprocessed version of the dataset placed in the `data/elliptic/raw` directory**. However, we serve node embeddings separately on [Google Drive](https://drive.google.com/file/d/1UBLRxiEg0SK_sWoOWe-55nLOniV9I4HX/view?usp=sharing) due to its large size. **Please download the node embedding file (`raw_emb.pt`) and place it in the `data/elliptic/raw` directory**.

## Pre-trained Model Checkpoints

**All model checkpoints are located in the `checkpoints` directory**. For RevTrack (DS variant), we provide three models each for both finetuned and non-finetuned versions.

### RevClassify (Subgraph Classification)

We have two variants of _RevClassify_: _RevClassify<sub>BP</sub>_ and _RevClassify<sub>DS</sub>_. Test metrics are logged as `final_test/f1` and `final_test/prauc`.

| Task                                | variant                    | Sweep YAML File                                                  |
| ----------------------------------- | -------------------------- | ---------------------------------------------------------------- |
| Hyperparameter Tuning               | _RevClassify<sub>BP</sub>_ | `configurations/sweep/subgraph_classification/tuning/BP.yaml`    |
| Hyperparameter Tuning               | _RevClassify<sub>DS</sub>_ | `configurations/sweep/subgraph_classification/tuning/DS.yaml`    |
| Subgraph Classification (Full-shot) | _RevClassify<sub>BP</sub>_ | `configurations/sweep/subgraph_classification/full_shot/BP.yaml` |
| Subgraph Classification (Full-shot) | _RevClassify<sub>DS</sub>_ | `configurations/sweep/subgraph_classification/full_shot/DS.yaml` |
| Subgraph Classification (Few-shot)  | _RevClassify<sub>BP</sub>_ | `configurations/sweep/subgraph_classification/few_shot/BP.yaml`  |
| Subgraph Classification (Few-shot)  | _RevClassify<sub>DS</sub>_ | `configurations/sweep/subgraph_classification/few_shot/DS.yaml`  |


# Acknowledgements

**This research was sponsored by [MIT-IBM Watson AI Lab](https://mitibmwatsonailab.mit.edu/).**

**This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template [repo](https://github.com/buoyancy99/research-template).** _By its MIT license, you must keep the above sentence in `README.md` and the `LICENSE` file to credit the author. By directly reading the template repo's `README.md`, you can learn how this repo is structured and how to use it._
