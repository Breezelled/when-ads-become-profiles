<div align="center">
  <h1><b> When Ads Become Profiles: Uncovering the Invisible Risk of <br> Web Advertising at Scale with LLMs </b></h1>
</div>

<div align="center">

### [Baiyu Chen](https://baiyuchen.com/)<sup>1,2</sup>, [Benjamin Tag](https://scholar.google.com/citations?user=a_w_NqMAAAAJ&hl=en)<sup>1</sup>, [Hao Xue](https://haoxue01.github.io/)<sup>1,2</sup>, [Daniel Angus](https://scholar.google.com.au/citations?user=ucTdGjAAAAAJ&hl=en)<sup>2,3</sup>, and [Flora Salim](https://fsalim.github.io/)<sup>1,2</sup>

<sup>1</sup> School of Computer Science and Engineering, University of New South Wales, Sydney, Australia<br/>
<sup>2</sup> ARC Centre of Excellence for Automated Decision Making + Society<br/>
<sup>3</sup> Queensland University of Technology

[![arXiv](https://img.shields.io/badge/arXiv-2509.18874-b31b1b.svg)](https://arxiv.org/abs/2509.18874)
[![python](https://img.shields.io/badge/-Python_3.10+-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![gemini](https://img.shields.io/badge/Gemini_API-0F9D58?logo=google&logoColor=white)](https://ai.google.dev/)
[![OpenAI](https://img.shields.io/badge/OpenAI_API-000000?logo=openai&logoColor=white)](https://platform.openai.com/)

</div>

<p align="center">
  <img src="assets/teaser.png" width="90%">
  <br>
  <em>
    Conceptual overview of the adversarial profiling threat. While platforms restrict explicit targeting (left), latent algorithmic signals in ad streams can be decoded by Multimodal LLMs (center) to reconstruct user private attributes (right), bypassing regulatory safeguards.
  </em>
</p>

## 🌟 Overview
**When Ads Become Profiles** is the official implementation for the paper **"When Ads Become Profiles: Uncovering the Invisible Risk of Web Advertising at Scale with LLMs"**. 

We investigate a critical blind spot in Web privacy: the latent leakage of user private attributes through **passive exposure** to algorithmic advertising. By leveraging multimodal LLMs as adversarial inference engines, we demonstrate that ad streams serve as high-fidelity digital footprints, enabling the accurate reconstruction of private attributes (e.g., Gender, Age, Education Level, Employment Status, Party Preference) without long-term tracking. For full details, please refer to our [paper](https://arxiv.org/abs/2509.18874).

### 🔑 Key Features:
- ***Passive Digital Footprint Analysis***: We focus on the passive consumption of algorithmic content (ads), revealing a systemic vulnerability in the ad ecosystem.
- ***Zero-Shot Adversarial Inference***: We propose a novel pipeline that leverages off-the-shelf Multimodal LLMs (e.g., Gemini, GPT) to perform natural language profiling without the need for training bespoke classifiers.
- ***Reconstruction Pipeline***: 
    1. **Multimodal Understanding**: Extracting semantic signals from ad creatives.
    2. **Session-Level Inference**: Profiling based on short observation windows.
    3. **User-Level Profiling**: Aggregating longitudinal signals for high-precision reconstruction.
- ***Scalable & Cost-Effective***: Our approach outperforms census-based priors and matches human social perception while operating at a fraction of the cost (223× lower) and time (52× faster).

### 📂 Code Structure
The repository is organised to follow the three-stage pipeline described in the paper, and shows the exact prompts used at each stage as well as how we calculate token usage and cost:

- `src/multimodal_understanding.py`: **Stage 1**. Processes raw ad images and text using MLLM to generate 4 structured feature sets (Captions, Categories, Descriptive IAB Categories, Key Entities).
- `src/reconstruct_per_session.py`: **Stage 2**. Takes the structured ad sequences and performs zero-shot attribute inference for each browsing session.
- `src/reconstruct_per_user.py`: **Stage 3**. Aggregates session-level reasoning summaries to construct a longitudinal user profile and predict final attributes.

## Citation

If you find this code or our paper useful for your research, please consider citing:

```bibtex
@article{chen2025ads,
  title={When Ads Become Profiles: Uncovering the Invisible Risk of Web Advertising at Scale with LLMs},
  author={Chen, Baiyu and Tag, Benjamin and Xue, Hao and Angus, Daniel and Salim, Flora},
  journal={arXiv preprint arXiv:2509.18874},
  year={2025}
}
```

## 📩 Contact

If you have any questions or suggestions, feel free to contact Baiyu (Breeze) at `breeze.chen(at)unsw(dot)edu(dot)au`.

<img align="right" height="100px" src="assets/arc_centre.svg" style="margin-left: 10px;">
<img align="right" height="100px" src="assets/adms_logo.svg" style="margin-left: 10px;">
<img align="right" height="100px" src="assets/unsw_logo.png">