---
description: A benchmark for predictive modeling from eye movements in reading.
hide:
  - navigation
  - toc
---

<div class="eb-hero" markdown>

<div class="eb-hero-art" markdown="0"><svg class="eb-scanpath" viewBox="0 0 440 300" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false"><rect x="20" y="39" width="72" height="14" rx="4" class="eb-sp-word"/><rect x="104" y="39" width="44" height="14" rx="4" class="eb-sp-word"/><rect x="160" y="39" width="40" height="14" rx="4" class="eb-sp-word"/><rect x="212" y="39" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="252" y="39" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="300" y="39" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="348" y="39" width="72" height="14" rx="4" class="eb-sp-word"/><rect x="20" y="83" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="60" y="83" width="52" height="14" rx="4" class="eb-sp-word"/><rect x="124" y="83" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="164" y="83" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="212" y="83" width="40" height="14" rx="4" class="eb-sp-word"/><rect x="264" y="83" width="40" height="14" rx="4" class="eb-sp-word"/><rect x="316" y="83" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="364" y="83" width="52" height="14" rx="4" class="eb-sp-word"/><rect x="20" y="127" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="68" y="127" width="40" height="14" rx="4" class="eb-sp-word"/><rect x="120" y="127" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="160" y="127" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="208" y="127" width="52" height="14" rx="4" class="eb-sp-word"/><rect x="272" y="127" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="312" y="127" width="40" height="14" rx="4" class="eb-sp-word"/><rect x="364" y="127" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="20" y="171" width="52" height="14" rx="4" class="eb-sp-word"/><rect x="84" y="171" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="124" y="171" width="44" height="14" rx="4" class="eb-sp-word"/><rect x="180" y="171" width="64" height="14" rx="4" class="eb-sp-word"/><rect x="256" y="171" width="40" height="14" rx="4" class="eb-sp-word"/><rect x="308" y="171" width="44" height="14" rx="4" class="eb-sp-word"/><rect x="364" y="171" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="20" y="215" width="64" height="14" rx="4" class="eb-sp-word"/><rect x="96" y="215" width="44" height="14" rx="4" class="eb-sp-word"/><rect x="152" y="215" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="200" y="215" width="52" height="14" rx="4" class="eb-sp-word"/><rect x="264" y="215" width="72" height="14" rx="4" class="eb-sp-word"/><rect x="348" y="215" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="20" y="259" width="36" height="14" rx="4" class="eb-sp-word"/><rect x="68" y="259" width="28" height="14" rx="4" class="eb-sp-word"/><rect x="108" y="259" width="52" height="14" rx="4" class="eb-sp-word"/><rect x="172" y="259" width="22" height="14" rx="4" class="eb-sp-word"/><rect x="206" y="259" width="40" height="14" rx="4" class="eb-sp-word"/><path d="M58.4 46 L176.3 46 L226.3 46 L269.0 46 L388.5 46 L30.8 90 L83.6 90 L133.7 90 L224.5 90 L285.2 90 L330.5 90 L37.1 134 L90.1 134 L178.3 134 L235.0 134 L327.4 134 L372.6 134 L88.0 134 L38.2 178 L138.0 178 L213.4 178 L333.3 178 L376.6 178 L56.2 222 L118.5 222 L230.5 222 L289.4 222 L358.9 222 L33.6 266 L79.9 266 L138.5 266 L181.6 266" class="eb-sp-path"/><circle cx="58.4" cy="46" r="8" class="eb-sp-fix" style="--i:0"/><circle cx="176.3" cy="46" r="6" class="eb-sp-fix" style="--i:1"/><circle cx="226.3" cy="46" r="6" class="eb-sp-fix" style="--i:2"/><circle cx="269.0" cy="46" r="9" class="eb-sp-fix" style="--i:3"/><circle cx="388.5" cy="46" r="11" class="eb-sp-fix" style="--i:4"/><circle cx="30.8" cy="90" r="5" class="eb-sp-fix" style="--i:5"/><circle cx="83.6" cy="90" r="6" class="eb-sp-fix" style="--i:6"/><circle cx="133.7" cy="90" r="8" class="eb-sp-fix" style="--i:7"/><circle cx="224.5" cy="90" r="11" class="eb-sp-fix" style="--i:8"/><circle cx="285.2" cy="90" r="9" class="eb-sp-fix" style="--i:9"/><circle cx="330.5" cy="90" r="7" class="eb-sp-fix" style="--i:10"/><circle cx="37.1" cy="134" r="8" class="eb-sp-fix" style="--i:11"/><circle cx="90.1" cy="134" r="7" class="eb-sp-fix" style="--i:12"/><circle cx="178.3" cy="134" r="5" class="eb-sp-fix" style="--i:13"/><circle cx="235.0" cy="134" r="7" class="eb-sp-fix" style="--i:14"/><circle cx="327.4" cy="134" r="8" class="eb-sp-fix" style="--i:15"/><circle cx="372.6" cy="134" r="8" class="eb-sp-fix" style="--i:16"/><circle cx="88.0" cy="134" r="10" class="eb-sp-fix" style="--i:17"/><circle cx="38.2" cy="178" r="5" class="eb-sp-fix" style="--i:18"/><circle cx="138.0" cy="178" r="7" class="eb-sp-fix" style="--i:19"/><circle cx="213.4" cy="178" r="8" class="eb-sp-fix" style="--i:20"/><circle cx="333.3" cy="178" r="8" class="eb-sp-fix" style="--i:21"/><circle cx="376.6" cy="178" r="8" class="eb-sp-fix" style="--i:22"/><circle cx="56.2" cy="222" r="8" class="eb-sp-fix" style="--i:23"/><circle cx="118.5" cy="222" r="7" class="eb-sp-fix" style="--i:24"/><circle cx="230.5" cy="222" r="6" class="eb-sp-fix" style="--i:25"/><circle cx="289.4" cy="222" r="6" class="eb-sp-fix" style="--i:26"/><circle cx="358.9" cy="222" r="9" class="eb-sp-fix" style="--i:27"/><circle cx="33.6" cy="266" r="5" class="eb-sp-fix" style="--i:28"/><circle cx="79.9" cy="266" r="7" class="eb-sp-fix" style="--i:29"/><circle cx="138.5" cy="266" r="11" class="eb-sp-fix" style="--i:30"/><circle cx="181.6" cy="266" r="11" class="eb-sp-fix" style="--i:31"/></svg></div>

<p class="eb-eyebrow" markdown>:material-trophy-outline: NeurIPS 2025 · Datasets & Benchmarks Track</p>

# <span class="eb-gradient">EyeBench</span>: Predictive Modeling from Eye Movements in Reading

The first benchmark for machine learning models that decode cognitive and linguistic
information about a reader from their eye movements. Harmonized datasets, shared
splits and one evaluation protocol, so results are comparable across studies.

<div class="eb-actions" markdown>
[:material-podium: Leaderboard](results/index.md){ .md-button .md-button--primary }
[:material-rocket-launch-outline: Get started](getting-started.md){ .md-button }
[:material-file-document-outline: Paper](https://openreview.net/forum?id=LhbYJJ3MFd){ .md-button }
[:fontawesome-brands-github: Code](https://github.com/EyeBench/eyebench){ .md-button }
[:material-web: Project page](https://eyebench.github.io/){ .md-button }
</div>

<div class="eb-stats" markdown>
<div><strong>7</strong><span>prediction tasks</span></div>
<div><strong>6</strong><span>eye-tracking datasets</span></div>
<div><strong>3</strong><span>generalization regimes</span></div>
<div><strong>15</strong><span>models & baselines</span></div>
</div>

</div>

## What EyeBench measures

Each task is a **single-trial prediction problem**: given one reader's eye movements
over one passage (and optionally a question or claim), predict a property of the reader,
or of how that reader interacted with that text.

<div class="grid cards" markdown>

-   :material-account-outline:{ .lg .middle } **Reader properties**

    ---

    Who is reading? Predict stable traits of the reader.

    - Reading comprehension skill · CopCo
    - Vocabulary knowledge · MECO L2
    - Dyslexia detection · CopCo

-   :material-text-box-search-outline:{ .lg .middle } **Reader–text interactions**

    ---

    How did this reader engage with this text?

    - Reading comprehension · OneStop, SB-SAT, PoTeC
    - Subjective text difficulty · SB-SAT
    - Domain expertise · PoTeC
    - Claim verification · IITB-HGC

-   :material-shield-check-outline:{ .lg .middle } **Three generalization regimes**

    ---

    Every model is tested on **unseen readers**, **unseen texts**, and **both
    unseen**, so you can tell a model that learns readers from one that
    memorizes materials.

    [:octicons-arrow-right-24: Evaluation protocol](benchmark/evaluation.md)

-   :material-puzzle-outline:{ .lg .middle } **Built to be extended**

    ---

    Add your model or dataset to the shared training and evaluation framework
    and get numbers that sit directly beside the published baselines.

    [:octicons-arrow-right-24: Add a model or dataset](contributing.md)

</div>

## Overview

<figure class="eb-figure" markdown>
![EyeBench overview: tasks and datasets, data harmonization, modeling and evaluation](figures/eyebench_overview.png){ loading=lazy }
<figcaption markdown>
**Overview of EyeBench v1.0.** The benchmark curates multiple datasets for predicting
reader properties and reader–text interactions from eye movements. The data are
preprocessed and standardized into aligned text and gaze sequences, which are then used
as input to models trained to predict task-specific targets. Models are evaluated under
three generalization regimes: unseen readers, unseen texts, or both.
</figcaption>
</figure>

## Explore

<div class="grid cards" markdown>

-   :material-database-outline:{ .lg .middle } [**Tasks & datasets**](benchmark/tasks.md)

    ---

    Seven tasks over OneStop, SB-SAT, PoTeC, MECO L2, CopCo and IITB-HGC.

-   :material-brain:{ .lg .middle } [**Models & baselines**](benchmark/models.md)

    ---

    Neural, traditional ML and baseline models, and the gaze features each one uses.

-   :material-podium:{ .lg .middle } [**Leaderboard**](results/index.md)

    ---

    Overall ranking, per-task results and every metric for every regime.

-   :material-console:{ .lg .middle } [**Get started**](getting-started.md)

    ---

    Install, download the data, and train and test your first model.

</div>

## Cite EyeBench

If you use EyeBench in your research, please cite:

```bibtex
@inproceedings{shubireich2025eyebench,
  title={{EyeBench}: {P}redictive Modeling from Eye Movements in Reading},
  author={Shubi, Omer and Reich, David Robert and Gruteke Klein, Keren and Angel, Yuval and Prasse, Paul and J{\"a}ger, Lena Ann and Berzak, Yevgeni},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
  year={2025},
  url={https://openreview.net/forum?id=LhbYJJ3MFd}
}
```

<small>EyeBench is supported by COST Action MultiplEYE (CA21131), the Swiss National
Science Foundation (EyeNLG, IZCOZ0_220330) and the Israel Science Foundation
(grant 1499/22).</small>
