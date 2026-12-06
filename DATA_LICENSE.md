# Data License and Attribution (SWE-PreTrain)

## 1. Public Development Dataset (`nvidia/Open-SWE-Traces` v1.1)

The SWE-PreTrain public development dataset is derived from **nvidia/Open-SWE-Traces v1.1** by NVIDIA (<https://huggingface.co/datasets/nvidia/Open-SWE-Traces>), licensed under the Creative Commons Attribution 4.0 International License (**CC BY 4.0**, <https://creativecommons.org/licenses/by/4.0/>). It was modified by the SWE-PreTrain authors (converted to normalized trajectory JSON, filtered to drop malformed thinking and control tags, rendered with a chat template, tokenized, and partitioned into repository-disjoint splits).

Underlying software-engineering task instances originate from **AweAI-Team/Scale-SWE** (<https://huggingface.co/datasets/AweAI-Team/Scale-SWE>, CC BY 4.0) and **nebius/SWE-rebench-V2** (<https://huggingface.co/datasets/nebius/SWE-rebench-V2>, CC BY 4.0). Trajectory completions and tool calls are **AI-generated** by **DeepSeek-V4-Flash-0731** (<https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731>, MIT License). Code snippets inside tool outputs originate from open-source GitHub repositories licensed under `MIT`, `Apache-2.0`, `BSD-2-Clause`, or `BSD-3-Clause` (listed in [`LICENSES/REPOS.tsv`](LICENSES/REPOS.tsv) and per-record `repo` / `license` fields, with full license texts in [`LICENSES/`](LICENSES/)).

### No Downstream License Restrictions

In accordance with CC BY 4.0 Section 2(a)(5)(B), no additional or different license restrictions are imposed on the dataset files themselves. Competition rules (such as `dev` split isolation and offline training requirements) govern **leaderboard eligibility only** and do not restrict any recipient's exercise of rights under CC BY 4.0.

---

## 2. Tokenizer Notice (`Meta Llama 3` / `marin-tokenizer`)

When built with the default 128,256-vocabulary tokenizer (`marin-community/marin-tokenizer`), tokenization uses the Meta Llama 3 vocabulary governed by the **Meta Llama 3 Community License**:
- Full license text: [`LICENSES/Llama-3-LICENSE.txt`](LICENSES/Llama-3-LICENSE.txt)
- Required attribution notice: [`LICENSES/Llama-3-NOTICE.txt`](LICENSES/Llama-3-NOTICE.txt)
- Acceptable Use Policy: <https://llama.meta.com/llama3/use-policy>

```text
Built with Meta Llama 3
Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
```

If you redistribute `tokenizer.json` or checkpoints trained with this vocabulary, copy [`LICENSES/Llama-3-LICENSE.txt`](LICENSES/Llama-3-LICENSE.txt) (`LICENSE`) and [`LICENSES/Llama-3-NOTICE.txt`](LICENSES/Llama-3-NOTICE.txt) (`NOTICE`) alongside the redistributed files, and review Meta Llama 3 Community License Section 1.b.i (`"Llama 3"` model-name prefix when distributing a trained model) and Section 1.b.v (using Llama Materials or outputs to improve non-Llama large language models). Submissions are also free to train and use a custom permissive tokenizer under the SWE-PreTrain scoring interface.

---

## 3. Citations

If you use SWE-PreTrain or the underlying trajectory datasets in academic work, please cite the upstream dataset papers alongside SWE-PreTrain:

```bibtex
@inproceedings{ahmad-etal-2026-open,
    title     = "{OPEN}-{SWE}-{TRACES}: Advancing Dual-Mode Multilingual Distillation for Software Engineering Agents",
    author    = "Ahmad, Wasi Uddin and Ludwig, Nikolai and Majumdar, Somshubra and Ginsburg, Boris",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
    year      = "2026",
    url       = "https://aclanthology.org/2026.findings-emnlp.131/",
    pages     = "2668--2679"
}

@misc{zhao2026immersiongithubuniversescaling,
    title         = "Immersion in the GitHub Universe: Scaling Coding Agents to Mastery",
    author        = "Jiale Zhao and Guoxin Chen and Fanzhe Meng and Minghao Li and Jie Chen and Hui Xu and Yongshuai Sun and Xin Zhao and Ruihua Song and Yuan Zhang and Peng Wang and Cheng Chen and Jirong Wen and Kai Jia",
    year          = "2026",
    eprint        = "2602.09892",
    archivePrefix = "arXiv",
    primaryClass  = "cs.SE",
    url           = "https://arxiv.org/abs/2602.09892"
}

@misc{badertdinov2026swerebenchv2languageagnosticswe,
    title         = "SWE-rebench V2: Language-Agnostic SWE Task Collection at Scale",
    author        = "Ibragim Badertdinov and Maksim Nekrashevich and Anton Shevtsov and Alexander Golubev",
    year          = "2026",
    eprint        = "2602.23866",
    archivePrefix = "arXiv",
    primaryClass  = "cs.SE",
    url           = "https://arxiv.org/abs/2602.23866"
}
```
