# Judge-validation items: public human labels, none of them ours

`items.json.gz` holds 4,769 (sentence or claim, passage, human label) items. It is written by `python -m search_engine.bench.judge_validation --export`, which downloads the pinned files below and checks their sha256 (`src/search_engine/pins.py`). It is used to measure the answer layer's model judge against human judgement. Every label was written by the annotators of the datasets below; this project labelled nothing.

| Source | Items | Licence | Where the labels come from |
|---|---:|---|---|
| ALCE human evaluation (ASQA, ELI5) | 2,525 | MIT, [princeton-nlp/ALCE](https://github.com/princeton-nlp/ALCE) at `246c476` | Gao, Yen, Yu and Chen, "Enabling Large Language Models to Generate Text with Citations", EMNLP 2023. Each cited passage was scored 2 (fully supports the sentence), 1 (partially) or 0 (not); "supported" here means 2. 89 identical pairs with conflicting scores were dropped. |
| AttributionBench: ExpertQA | 500 | MIT, [chaitanyamalaviya/ExpertQA](https://github.com/chaitanyamalaviya/ExpertQA) | Malaviya et al., NAACL 2024 |
| AttributionBench: Stanford-GenSearch | 503 | MIT, [nelson-liu/evaluating-verifiability-in-generative-search-engines](https://github.com/nelson-liu/evaluating-verifiability-in-generative-search-engines) | Liu, Zhang and Liang, Findings of EMNLP 2023 |
| AttributionBench: AttributedQA | 221 | Apache-2.0, [google-research-datasets/Attributed-QA](https://github.com/google-research-datasets/Attributed-QA) | Bohnet et al., 2022 |
| AttributionBench: HAGRID | 858 | Apache-2.0, [project-miracl/hagrid](https://github.com/project-miracl/hagrid) | Kamalloo et al., 2023 |
| AttributionBench: AttrScore-GenSearch | 162 | MIT, [OSU-NLP-Group/AttrScore](https://github.com/OSU-NLP-Group/AttrScore) | Yue et al., Findings of EMNLP 2023 |

AttributionBench itself (Li et al., 2024, [osunlp/AttributionBench](https://huggingface.co/datasets/osunlp/AttributionBench) at `62569e6`, Apache-2.0) supplies the merged test and out-of-domain test splits. Two of its sources are left out: LFQA, whose repository states no licence, and BEGIN, which is dialogue data under per-corpus licences. Items without evidence (75) or with evidence longer than the judge's 1,500-character passage window (372) are left out too, so the judge always sees all of the evidence.

The texts are redistributed under the licences above; the copyright stays with the original authors.
