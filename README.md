# AdaFusion-RAG Research Release

## Overview

This package contains experimental results, cluster assignments,
evaluation splits, configuration settings and implementation code
for the AdaFusion-RAG summarization experiments.

Release date: 2026-12-09

## Source Dataset

CELLS dataset

https://github.com/LinguisticAnomalies/pls_retrieval

The original corpus can be obtained from the source repository.

## Experimental Design

- Experimental seeds: 42, 43 and 44
- Task A: 40 single-document summarization tasks
- Task B: 30 multi-document clusters
- Documents per cluster: 4
- Total clustered test records: 120
- Ablation evaluation: 20 clusters
- Similarity threshold: 0.55
- Bootstrap resamples: 5000
- Confidence level: 95%

## Directory Structure

- dataset_metadata: cluster assignments and evaluation split
- configuration: experimental settings and environment
- results: individual experimental results for each seed
- repeated_runs: aggregate statistics and bootstrap intervals
- code: notebook, clustering procedure and package versions

## Public results

The results folders contain metric tables, task statistics and per-cluster counts for seeds 42, 43 and 44. Obtain source texts from CELLS. Generated summaries, individual claim texts and evidence excerpts are excluded from this public subset. The manifest covers the public files, excluding the manifest itself.

All 120 Task B record IDs are distinct. They represent 89 distinct abstract texts. Each of the 31 identical pairs occurs within a single cluster. All 30 clusters contain repeated text. Interpret the four records per cluster accordingly.

## Cluster Reconstruction

Use taskB_cluster_assignments.csv to identify the original test
records belonging to each cluster.

The cells_test_line field uses zero-based line numbering in the
original CELLS test.source file.

The abstract_sha1 field supports verification of source records.

Member documents are ordered using the position column.

The reference summary is constructed by concatenating the
corresponding expert lay summaries in member order.

Each test record appears in at most one Task B cluster.
Duplicate abstract text is reported separately in the audit file.

## Reproduction Procedure

1. Obtain the original CELLS dataset.
2. Open code/Proposed-work.ipynb in Google Colab.
3. Configure the dataset and Google Drive paths.
4. Prepare the BART baseline checkpoint and predictions using
   the notebook baseline preparation section.
5. Run the retrieval, generation and evaluation pipeline
   separately for seeds 42, 43 and 44.
6. Use the matching seed configuration and execute only the
   seed-specific cells applicable to that experiment.
7. Run the ablation study for each seed.
8. Execute Section 20 to regenerate aggregate statistics.

The clustering function uses configuration and helper definitions
from the main notebook.

## Evaluation Metrics

ROUGE, BLEU, METEOR, BERTScore, hallucination rate,
NLI-based FactScore*, QAFactEval-style evaluation,
readability, retrieval and source attribution are reported.

FactScore* is an NLI-based claim-support approximation.

QAFactEval* is a simplified question-generation,
question-answering and token-F1 implementation.

Retrieval effectiveness uses pseudo-relevance labels.

## Statistical Analysis

Results are aggregated using the arithmetic mean and sample
standard deviation across three experimental seeds.

Seed-level confidence intervals use the Student t distribution.

Hallucination-rate differences use paired cluster bootstrap
resampling with claims pooled across seeds.

The primary evaluation uses 30 clusters.
The ablation evaluation uses the first 20 clusters.

## Reproducibility Notes

The configuration files describe the experimental protocol.
Environment versions are captured during packaging.

Model checkpoints are obtained or prepared through the notebook.
The release contains saved evaluation tables and aggregate
statistics for inspection and comparison.
