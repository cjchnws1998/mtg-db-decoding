# Paper table source data

Numbering follows the complete manuscript supplied by the authors. P/R/H in raw CSVs use fractions unless a column explicitly states percent or pp.

| Table | CSV | Purpose |
| --- | --- | --- |
| Table 5 | [final_mean_supplement/sensitivity_a_min.csv](final_mean_supplement/sensitivity_a_min.csv) | Area sensitivity aggregates |
| Table 5 | [final_mean_supplement/sensitivity_per_model.csv](final_mean_supplement/sensitivity_per_model.csv) | Per-model sensitivity observations |
| Table 5 | [final_mean_supplement/sensitivity_threshold.csv](final_mean_supplement/sensitivity_threshold.csv) | Threshold sensitivity aggregates |
| Table 7 | [final_mean_supplement/td500_test.csv](final_mean_supplement/td500_test.csv) | TD500 held-out results |
| Table 7 | [final_mean_supplement/td500_validation.csv](final_mean_supplement/td500_validation.csv) | TD500 validation selection |
| Table 8 | [final_mean_supplement/timing_per_image.csv](final_mean_supplement/timing_per_image.csv) | Per-image latency components |
| Table 8 | [final_mean_supplement/timing_summary.csv](final_mean_supplement/timing_summary.csv) | Five FP32/FP16 paths, mean and median |
| Table 7 | [final_mean_supplement/totaltext_test.csv](final_mean_supplement/totaltext_test.csv) | Total-Text held-out results |
| Table 7 | [final_mean_supplement/totaltext_validation.csv](final_mean_supplement/totaltext_validation.csv) | Total-Text validation selection |
| Table 7 | [final_split_tg/td500/validation_baseline_grid.csv](final_split_tg/td500/validation_baseline_grid.csv) | Earlier B* validation grid reused by final method |
| Table 7 | [final_split_tg/totaltext/validation_baseline_grid.csv](final_split_tg/totaltext/validation_baseline_grid.csv) | Earlier B* validation grid reused by final method |
| Supporting validation or packaging check | [ic15_split_prototype/baseline_grid.csv](ic15_split_prototype/baseline_grid.csv) | Auxiliary observation; not a main table row |
| Supporting validation or packaging check | [ic15_split_prototype/score_sweep.csv](ic15_split_prototype/score_sweep.csv) | Auxiliary observation; not a main table row |
| Supporting validation or packaging check | [ic15_split_prototype/split_sweep.csv](ic15_split_prototype/split_sweep.csv) | Auxiliary observation; not a main table row |
| Supporting validation or packaging check | [ic15_split_prototype/validation_combinations.csv](ic15_split_prototype/validation_combinations.csv) | Auxiliary observation; not a main table row |
| Table 1 | [ic15_val_miss_diagnostic/all_gt_instances.csv](ic15_val_miss_diagnostic/all_gt_instances.csv) | Derived per-instance miss categories |
| Table 1 | [ic15_val_postprocess_diagnostic/localization_instances.csv](ic15_val_postprocess_diagnostic/localization_instances.csv) | Mislocalization subtype support |
| Table 8 supporting check | [reviewer_mean_gate/box_audit.csv](reviewer_mean_gate/box_audit.csv) | Optimized/full/local agreement evidence |
| Table 6 | [reviewer_mean_gate/official.csv](reviewer_mean_gate/official.csv) | Four official checkpoints and decoders |
| Tables 3 and 4 | [reviewer_mean_gate/paired_t_tests.csv](reviewer_mean_gate/paired_t_tests.csv) | Paired statistics |
| Table 3 | [reviewer_mean_gate/r18_per_model.csv](reviewer_mean_gate/r18_per_model.csv) | Nine-model paired main observations |
| Table 3 | [reviewer_mean_gate/r18_summary.csv](reviewer_mean_gate/r18_summary.csv) | Nine-model aggregates |
| Table 4 | [reviewer_mean_gate/validation_locked_thresholds.csv](reviewer_mean_gate/validation_locked_thresholds.csv) | Validation feature threshold locks |
| Table 4 | [reviewer_supplement/r18_per_model.csv](reviewer_supplement/r18_per_model.csv) | Component and gate feature ablations |
| Table 4 | [reviewer_supplement/std_only.csv](reviewer_supplement/std_only.csv) | Standard-head subset |
| Table 4 | [reviewer_supplement/validation_feature_lock.csv](reviewer_supplement/validation_feature_lock.csv) | Feature selection evidence |
| Table 8 historical supporting check | [split_tg_lazy/gate_audit.csv](split_tg_lazy/gate_audit.csv) | Earlier T_max local-head audit; final T_mean audit uses box_audit.csv |
| Table 2 | [split_threshold_diagnostic/candidate_interfaces.csv](split_threshold_diagnostic/candidate_interfaces.csv) | Per-interface validation features |
| Table 2 | [split_threshold_diagnostic/roc_auc.csv](split_threshold_diagnostic/roc_auc.csv) | Feature AUC by dataset |
| Supporting validation or packaging check | [verification/smoke_val.csv](verification/smoke_val.csv) | Auxiliary observation; not a main table row |
| Table 1 | [table1_categories.csv](ic15_val_miss_diagnostic/table1_categories.csv) | Recomputed categories |
