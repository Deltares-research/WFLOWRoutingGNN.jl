module WflowRoutingGNN

using Printf
using Statistics
using Random

include("schema.jl")
export VarSpec, WflowSchema, SCHEMA_V1, SCHEMAS, save_schema, load_schema,
       logical_names, ncdf_names

include("preprocess.jl")
export ldd_to_graph, build_wflow_graph, make_horizon_dataset, DOMAIN_VARS, LDD_OFFSETS,
       check_and_correct_grid_alignment,
       scale_river_q!, scale_river_h!, VAR_SCALERS,
       DataSettings, save_data_settings, load_data_settings,
       get_timestep, peak_node_stats,
       NORMALIZATION_SCHEMES, nonlinear_forward, nonlinear_inverse, nonlinear_stats,
       parse_normalization

include("sparse_ops.jl")

include("massbalance.jl")
export MassBalanceFormulation, NoMassBalance, ThetaKinematicWave, MassBalanceLayer,
       build_massbalance, mb_diagnostics,
       MuskingumContinuityHybrid, build_muskingum_continuity, backbone_contraction,
       residual_saturation, RESIDUAL_CAP_TAU, encoder_state

include("gnn.jl")
export WflowGNN, ModelSettings, save_model_settings, load_model_settings, ACTIVATIONS,
       SparseConv, precompute_batched, mb_formulation_kind,
       EncoderInputTransform, encoder_input_transform, with_input_transform

include("strategy.jl")
export TrainingStrategy, save_training_strategy, load_training_strategy,
       update_steps!, peak_quantile_stats, estimate_peak_loss_parameters,
    peak_loss_summary, peak_weighted_loss, peak_weighted_huber_loss, peak_weight_matrix,
       loss_function, one_step_loss

include("training.jl")
export TrainSettings, save_train_settings, load_train_settings, train_model!,
       peak_epoch_diagnostics

include("pipeline.jl")
export PrepBundle, PREP_SCHEMA_VERSION, preprocess_run, train_run, save_prep, load_prep,
       infer_run, load_model, load_train_summary

include("analysis.jl")
export analyze_run, resolve_staticmaps, spatial_eval_run, regen_mb_diagnostics
include("run.jl")
export run_wflow_gnn, run_wflow_gnn_from_toml, parse_run_config, build_gnn_model,
       Stage, PreprocessStage, TrainStage, InferStage, AnalyzeStage, AllStages,
       StageContext, STAGE_NAMES, stage_from_name, run_stage, run_stage_from_toml

include("tune.jl")
export load_tuning_data, make_model_loader, probe_training_strategy,
       lr_range_test, gradient_growth_probe, recommend_lr, aggregate_lr_recommendations,
       estimate_batch_size, print_lr_curve, write_lr_curve_csv, update_train_table, autotune

include("hparsearch.jl")
export HParSearchSettings, save_hpar_search_settings, load_hpar_search_settings, hpar_search

include("plot.jl")
export plot_losses, plot_validation_movie, plot_timeseries, plot_downstream_timeseries,
       plot_mb_diagnostics, plot_amplification, plot_spatial_metrics, plot_overprediction_vs_ramp,
    plot_fixed_horizon, plot_volume_budget, plot_ldd

include("rollout.jl")
export rollout, evaluate_trajectory, rollout_mb_diagnostics, rollout_ensemble,
    rollout_residual_saturation, FixedHorizonEval, build_fixed_horizon_eval, fixed_horizon_metrics,
    volume_budget_diagnostics

include("postprocess.jl")
export regrid, write_regrid_to_netcdf, load_regrid_nc, load_regrid_times,
       gather_nodes, nodes_for_cells, mb_residual_diagnostics, field_volume_bias,
       spatial_error_metrics, write_spatial_metrics_to_netcdf, overprediction_vs_ramp,
       spatial_metric_summary, write_spatial_metrics_to_csv,
       kge_metrics, mae_metric, pbias, event_peak_metrics, event_detection_metrics,
       river_q_performance_metrics,
       SPATIAL_METRIC_NAMES, RAMP_LABELS, RAMP_EDGES

include("inference.jl")
export parse_scenario_config, inference_scenario, SCENARIO_CONFIG_VERSION

include("export.jl")
export export_inference_bundle, INFERENCE_EXPORT_VERSION

include("consistency.jl")
export river_layout, read_river_series, upstream_sum, MB_SCHEMES, mb_scheme_residuals,
       residual_summary, graph_topology_checks, river_mask_consistency,
       WFLOW_CONSISTENCY_VARS, wflow_output_consistency

include("attribution.jl")
export subcatch_error_attribution_run, subcatch_error_attribution, build_subcatchment_tree,
       network_outlets, gauge_outlets, subcatch_error_decomposition, spearman_test,
       plot_subcatch_error_attribution, attribution_outlet_cells,
       write_subcatch_error_attribution

end # module WflowRoutingGNN
