"""CPU-only post-hoc PRO diagnostics, paper comparison tables, 200+ DPI visualizations, and thesis ZIP export."""

from src.analysis.export_thesis_zip import export_thesis_artifacts_zip
from src.analysis.paper_tables import (
    PAPER_MVTEC_FINEGRAINED,
    PAPER_TABLE1_GROUP_A,
    PAPER_TABLE1_GROUP_B,
    PAPER_TABLE4_EFFICIENCY,
    PAPER_TABLE9_STABILITY,
    build_efficiency_table,
    build_paper_comparison,
    build_paper_vs_repo_table,
    export_table_bundle,
)
from src.analysis.pro_diagnostics import analyze_npz_directory_pro, compute_pro_variants
from src.analysis.visuals import (
    plot_cross_dataset_generalization,
    plot_per_category_grouped_bars,
    plot_roc_pr_and_score_distributions,
    plot_training_curves,
    rank_hardest_images_full_dataset,
    render_hardest_panels,
    render_publication_heatmaps,
)

__all__ = [
    "PAPER_MVTEC_FINEGRAINED",
    "PAPER_TABLE1_GROUP_A",
    "PAPER_TABLE1_GROUP_B",
    "PAPER_TABLE4_EFFICIENCY",
    "PAPER_TABLE9_STABILITY",
    "analyze_npz_directory_pro",
    "build_efficiency_table",
    "build_paper_comparison",
    "build_paper_vs_repo_table",
    "compute_pro_variants",
    "export_table_bundle",
    "export_thesis_artifacts_zip",
    "plot_cross_dataset_generalization",
    "plot_per_category_grouped_bars",
    "plot_roc_pr_and_score_distributions",
    "plot_training_curves",
    "rank_hardest_images_full_dataset",
    "render_hardest_panels",
    "render_publication_heatmaps",
]
