import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = r"D:\FYP_Endometrioma_Project\outputs\figures\fig0_architecture_diagram.png"


def draw_box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#1e293b", title_color="#0f172a", lw=1.6, title_size=9.2, body_size=8.0):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=1.1",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    if body:
        ax.text(
            x + w / 2.0,
            y + h * 0.67,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2.0,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#334155",
            linespacing=1.28,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def draw_arrow(ax, start, end, color="#334155", style="-|>", lw=1.6, ls="-"):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=13,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.5, 8.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Main Title
    ax.text(
        50,
        59.6,
        "Four-Tier Unpaired Cross-Modal Distillation & Uterus-Centered ROI Localization Framework",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        50,
        57.3,
        "Patient-Stratified 5-Fold Cross-Validation  |  FYP-I Completed (Tiers 1–2) & FYP-II Cross-Modal Extension (Tiers 3–4)",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#475569",
    )

    # -------------------------------------------------------------------------
    # TOP CONTAINER: Primary 3D Volumetric MRI Stream (UT-EndoMRI)
    # -------------------------------------------------------------------------
    top_zone = FancyBboxPatch(
        (1.5, 33.8),
        97.0,
        21.6,
        boxstyle="round,pad=0.3,rounding_size=1.4",
        facecolor="#f8fafc",
        edgecolor="#2563eb",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(top_zone)
    ax.text(
        3.0,
        54.1,
        "STREAM A: Primary Volumetric Pelvic MRI Pipeline (UT-EndoMRI, N = 115 Standardized T2w Scans — Completed in FYP-I)",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#1d4ed8",
        zorder=2,
    )

    # Input MRI Box
    draw_box(
        ax,
        x=2.8,
        y=37.5,
        w=14.2,
        h=12.5,
        title="UT-EndoMRI 3D T2w",
        body="RAS 1.0 mm³ Isotropic\n0.5–99.5% Clip [0, 1]\n2/3 Radiologist Consensus\n(em_r1, em_r2, em_r3)",
        fc="#eff6ff",
        ec="#2563eb",
        title_color="#1e3a8a",
    )

    # Tier 1 Baseline Strip (Upper)
    draw_box(
        ax,
        x=20.5,
        y=47.3,
        w=56.5,
        h=4.9,
        title="Tier 1 Baseline (Uncropped Full Volume):  Resize [1, 128, 128, 64]  →  3D ResNet-50 (MedicalNet)  →  5-Fold ROC-AUC: 0.5193 ± 0.1746",
        body="",
        fc="#f1f5f9",
        ec="#64748b",
        title_color="#334155",
        lw=1.3,
        title_size=8.5,
    )
    draw_arrow(ax, (17.3, 47.5), (20.2, 49.6), color="#64748b", lw=1.4, ls="--")

    # Tier 2 Row (Lower)
    draw_box(
        ax,
        x=20.5,
        y=35.5,
        w=16.5,
        h=9.6,
        title="Fold-Specific 3D U-Net",
        body="Uterine Segmentation\nDivisiblePad(k=16)\nZero Validation Leakage",
        fc="#ffffff",
        ec="#0284c7",
        title_color="#0369a1",
    )
    draw_box(
        ax,
        x=40.0,
        y=35.5,
        w=17.5,
        h=9.6,
        title="Asymmetric Pelvic ROI",
        body="+40mm Post | +20mm L/R\n+50/+15mm S/I | +1mm Ant\nRemoves ~75% Noise",
        fc="#ffffff",
        ec="#0284c7",
        title_color="#0369a1",
    )
    draw_box(
        ax,
        x=60.5,
        y=35.5,
        w=16.5,
        h=9.6,
        title="Tier 2: 3D ResNet-50",
        body="ROI [1, 128, 128, 64]\n5-Fold ROC-AUC: 0.7512\nSens (Youden J): 0.8689",
        fc="#dbeafe",
        ec="#1d4ed8",
        title_color="#1e3a8a",
        lw=1.9,
    )
    draw_box(
        ax,
        x=80.5,
        y=35.5,
        w=16.5,
        h=9.6,
        title="Feature Wrapper",
        body="Logits z ∈ ℝ¹\n2048-D Pooled Feature\n128-D L2-Norm v_MRI",
        fc="#ffffff",
        ec="#1d4ed8",
        title_color="#1e3a8a",
    )

    draw_arrow(ax, (17.3, 41.5), (20.2, 40.3), color="#0284c7")
    draw_arrow(ax, (37.3, 40.3), (39.7, 40.3), color="#0284c7")
    draw_arrow(ax, (57.8, 40.3), (60.2, 40.3), color="#1d4ed8")
    draw_arrow(ax, (77.3, 40.3), (80.2, 40.3), color="#1d4ed8")

    # -------------------------------------------------------------------------
    # BOTTOM-LEFT CONTAINER: Unpaired 2D TVUS Prior Stream (MMOTU)
    # -------------------------------------------------------------------------
    bl_zone = FancyBboxPatch(
        (1.5, 6.2),
        50.5,
        23.2,
        boxstyle="round,pad=0.3,rounding_size=1.4",
        facecolor="#f0fdfa",
        edgecolor="#0d9488",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(bl_zone)
    ax.text(
        3.0,
        28.0,
        "STREAM B: Unpaired 2D TVUS Prior Bank (MMOTU, N = 336 Chocolate Cysts)",
        ha="left",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color="#0f766e",
        zorder=2,
    )

    draw_box(
        ax,
        x=3.0,
        y=9.2,
        w=14.0,
        h=15.0,
        title="MMOTU 2D TVUS",
        body="336 Ultrasound Scans\n'Ground-Glass' Echo\n+ Pixel Lesion Masks\n(Unpaired Cohort)",
        fc="#ffffff",
        ec="#0d9488",
        title_color="#115e59",
    )
    draw_box(
        ax,
        x=20.0,
        y=9.2,
        w=14.5,
        h=15.0,
        title="2D ResNet-50 TVUS",
        body="Masked Global Avg\nPooling (FG vs. BG)\nProjects to 128-D\nLatent Space",
        fc="#ffffff",
        ec="#0d9488",
        title_color="#115e59",
    )
    draw_box(
        ax,
        x=37.5,
        y=9.2,
        w=13.0,
        h=15.0,
        title="EMA Prototypes",
        body="Momentum α = 0.95\nForeground p_fg\nBackground p_bg\n(p_fg, p_bg ∈ ℝ¹²⁸)",
        fc="#ccfbf1",
        ec="#0f766e",
        title_color="#115e59",
        lw=1.8,
    )

    draw_arrow(ax, (17.3, 16.7), (19.7, 16.7), color="#0d9488")
    draw_arrow(ax, (34.8, 16.7), (37.2, 16.7), color="#0d9488")

    # -------------------------------------------------------------------------
    # BOTTOM-RIGHT CONTAINER: Cross-Modal Distillation (FYP-II: Tiers 3 & 4)
    # -------------------------------------------------------------------------
    br_zone = FancyBboxPatch(
        (54.5, 6.2),
        44.0,
        23.2,
        boxstyle="round,pad=0.3,rounding_size=1.4",
        facecolor="#fffbeb",
        edgecolor="#d97706",
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(br_zone)
    ax.text(
        56.0,
        28.0,
        "CROSS-MODAL ALIGNMENT & DISTILLATION (FYP-II: Tiers 3 & 4)",
        ha="left",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color="#b45309",
        zorder=2,
    )

    draw_box(
        ax,
        x=56.5,
        y=9.2,
        w=18.5,
        h=15.0,
        title="Tier 3: InfoNCE Loss",
        body="Pulls MRI+ v_MRI → p_fg\nRepels MRI+ v_MRI ← p_bg\nTemperature τ Scaling\n(L_BCE + λ L_InfoNCE)",
        fc="#ffffff",
        ec="#d97706",
        title_color="#92400e",
        lw=1.7,
    )
    draw_box(
        ax,
        x=78.5,
        y=9.2,
        w=18.5,
        h=15.0,
        title="Tier 4: Worst-Student DMKD",
        body="Dynamic Teacher-Student\nKL Mutual Distillation +\nFeature Drop-Replace\n(p = 0.5 Modality Dropout)",
        fc="#fef3c7",
        ec="#b45309",
        title_color="#92400e",
        lw=1.8,
    )

    # Cross-stream connecting arrows
    draw_arrow(ax, (50.8, 16.7), (56.2, 16.7), color="#0f766e", lw=1.8)
    draw_arrow(ax, (75.3, 16.7), (78.2, 16.7), color="#d97706", lw=1.8)

    # Orthogonal connector from Feature Wrapper (x=84.5, y=35.2) to Tier 3 InfoNCE (x=65.75, y=24.5)
    ax.plot([84.5, 84.5, 65.75], [35.2, 31.6, 31.6], color="#1d4ed8", lw=1.6, zorder=4)
    draw_arrow(ax, (65.75, 31.6), (65.75, 24.5), color="#1d4ed8", lw=1.6)
    ax.text(74.8, 32.4, "v_MRI (128-D)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1e40af")

    # Bidirectional connector from Feature Wrapper (x=91.5, y=35.2) to Tier 4 DMKD (x=91.5, y=24.5)
    draw_arrow(ax, (91.5, 35.2), (91.5, 24.5), color="#b45309", style="<->", lw=1.7)
    ax.text(95.3, 30.8, "Mutual\nKL", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#92400e")

    # -------------------------------------------------------------------------
    # BOTTOM DEPLOYMENT BANNER
    # -------------------------------------------------------------------------
    deploy_box = FancyBboxPatch(
        (1.5, 1.0),
        97.0,
        3.4,
        boxstyle="round,pad=0.2,rounding_size=0.8",
        facecolor="#0f172a",
        edgecolor="#0f172a",
        linewidth=1.2,
        zorder=3,
    )
    ax.add_patch(deploy_box)
    ax.text(
        50.0,
        2.7,
        "Clinical Test-Time Deployment (Single-Modality Inference):   3D T2w Pelvic MRI  →  Fold 3D U-Net + Asymmetric Crop  →  Distilled 3D ResNet-50  →  Endometrioma Probability (No TVUS Required)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#f8fafc",
        zorder=4,
    )

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved 300 DPI architecture diagram to: {OUT_PATH}")


if __name__ == "__main__":
    main() 